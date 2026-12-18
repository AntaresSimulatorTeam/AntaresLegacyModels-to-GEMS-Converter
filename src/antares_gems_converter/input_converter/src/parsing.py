# Copyright (c) 2025, RTE (https://www.rte-france.com)
#
# See AUTHORS.txt
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
# SPDX-License-Identifier: MPL-2.0
#
# This file is part of the Antares project.

import json
import re
from enum import StrEnum
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    TextIO,
    Union,
)

import pandas as pd
from gems_craft.model.parsing import LibrarySchema, parse_yaml_library
from pydantic import BaseModel, Field, model_validator
from yaml import safe_load

from antares_gems_converter.input_converter.src.config import (
    AREA_DATA_TYPES,
    COLUMN_REQUIRED_FIELDS,
    ENTRY_FILTER_KEYS,
    MATRIX_TYPES_TO_GET_METHOD,
    OTHER_SERIES_FIELDS,
    SCENARIO_SERIES_FIELDS,
    STUDY_ENTRY_TYPE,
    STUDY_SETTING_ENUMS,
    TIMESERIES_NAME_TO_METHOD,
    equals_value,
    is_series_key,
)
from antares_gems_converter.input_converter.src.data_preprocessing.data_classes import (
    ConversionMode,
)


class ObjectKind(StrEnum):
    """Type of the study objects that a template is instantiated for."""

    AREA = "area"
    LINK = "link"
    THERMAL = "thermal"
    RENEWABLE = "renewable"
    ST_STORAGE = "st_storage"
    BINDING_CONSTRAINT = "binding_constraint"
    # One occurrence of an additional constraint of a short-term storage
    ST_STORAGE_CONSTRAINT = "st_storage_constraint"


CLUSTER_KINDS = (ObjectKind.THERMAL, ObjectKind.RENEWABLE, ObjectKind.ST_STORAGE)
# The kinds of the terms of a binding constraint (see TemplateParameter.terms)
TERM_KINDS = (ObjectKind.THERMAL, ObjectKind.LINK)
PLACEHOLDER_PATTERN = re.compile(r"\$\{[^}]*\}")
# The attributes a template parameter declares a placeholder for, by type: the
# StudyObject fields the placeholders are replaced by
PLACEHOLDER_ATTRIBUTES: dict[str, tuple[str, ...]] = {
    ObjectKind.AREA: ("area",),
    ObjectKind.LINK: ("link",),
    ObjectKind.BINDING_CONSTRAINT: ("binding_constraint",),
    ObjectKind.ST_STORAGE_CONSTRAINT: ("area", "cluster", "storage_constraint"),
    **{kind: ("area", "cluster") for kind in CLUSTER_KINDS},
}
# The placeholders a declared one also gives, {suffix: StudyObject field}:
# link: ${link} gives ${link.area_from_id}..., storage_constraint: ${constraint}
# gives ${constraint.id}
DERIVED_PLACEHOLDERS: dict[str, dict[str, str]] = {
    "link": {"area_from_id": "area_from_id", "area_to_id": "area_to_id"},
    "storage_constraint": {"id": "storage_constraint_id"},
}
# Fields an entry of include or exclude can set besides filter, by type
ENTRY_FIELDS: dict[str, tuple[str, ...]] = {
    **PLACEHOLDER_ATTRIBUTES,
    ObjectKind.BINDING_CONSTRAINT: ("binding_constraint_id",),
    "hydro": ("area",),
    **{matrix_type: ("area", "column") for matrix_type in MATRIX_TYPES_TO_GET_METHOD},
}
# The body fields whose items are repeated for each term of a term parameter
TERM_FIELDS = ("components", "connections", "area_connections")


def substitute(text: str, substitutions: Mapping[str, str]) -> str:
    """Replace in `text` each placeholder of `substitutions`, in one pass: no
    value is substituted again. `text` is JSON: values are escaped as JSON."""
    if not substitutions:
        return text
    pattern = re.compile("|".join(map(re.escape, substitutions)))
    return pattern.sub(
        lambda match: json.dumps(substitutions[match.group()])[1:-1], text
    )


def _to_kebab(snake: str) -> str:
    return snake.replace("_", "-")


class ModifiedBaseModel(BaseModel):
    class Config:
        alias_generator = _to_kebab
        extra = "forbid"
        populate_by_name = True


class ObjectProperties(ModifiedBaseModel):
    type: str
    area: Optional[str] = None
    link: Optional[str] = None
    cluster: Optional[str] = None
    binding_constraint_id: Optional[str] = None
    # The id of an additional constraint of a short-term storage (`area`,
    # `cluster`). For the field is_hour_constrained, one of its occurrences:
    # <constraint id>_<index from 0>
    storage_constraint: Optional[str] = None
    field: Optional[str] = None

    @property
    def label(self) -> str:
        """The data read, for messages."""
        return self.type if self.field is None else f"{self.type} field '{self.field}'"

    @property
    def is_series(self) -> bool:
        """Whether the data read is a series (or a matrix), not a scalar."""
        return (
            self.type in MATRIX_TYPES_TO_GET_METHOD
            or self.field in TIMESERIES_NAME_TO_METHOD
            or self.field in OTHER_SERIES_FIELDS
        )

    @property
    def has_scenario_series(self) -> bool:
        """Whether the data read has one series per scenario."""
        return (
            self.type in MATRIX_TYPES_TO_GET_METHOD and self.type != "misc_gen"
        ) or self.field in SCENARIO_SERIES_FIELDS

    @property
    def needs_column(self) -> bool:
        """Whether the data read is a matrix of distinct quantities."""
        return self.type == "misc_gen" or self.field in COLUMN_REQUIRED_FIELDS


class ObjectOrColumn(ObjectProperties):
    """An object, or only a `column` of a matrix. A parameter value gives its
    column beside its object-properties instead."""

    column: Optional[int] = Field(default=None, ge=0)

    @property
    def set_fields(self) -> dict[str, Any]:
        """The fields given, to name this entry in the error messages."""
        return {name: value for name, value in self if value is not None}


class ObjectSelector(ObjectOrColumn):
    """An include or exclude entry: the objects it matches. Its ids are
    fnmatch patterns, and can use the placeholders of the parameter, which
    stand for the object examined (${area}_inj)."""

    # The values of the properties of the objects matched, e.g. {must_run: true},
    # or null for a series empty or all zeros, e.g. {ror: null} (see
    # ENTRY_FILTER_KEYS)
    filter: Optional[dict[str, Union[bool, float, str, None]]] = None

    @property
    def ids(self) -> list[str]:
        """The ids the entry names: area, link, cluster, binding constraint,
        storage constraint."""
        ids = (
            self.area,
            self.link,
            self.cluster,
            self.binding_constraint_id,
            self.storage_constraint,
        )
        return [v for v in ids if v is not None]


Operand = Union[float, str, ObjectProperties]
Operands = Annotated[list[Operand], Field(min_length=1)]


class Operation(ModifiedBaseModel):
    """`multiply_by` / `divide_by`: an operand or a list of operands, applied
    in turn. An operand is a constant, the id of another parameter, or a scalar
    read from the study (resolved by the preprocessor)."""

    type: Optional[str] = None
    multiply_by: Optional[Union[Operand, Operands]] = None
    divide_by: Optional[Union[Operand, Operands]] = None

    @property
    def operands(self) -> list[Operand]:
        operand = self.multiply_by if self.multiply_by is not None else self.divide_by
        if operand is None:
            return []
        return operand if isinstance(operand, list) else [operand]

    def with_operands(self, values: list[Operand]) -> "Operation":
        """This operation, its operands replaced by `values`."""
        field = "multiply_by" if self.multiply_by is not None else "divide_by"
        return self.model_copy(update={field: values})

    def execute(
        self,
        initial_value: Union[pd.DataFrame, pd.Series, float],
        preprocessed_values: Optional[Union[dict[str, float], float]] = None,
    ) -> Union[float, pd.Series, pd.DataFrame]:
        if self.type == "max":
            # The maximum of all the values, for a series or a matrix
            if isinstance(initial_value, pd.DataFrame):
                return float(initial_value.max().max())
            if isinstance(initial_value, (int, float)):
                return float(initial_value)
            return float(max(initial_value))

        multiply = self.multiply_by is not None
        if not self.operands:
            raise ValueError(
                "Operation must have at least one of 'multiply_by', 'divide_by', or 'type'"
            )
        result = initial_value
        for operand in self.operands:
            if isinstance(operand, ObjectProperties):
                raise ValueError(f"Operand {operand} must be read from the study first")
            if isinstance(operand, str):
                # The id of another parameter, whose value is in preprocessed_values
                if (
                    not isinstance(preprocessed_values, dict)
                    or operand not in preprocessed_values
                ):
                    raise ValueError(
                        f"Missing value for key '{operand}' in preprocessed_values"
                    )
                operand = preprocessed_values[operand]
            result = result * operand if multiply else result / operand
        return result


ALLOWED_TYPES: list = [
    "area",
    "binding_constraint",
    "thermal",
    "renewable",
    "link",
    "st_storage",
    "st_storage_constraint",
    "load",
    "solar",
    "wind",
    "misc_gen",
    "hydro",
]


class TableCell(ModifiedBaseModel):
    """One value of a keyed table: the row `key` (first column) and the column
    `field` (header)."""

    key: str
    field: str


class ExternalData(ModifiedBaseModel):
    """A file of the external data folder: a series file (rows are time
    steps, columns are series), or a keyed table when `cell` is set. A .csv
    has a header row, a .tsv (series only) has none."""

    file: str
    cell: Optional[TableCell] = None

    @model_validator(mode="after")
    def _check_file(self) -> "ExternalData":
        if self.cell is not None and not self.file.endswith(".csv"):
            raise ValueError(
                f"external-data '{self.file}': a cell is read from a .csv file"
            )
        return self


class ConversionValue(ModifiedBaseModel):
    object_properties: Optional[ObjectProperties] = None
    external_data: Optional[ExternalData] = None
    column: Optional[int] = Field(default=None, ge=0)
    operation: Optional[Operation] = None
    constant: Optional[float] = None

    @model_validator(mode="after")
    def _check_source(self) -> "ConversionValue":
        sources = [
            name
            for name in ("constant", "object_properties", "external_data")
            if getattr(self, name) is not None
        ]
        if len(sources) != 1:
            raise ValueError(
                f"A value must have exactly one of constant, object-properties "
                f"and external-data, got {sources or 'none'}"
            )
        if (
            self.object_properties is not None
            and self.object_properties.type not in ALLOWED_TYPES
        ):
            raise ValueError(f"Unknown value type: {self.object_properties.type}")
        is_max = self.operation is not None and self.operation.type == "max"
        if self.is_table_cell and (self.column is not None or is_max):
            raise ValueError(
                "column and type: max do not apply to an external-data cell"
            )
        source = self.object_properties
        if source is not None and source.needs_column and self.column is None:
            raise ValueError(
                f"{source.label}: its columns are distinct quantities, set column"
            )
        return self

    @property
    def is_table_cell(self) -> bool:
        return self.external_data is not None and self.external_data.cell is not None

    @property
    def single_value(self) -> Optional[str]:
        """What makes the value a single value, for messages, or None for a
        series: a constant, a maximum, an external-data cell, a scalar field."""
        if self.constant is not None:
            return "a constant"
        if self.operation is not None and self.operation.type == "max":
            return "the maximum of a series"
        if self.is_table_cell:
            return "an external-data cell"
        source = self.object_properties
        if source is not None and not source.is_series:
            return source.label
        return None


class PropertyConversionValue(ConversionValue):
    constant: Optional[Union[float, str]] = None  # type: ignore[assignment]

    @model_validator(mode="after")
    def _check_property_source(self) -> "PropertyConversionValue":
        # A property is a single value
        if self.external_data is not None and self.external_data.cell is None:
            raise ValueError("external-data of a property must set a cell")
        return self


class ParameterConversionConfig(ModifiedBaseModel):
    id: str
    time_dependent: bool = False
    scenario_dependent: bool = False
    value: ConversionValue

    @model_validator(mode="after")
    def _check_dependencies(self) -> "ParameterConversionConfig":
        """The declared dependencies match the shape of the value read. An
        external series is checked when read: its shape is unknown here."""
        value = self.value
        single_value = value.single_value
        if single_value is not None:
            if self.time_dependent or self.scenario_dependent:
                self._reject(
                    f"{single_value} is a single value",
                    "neither time- nor scenario-dependent",
                )
            return self
        if value.column is not None and self.scenario_dependent:
            self._reject(
                f"column {value.column} is a single series", "scenario-independent"
            )
        source = value.object_properties
        if source is None:
            return self
        if not self.time_dependent:
            self._reject(f"{source.label} is a series", "time-dependent")
        if (
            value.column is None
            and source.has_scenario_series
            and not self.scenario_dependent
        ):
            self._reject(
                f"{source.label} has one series per scenario",
                "scenario-dependent, or read one column",
            )
        return self

    def _reject(self, reason: str, expected: str) -> NoReturn:
        raise ValueError(
            f"Parameter '{self.id}': {reason}, the parameter must be {expected}"
        )


class PropertyConversionConfig(ModifiedBaseModel):
    id: str
    value: PropertyConversionValue


class ComponentConversionConfig(ModifiedBaseModel):
    id: str
    scenario_group: Optional[str] = None
    parameters: list[ParameterConversionConfig]
    properties: list[PropertyConversionConfig] = Field(default_factory=list)


class AreaConnectionConversionConfig(ModifiedBaseModel):
    component: str
    port: str
    area: str


class PortConnectionConversionConfig(ModifiedBaseModel):
    component1: str
    port1: str
    component2: str
    port2: str
    # Modes the connection is kept in; area connections are hybrid only
    modes: list[ConversionMode] = Field(default_factory=lambda: [ConversionMode.FULL])


class TemplateParameter(ModifiedBaseModel):
    """The study objects of a `type`, those that `include` and `exclude` keep,
    and the `placeholders` replaced by their attributes: {attribute:
    placeholder}, e.g. {area: ${area}, cluster: ${thermal}}."""

    type: ObjectKind
    placeholders: Annotated[dict[str, str], Field(min_length=1)]
    description: Optional[str] = None
    include: Optional[list[ObjectSelector]] = None
    exclude: Optional[list[ObjectSelector]] = None
    # On a binding_constraint parameter: the parameters listing its terms,
    # which create no instance but repeat the TERM_FIELDS items
    terms: Optional[list["TemplateParameter"]] = None

    @model_validator(mode="after")
    def _check_placeholders(self) -> "TemplateParameter":
        attributes = PLACEHOLDER_ATTRIBUTES[self.type]
        if unknown := sorted(self.placeholders.keys() - {*attributes}):
            raise ValueError(
                f"Unknown placeholder attributes {unknown} of type {self.type}, "
                f"expected {', '.join(attributes)}"
            )
        for placeholder in self.placeholders.values():
            if not re.fullmatch(r"\$\{\w+\}", placeholder, re.ASCII):
                raise ValueError(
                    f"Invalid placeholder '{placeholder}', expected the form "
                    f"'${{name}}'"
                )
        if len({*self.placeholders.values()}) < len(self.placeholders):
            raise ValueError(
                f"A placeholder is declared for several attributes: "
                f"{self.placeholders}"
            )
        return self

    @property
    def study_exclusions(self) -> list[ObjectSelector]:
        """The `{type: study}` entries of `exclude`: if one matches the study
        settings, the template applies to no object."""
        return [e for e in self.exclude or [] if e.type == STUDY_ENTRY_TYPE]

    @property
    def object_exclusions(self) -> list[ObjectSelector]:
        """The entries of `exclude` matched against each object."""
        return [e for e in self.exclude or [] if e.type != STUDY_ENTRY_TYPE]

    def placeholder_attributes(self) -> dict[str, str]:
        """{placeholder: attribute of the object}: the placeholders declared
        and those they give (DERIVED_PLACEHOLDERS)."""
        attributes = {}
        for attribute, placeholder in self.placeholders.items():
            attributes[placeholder] = attribute
            for suffix, derived in DERIVED_PLACEHOLDERS.get(attribute, {}).items():
                attributes[f"{placeholder[:-1]}.{suffix}}}"] = derived
        return attributes


class TemplateBody(ModifiedBaseModel):
    """The fields shared by a conversion template and its instances: what a
    study object is converted to (the GEMS model, components and connections)
    and, in hybrid mode, the legacy objects to delete.

    Not used on its own: a ConversionTemplate holds these fields with
    placeholders such as ${area}, a TemplateInstance with the ids of one study
    object.
    """

    name: str
    model: str
    components: list[ComponentConversionConfig]
    connections: list[PortConnectionConversionConfig] = Field(default_factory=list)
    area_connections: list[AreaConnectionConversionConfig] = Field(default_factory=list)
    legacy_objects_to_delete: list[ObjectOrColumn] = Field(default_factory=list)


class TemplateInstance(TemplateBody):
    """A ConversionTemplate instantiated for one area, link or cluster (see
    `ConversionTemplate.instantiate`): the same body, every placeholder replaced
    by the ids of that object. This is what the converter turns into GEMS
    components."""


class ConversionTemplate(TemplateBody):
    """A conversion template as read from YAML: the body, with placeholders
    such as ${area}, and the template parameter, which says what the template
    is instantiated for (`for_each`), which objects it keeps (`include`) and
    which it skips (`exclude`). Instantiated once per study object."""

    generator_version_compatibility: Optional[str] = None
    template_parameters: list[TemplateParameter] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_template(self) -> "ConversionTemplate":
        # A template is instantiated for each link, area, cluster or binding
        # constraint, which its single parameter defines (see `for_each`)
        if len(self.template_parameters) != 1:
            raise ValueError(
                f"Template '{self.name}' must have exactly one template "
                f"parameter, got {len(self.template_parameters)}"
            )
        if not re.fullmatch(r"[^.]+\.[^.]+", self.model):
            raise ValueError(
                f"Template '{self.name}': model must be "
                f"'<library id>.<model id>', got '{self.model}'"
            )
        for parameter in self.all_parameters:
            # `include:` with its entries commented out would convert every object
            if "include" in parameter.model_fields_set and not parameter.include:
                raise ValueError(
                    f"Template '{self.name}': include must not be empty: remove it "
                    f"to convert every object"
                )
            self._check_entries("include", parameter.include or [], parameter.type)
            self._check_entries("exclude", parameter.exclude or [], parameter.type)
            entries = parameter.model_dump_json(include={"include", "exclude"})
            self._check_placeholders(entries, [parameter])
        self._check_term_parameters()
        self._check_placeholders(self._body_json(), self.all_parameters)
        self._check_term_placeholders()
        self._check_external_data_files()
        for component in self.components:
            self._check_component(component)
        for item in self.legacy_objects_to_delete:
            if item.column is not None and item.type not in MATRIX_TYPES_TO_GET_METHOD:
                raise ValueError(
                    f"Template '{self.name}': legacy object {item.set_fields} can "
                    f"set column only on {', '.join(MATRIX_TYPES_TO_GET_METHOD)}"
                )
        return self

    def _check_component(self, component: ComponentConversionConfig) -> None:
        """A scenario-group exactly when a parameter is scenario-dependent, and
        parameter operands that are scalars declared before."""
        name = f"Template '{self.name}', component '{component.id}'"
        # GemsPy maps MC year k to column k of the series of a component
        # without scenario group, unlike the legacy scenario builder
        dependent = [p.id for p in component.parameters if p.scenario_dependent]
        if dependent and component.scenario_group is None:
            raise ValueError(
                f"{name}: scenario-dependent parameters {dependent} need a "
                f"scenario-group"
            )
        if not dependent and component.scenario_group is not None:
            raise ValueError(
                f"{name}: scenario-group without scenario-dependent parameter"
            )
        scalars: set[str] = set()
        for parameter in component.parameters:
            operation = parameter.value.operation
            for operand in operation.operands if operation is not None else []:
                if isinstance(operand, str) and operand not in scalars:
                    raise ValueError(
                        f"{name}, parameter '{parameter.id}': operand '{operand}' "
                        f"must be a parameter declared before it, neither time- "
                        f"nor scenario-dependent"
                    )
            if not (parameter.time_dependent or parameter.scenario_dependent):
                scalars.add(parameter.id)

    def _check_term_parameters(self) -> None:
        """Only a binding_constraint parameter has terms, not empty, which
        list its thermal or link terms, with distinct placeholders."""
        if "terms" not in self.parameter.model_fields_set:
            return
        if self.for_each != ObjectKind.BINDING_CONSTRAINT:
            raise ValueError(
                f"Template '{self.name}': only a binding_constraint parameter "
                f"has terms"
            )
        # `terms:` with its entries commented out would convert no term
        if not self.parameter.terms:
            raise ValueError(f"Template '{self.name}': terms must not be empty")
        placeholders = {*self.parameter.placeholder_attributes()}
        for parameter in self.term_parameters:
            if parameter.study_exclusions:
                raise ValueError(
                    f"Template '{self.name}': only the template parameter "
                    f"excludes {STUDY_ENTRY_TYPE} entries, not a parameter of terms"
                )
            if parameter.type not in TERM_KINDS or parameter.terms is not None:
                raise ValueError(
                    f"Template '{self.name}': a parameter of terms lists the "
                    f"terms of one of {', '.join(TERM_KINDS)}, without terms, "
                    f"got {parameter.type}"
                )
            given = {*parameter.placeholder_attributes()}
            if placeholders & given:
                raise ValueError(
                    f"Template '{self.name}': several parameters declare "
                    f"{sorted(placeholders & given)}"
                )
            placeholders |= given

    def _check_entries(
        self, key: str, entries: list[ObjectSelector], parameter_kind: ObjectKind
    ) -> None:
        """Check the entries of `include` or `exclude` (`key`) of a parameter
        of objects of `parameter_kind`: each must be able to match one of them (see
        `templates.matches`)."""
        for entry in entries:
            label = f"{key} entry {entry.set_fields}"
            # An ill-formed entry would silently match nothing, or more than
            # meant: {type: area, area: fr, cluster: c} matches the whole area fr
            fields = (*ENTRY_FIELDS.get(entry.type, ()), "filter")
            given = set(entry.set_fields) - {"type"}
            if entry.type not in ENTRY_FILTER_KEYS or not given or given - {*fields}:
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, its type must be "
                    f"one of {', '.join(ENTRY_FILTER_KEYS)} and it must set only "
                    f"some of {', '.join(fields)}"
                )
            # filter: {} would match every object of the type
            if entry.filter == {}:
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, filter must not "
                    f"be empty"
                )
            # A misspelt key would match nothing
            known = ENTRY_FILTER_KEYS[entry.type]
            if unknown := sorted(set(entry.filter or {}) - known):
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, unknown "
                    f"{entry.type} filter keys {unknown}"
                )
            # null is for a series only, and the only value it takes
            for filter_key, value in (entry.filter or {}).items():
                if is_series_key(filter_key) != (value is None):
                    raise ValueError(
                        f"Template '{self.name}': invalid {label}, a series key "
                        f"of filter takes null (empty or all zeros), a property "
                        f"key a value: '{filter_key}' got {value!r}"
                    )
                # It would not be replaced, and match nothing
                if isinstance(value, str) and PLACEHOLDER_PATTERN.search(value):
                    raise ValueError(
                        f"Template '{self.name}': invalid {label}, only the ids "
                        f"can use placeholders, not filter"
                    )
            if entry.type == STUDY_ENTRY_TYPE:
                self._check_study_entry(key, label, entry)
                continue
            # An area datum (load, hydro...) is not an object: it only filters
            # the areas
            is_datum = entry.type in AREA_DATA_TYPES
            if is_datum and entry.filter is None:
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, an entry of type "
                    f"{entry.type} must set filter"
                )
            kind = ObjectKind.AREA if is_datum else entry.type
            # Only an area entry or one of the kind of the parameter can match;
            # a binding constraint has no area
            allowed = dict.fromkeys(
                (parameter_kind,)
                if parameter_kind == ObjectKind.BINDING_CONSTRAINT
                else (ObjectKind.AREA, parameter_kind)
            )
            if kind not in allowed:
                raise ValueError(
                    f"Template '{self.name}': {label} never matches, the "
                    f"parameter is a {parameter_kind}: only {' and '.join(allowed)} "
                    f"entries apply"
                )
            # filter reads the objects of the parameter: an area entry cannot
            # filter clusters or links on their area's
            if entry.filter is not None and kind != parameter_kind:
                raise ValueError(
                    f"Template '{self.name}': {label} never matches, the "
                    f"parameter is a {parameter_kind}: only {parameter_kind} "
                    f"entries can set filter"
                )

    def _check_study_entry(self, key: str, label: str, entry: ObjectSelector) -> None:
        """A study entry is in an exclude, with known values of the settings."""
        # The entries of an include are alternatives: the objects of the
        # others would be kept in any study
        if key != "exclude":
            raise ValueError(
                f"Template '{self.name}': invalid {label}, a {STUDY_ENTRY_TYPE} "
                f"entry only applies in exclude"
            )
        # A misspelt value would match no study
        for setting, value in (entry.filter or {}).items():
            enum = STUDY_SETTING_ENUMS.get(setting)
            if enum and not any(equals_value(member, value) for member in enum):
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, '{setting}' "
                    f"takes one of {[member.value for member in enum]}, "
                    f"got {value!r}"
                )

    def _check_placeholders(
        self, text: str, parameters: Sequence[TemplateParameter]
    ) -> None:
        """A placeholder that none of `parameters` declares, e.g. ${thermal} in
        a renewable template, would only fail when the template is instantiated,
        or match nothing in an entry."""
        placeholders = {p for x in parameters for p in x.placeholder_attributes()}
        for match in PLACEHOLDER_PATTERN.finditer(text):
            if match.group() not in placeholders:
                raise ValueError(
                    f"Template '{self.name}': unknown placeholder "
                    f"'{match.group()}', expected one of {sorted(placeholders)}"
                )

    def _check_term_placeholders(self) -> None:
        """The placeholders of a term parameter are only allowed in the items
        of TERM_FIELDS, which are repeated for each of its terms, one term
        parameter per item."""
        for key, value in json.loads(self._body_json()).items():
            items = value if key in TERM_FIELDS else [value]
            for item in items:
                lists = self._term_parameters_in(json.dumps(item))
                if lists and key not in TERM_FIELDS:
                    raise ValueError(
                        f"Template '{self.name}': the placeholders of the terms "
                        f"are only allowed in "
                        f"{', '.join(TERM_FIELDS)}, found in {key}"
                    )
                if len(lists) > 1:
                    raise ValueError(
                        f"Template '{self.name}': an item of {key} uses the "
                        f"terms of several parameters: {item}"
                    )

    def _term_parameters_in(self, text: str) -> list[int]:
        """The indexes in `term_parameters` of those whose placeholders are in
        `text`."""
        return [
            index
            for index, parameter in enumerate(self.term_parameters)
            if any(p in text for p in parameter.placeholder_attributes())
        ]

    def _check_external_data_files(self) -> None:
        """A link id contains " / ", which breaks a file path."""
        for parameter in self.all_parameters:
            link = parameter.placeholders.get("link")
            if link is None:
                continue
            for component in self.components:
                values: list[ConversionValue] = [
                    *(param.value for param in component.parameters),
                    *(prop.value for prop in component.properties),
                ]
                for value in values:
                    if value.external_data and link in value.external_data.file:
                        areas = parameter.placeholder_attributes().keys() - {link}
                        raise ValueError(
                            f"Template '{self.name}': '{link}' in the external-data "
                            f"file '{value.external_data.file}', use the areas of "
                            f"the link: {sorted(areas)}"
                        )

    def _body_json(self) -> str:
        # json.dumps, unlike model_dump_json, keeps inf and nan constants
        return json.dumps(self.model_dump(include=set(TemplateBody.model_fields)))

    @property
    def parameter(self) -> TemplateParameter:
        """The template parameter, the only one (checked at load)."""
        return self.template_parameters[0]

    @property
    def term_parameters(self) -> list[TemplateParameter]:
        """The parameters listing the terms of a binding constraint."""
        return self.parameter.terms or []

    @property
    def all_parameters(self) -> list[TemplateParameter]:
        """The template parameter and the term parameters."""
        return [self.parameter, *self.term_parameters]

    @property
    def for_each(self) -> ObjectKind:
        """The type of the study objects this template is instantiated for."""
        return self.parameter.type

    def instantiate(
        self,
        substitutions: Mapping[str, str],
        term_substitutions: Sequence[Sequence[Mapping[str, str]]] = (),
    ) -> TemplateInstance:
        """Return the template for one study object: each placeholder of
        `substitutions` replaced by its value in every string.

        Each item of TERM_FIELDS with the placeholders of a term parameter is
        repeated for each of its terms, `term_substitutions` giving those of
        each term, in the order of `term_parameters`."""
        if len(term_substitutions) != len(self.term_parameters):
            raise ValueError(
                f"Template '{self.name}': {len(self.term_parameters)} term lists "
                f"expected, got {len(term_substitutions)}"
            )
        body = json.loads(self._body_json())
        for key in TERM_FIELDS:
            items = []
            for item in body[key]:
                text = json.dumps(item)
                lists = self._term_parameters_in(text)
                if not lists:
                    items.append(item)
                    continue
                items += [
                    json.loads(substitute(text, obj))
                    for obj in term_substitutions[lists[0]]
                ]
            body[key] = items
        text = substitute(json.dumps(body), substitutions)
        # Unknown placeholders are rejected at load, and `substitutions` gives
        # every placeholder of the parameter
        assert not PLACEHOLDER_PATTERN.search(
            text
        ), f"Template '{self.name}': placeholder left after substitution"
        return TemplateInstance.model_validate_json(text)


def parse_conversion_template(input_template: TextIO) -> ConversionTemplate:
    tree = safe_load(input_template)
    return ConversionTemplate.model_validate(tree["template"])


def parse_library(path: str) -> LibrarySchema:
    try:
        with Path(path).open("r", encoding="utf-8") as file:
            return parse_yaml_library(file)
    except Exception as e:
        raise ValueError(f"Failed to parse library file {path}: {e}") from e

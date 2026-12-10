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
from typing import Mapping, Optional, Sequence, TextIO, Union

import pandas as pd
from gems_craft.model.parsing import LibrarySchema, parse_yaml_library
from pydantic import BaseModel, Field, model_validator
from yaml import safe_load

from antares_gems_converter.input_converter.src.config import (
    ENTRY_FILTER_KEYS,
    MATRIX_TYPES_TO_GET_METHOD,
    is_area_datum,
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


CLUSTER_KINDS = (ObjectKind.THERMAL, ObjectKind.RENEWABLE, ObjectKind.ST_STORAGE)
# The kinds of the terms of a binding constraint (see TemplateParameter.terms)
TERM_KINDS = (ObjectKind.THERMAL, ObjectKind.LINK)
# Attributes of a link that templates can reference as ${link}.<attribute>
LINK_ATTRIBUTES = ("area_from_id", "area_to_id")
LINK_ATTRIBUTE_PATTERN = re.compile(r"\$\{link\}\.(\w*)")
PLACEHOLDER_PATTERN = re.compile(r"\$\{[^}]*\}")
# Fields an entry of include or exclude can set besides filter, by type
# (area and cluster for a cluster type)
ENTRY_FIELDS: dict[str, tuple[str, ...]] = {
    ObjectKind.AREA: ("area",),
    ObjectKind.LINK: ("link",),
    ObjectKind.BINDING_CONSTRAINT: ("binding_constraint_id",),
    "hydro": ("area",),
    **{matrix_type: ("area", "column") for matrix_type in MATRIX_TYPES_TO_GET_METHOD},
}
# The body fields whose items are repeated for each term of a term parameter
TERM_FIELDS = ("components", "connections", "area_connections")


def substitute(text: str, substitutions: Mapping[str, str]) -> str:
    """Replace in `text` each placeholder of `substitutions`, in one pass: the
    longest first ("${link}.area_from_id." before "${link}"), and no value
    substituted again. `text` is JSON: values are escaped as JSON."""
    if not substitutions:
        return text
    pattern = re.compile(
        "|".join(map(re.escape, sorted(substitutions, key=len, reverse=True)))
    )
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
    field: Optional[str] = None
    # A column of a matrix: in include, exclude and legacy-objects-to-delete
    # entries (a parameter value gives it beside its object-properties)
    column: Optional[int] = None


class ObjectSelector(ObjectProperties):
    """The objects an include or exclude entry matches."""

    # The values of the properties of the objects matched, e.g. {must_run: true}
    # (null: unset), or null for a series empty or all zeros, e.g. {ror: null}
    # (see ENTRY_FILTER_KEYS)
    filter: Optional[dict[str, Union[bool, float, str, None]]] = None

    @property
    def ids(self) -> list[str]:
        """The ids the entry names: area, link, cluster, binding constraint."""
        return [
            v
            for v in (self.area, self.link, self.cluster, self.binding_constraint_id)
            if v is not None
        ]


Operand = Union[float, str, ObjectProperties]


class Operation(ModifiedBaseModel):
    """`multiply_by` / `divide_by`: an operand or a list of operands, applied
    in turn. An operand is a constant, the id of another parameter, or a scalar
    read from the study (resolved by the preprocessor)."""

    type: Optional[str] = None
    multiply_by: Optional[Union[Operand, list[Operand]]] = None
    divide_by: Optional[Union[Operand, list[Operand]]] = None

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
            if isinstance(initial_value, pd.Series):
                return float(max(initial_value))
            return float(initial_value)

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
    "load",
    "solar",
    "wind",
    "misc_gen",
    "hydro",
]


class ConversionValue(ModifiedBaseModel):
    object_properties: Optional[ObjectProperties] = None
    column: Optional[int] = None
    operation: Optional[Operation] = None
    constant: Optional[float] = None

    def check_validity(self) -> bool:
        if not self.object_properties:
            raise ValueError(f"Object properties from {self} must not be None")
        if self.object_properties.type not in ALLOWED_TYPES:
            raise ValueError(f"Unknown value type: {self.object_properties.type}")
        return True


class PropertyConversionValue(ConversionValue):
    constant: Optional[Union[float, str]] = None  # type: ignore[assignment]


class ParameterConversionConfig(ModifiedBaseModel):
    id: str
    time_dependent: bool = False
    scenario_dependent: bool = False
    value: ConversionValue


class PropertyConversionConfig(ModifiedBaseModel):
    id: str
    value: PropertyConversionValue


class ComponentConversionConfig(ModifiedBaseModel):
    id: str
    scenario_group: Optional[str] = None
    parameters: list[ParameterConversionConfig]
    properties: list[PropertyConversionConfig] = Field(default_factory=list)


class ReferencedLegacyObjects(ModifiedBaseModel):
    id: str
    object_properties: ObjectProperties


class SelectionEntry(ModifiedBaseModel):
    """An entry of include or exclude."""

    id: str
    object_properties: ObjectSelector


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
    name: str
    description: Optional[str] = None
    cluster_type: Optional[str] = None
    include: Optional[list[SelectionEntry]] = None
    exclude: Optional[list[SelectionEntry]] = None
    # On a binding_constraint parameter: the parameters listing its terms, one
    # per kind, which create no instance but repeat the TERM_FIELDS items
    terms: Optional[list["TemplateParameter"]] = None

    @property
    def kind(self) -> ObjectKind:
        """The type of the objects of this parameter."""
        return ObjectKind(self.cluster_type or self.name)

    def placeholders(self) -> set[str]:
        """The placeholders this parameter gives (attributes are checked
        apart: `${link}.area_from_id` contains `${link}`)."""
        if self.name in (ObjectKind.BINDING_CONSTRAINT, ObjectKind.LINK):
            return {f"${{{self.name}}}"}
        if self.cluster_type is not None:
            return {"${area}", f"${{{self.cluster_type}}}"}
        return {"${area}"}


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
    legacy_objects_to_delete: list[ReferencedLegacyObjects] = Field(
        default_factory=list
    )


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
        for parameter in [self.parameter, *self.term_parameters]:
            self._check_parameter(parameter)
        self._check_term_parameters()
        body_json = self._body_json()
        # A typo such as ${link}.area_frm_id would be substituted as ${link}
        # and leave no placeholder for `instantiate` to report
        for match in LINK_ATTRIBUTE_PATTERN.finditer(body_json):
            if match.group(1) not in LINK_ATTRIBUTES:
                raise ValueError(
                    f"Template '{self.name}': unknown link attribute "
                    f"'{match.group()}', expected one of {list(LINK_ATTRIBUTES)}"
                )
        # A placeholder no parameter gives, e.g. ${thermal} in a renewable
        # template, would only fail when the template is instantiated
        placeholders = self._placeholders()
        for match in PLACEHOLDER_PATTERN.finditer(body_json):
            if match.group() not in placeholders:
                raise ValueError(
                    f"Template '{self.name}': unknown placeholder "
                    f"'{match.group()}', expected one of {sorted(placeholders)}"
                )
        self._check_term_placeholders()
        for item in self.legacy_objects_to_delete:
            deleted = item.object_properties
            if (
                deleted.column is not None
                and deleted.type not in MATRIX_TYPES_TO_GET_METHOD
            ):
                raise ValueError(
                    f"Template '{self.name}': legacy object '{item.id}' can set "
                    f"column only on {', '.join(MATRIX_TYPES_TO_GET_METHOD)}"
                )
        return self

    def _check_parameter(self, parameter: TemplateParameter) -> None:
        """Check the name, cluster-type, include and exclude of `parameter`."""
        if parameter.name not in (
            ObjectKind.AREA,
            ObjectKind.LINK,
            ObjectKind.BINDING_CONSTRAINT,
        ):
            raise ValueError(
                f"Template '{self.name}': the template parameter must be named "
                f"'area', 'link' or 'binding_constraint', got '{parameter.name}'"
            )
        if parameter.cluster_type is not None and (
            parameter.name != ObjectKind.AREA
            or parameter.cluster_type not in CLUSTER_KINDS
        ):
            raise ValueError(
                f"Template '{self.name}': cluster-type must be one of "
                f"{', '.join(CLUSTER_KINDS)} on an 'area' parameter, "
                f"got '{parameter.cluster_type}'"
            )
        # `include:` with its entries commented out would convert every object
        if "include" in parameter.model_fields_set and not parameter.include:
            raise ValueError(
                f"Template '{self.name}': include must not be empty: remove it "
                f"to convert every object"
            )
        self._check_entries("include", parameter.include or [], parameter.kind)
        self._check_entries("exclude", parameter.exclude or [], parameter.kind)

    def _check_term_parameters(self) -> None:
        """Only a binding_constraint parameter has terms, not empty, which
        list its thermal or link terms, with distinct placeholders."""
        if self.parameter.terms is None:
            return
        if self.for_each != ObjectKind.BINDING_CONSTRAINT:
            raise ValueError(
                f"Template '{self.name}': only a binding_constraint parameter "
                f"has terms"
            )
        # `terms:` with its entries commented out would reject every term
        if not self.parameter.terms:
            raise ValueError(f"Template '{self.name}': terms must not be empty")
        placeholders: set[str] = set()
        for parameter in self.term_parameters:
            if parameter.kind not in TERM_KINDS or parameter.terms is not None:
                raise ValueError(
                    f"Template '{self.name}': a parameter of terms lists the "
                    f"terms of one of {', '.join(TERM_KINDS)}, without terms, "
                    f"got {parameter.kind}"
                )
            if placeholders & parameter.placeholders():
                raise ValueError(
                    f"Template '{self.name}': several parameters give "
                    f"{sorted(placeholders & parameter.placeholders())}"
                )
            placeholders |= parameter.placeholders()

    def _check_entries(
        self, key: str, entries: list[SelectionEntry], parameter_kind: ObjectKind
    ) -> None:
        """Check the entries of `include` or `exclude` (`key`) of a parameter
        of objects of `parameter_kind`: each must be able to match one of them (see
        `templates.matches`)."""
        for entry in entries:
            properties = entry.object_properties
            set_fields = {name: v for name, v in properties if v is not None}
            label = f"{key} entry '{entry.id}' {set_fields}"
            # An ill-formed entry would silently match nothing, or more than
            # meant: {type: area, area: fr, cluster: c} matches the whole area fr
            fields = (
                *ENTRY_FIELDS.get(properties.type, ("area", "cluster")),
                "filter",
            )
            given = set(set_fields) - {"type"}
            if (
                properties.type not in ENTRY_FILTER_KEYS
                or not given
                or given - {*fields}
            ):
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, its type must be "
                    f"one of {', '.join(ENTRY_FILTER_KEYS)} and it must set only "
                    f"some of {', '.join(fields)}"
                )
            # filter: {} would match every object of the type
            if properties.filter == {}:
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, filter must not "
                    f"be empty"
                )
            # A misspelt key would match nothing
            known = ENTRY_FILTER_KEYS[properties.type]
            if unknown := sorted(set(properties.filter or {}) - known):
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, unknown "
                    f"{properties.type} filter keys {unknown}"
                )
            # A series is only filtered on being empty or all zeros (null)
            for filter_key, value in (properties.filter or {}).items():
                if is_series_key(filter_key) and value is not None:
                    raise ValueError(
                        f"Template '{self.name}': invalid {label}, a series key "
                        f"of filter only takes null (empty or all zeros): "
                        f"'{filter_key}' got {value!r}"
                    )
            # An area datum (load, hydro...) is not an object: it is read, as
            # in a parameter value, on its area (${area}: the object's), and
            # only filters it
            is_datum = is_area_datum(properties.type)
            if is_datum and (properties.filter is None or properties.area is None):
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, an entry of type "
                    f"{properties.type} must set area and filter"
                )
            kind = ObjectKind.AREA if is_datum else properties.type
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
            if properties.filter is not None and kind != parameter_kind:
                raise ValueError(
                    f"Template '{self.name}': {label} never matches, the "
                    f"parameter is a {parameter_kind}: only {parameter_kind} "
                    f"entries can set filter"
                )
            # ${area} is the only placeholder, substituted in a cluster or
            # area datum entry only: {type: area, area: ${area}} matches no area
            ids = " ".join(properties.ids)
            if properties.type in CLUSTER_KINDS or is_datum:
                ids = ids.replace("${area}", "")
            if leftover := PLACEHOLDER_PATTERN.search(ids):
                raise ValueError(
                    f"Template '{self.name}': {label} never matches, "
                    f"'{leftover.group()}' is not substituted in an entry of "
                    f"type {properties.type}"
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
            if any(p in text for p in parameter.placeholders())
        ]

    def _placeholders(self) -> set[str]:
        """The placeholders the template parameters give (attributes are
        checked apart: `${link}.area_from_id` contains `${link}`)."""
        return set[str]().union(
            *(p.placeholders() for p in [self.parameter, *self.term_parameters])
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
    def for_each(self) -> ObjectKind:
        """The type of the study objects this template is instantiated for."""
        return self.parameter.kind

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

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
from dataclasses import fields as dataclass_fields
from enum import StrEnum
from pathlib import Path
from typing import Mapping, Optional, TextIO, Union

import pandas as pd
from gems_craft.model.parsing import LibrarySchema, parse_yaml_library
from pydantic import BaseModel, Field, model_validator
from yaml import safe_load

from antares_gems_converter.input_converter.src.config import (
    OBJECT_KIND_TO_PROPERTIES_CLASS,
)


class ObjectKind(StrEnum):
    """Type of the study objects that a template is instantiated for."""

    AREA = "area"
    LINK = "link"
    THERMAL = "thermal"
    RENEWABLE = "renewable"
    ST_STORAGE = "st_storage"


CLUSTER_KINDS = (ObjectKind.THERMAL, ObjectKind.RENEWABLE, ObjectKind.ST_STORAGE)
# Attributes of a link that templates can reference as ${link}.<attribute>
LINK_ATTRIBUTES = ("area_from_id", "area_to_id")
LINK_ATTRIBUTE_PATTERN = re.compile(r"\$\{link\}\.(\w*)")
BARE_LINK_PATTERN = re.compile(r"\$\{link\}(?!\.)")
PLACEHOLDER_PATTERN = re.compile(r"\$\{[^}]*\}")
# Fields an entry of include or exclude can set besides filter, by type
# (area and cluster for a cluster type)
ENTRY_FIELDS: dict[str, tuple[str, ...]] = {
    ObjectKind.AREA: ("area",),
    ObjectKind.LINK: ("link",),
}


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


class ObjectSelector(ObjectProperties):
    """The objects an include or exclude entry matches."""

    # The values of the antares-craft properties of the objects matched,
    # e.g. {must_run: true}
    filter: Optional[dict[str, Union[bool, float, str]]] = None


class Operation(ModifiedBaseModel):
    """`multiply_by` / `divide_by`: a constant, the id of another parameter, or
    a scalar read from the study (resolved by the preprocessor)."""

    type: Optional[str] = None
    multiply_by: Optional[Union[float, str, ObjectProperties]] = None
    divide_by: Optional[Union[float, str, ObjectProperties]] = None

    @property
    def operand(self) -> Optional[Union[float, str, ObjectProperties]]:
        return self.multiply_by if self.multiply_by is not None else self.divide_by

    def with_operand(self, value: float) -> "Operation":
        """This operation, its operand replaced by `value`."""
        field = "multiply_by" if self.multiply_by is not None else "divide_by"
        return self.model_copy(update={field: value})

    def execute(
        self,
        initial_value: Union[pd.DataFrame, pd.Series, float],
        preprocessed_values: Optional[Union[dict[str, float], float]] = None,
    ) -> Union[float, pd.Series, pd.DataFrame]:
        if self.type == "max":
            # The maximum of all the values, for a series or a matrix
            if isinstance(initial_value, pd.DataFrame):
                return float(initial_value.max().max())
            return float(max(initial_value))  # type: ignore

        multiply = self.multiply_by is not None
        operand = self.operand
        if operand is None:
            raise ValueError(
                "Operation must have at least one of 'multiply_by', 'divide_by', or 'type'"
            )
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
        return initial_value * operand if multiply else initial_value / operand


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


class TableCell(ModifiedBaseModel):
    """One value of a keyed table: the row `key` (first column) and the column
    `field` (header)."""

    key: str
    field: str


class ExternalData(ModifiedBaseModel):
    """A file of the external data folder: a series file (rows are time
    steps, columns are series), or a keyed table when `cell` is set. Only a .tsv
    series file has no header."""

    file: str
    cell: Optional[TableCell] = None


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
        if self.is_table_cell and self.column is not None:
            raise ValueError("column does not apply to an external-data cell")
        return self

    @property
    def is_table_cell(self) -> bool:
        return self.external_data is not None and self.external_data.cell is not None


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
        if self.value.is_table_cell and (
            self.time_dependent or self.scenario_dependent
        ):
            raise ValueError(
                f"Parameter '{self.id}': an external-data cell is a single value, "
                f"the parameter must be neither time- nor scenario-dependent"
            )
        return self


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


class TemplateParameter(ModifiedBaseModel):
    name: str
    description: Optional[str] = None
    cluster_type: Optional[str] = None
    include: Optional[list[SelectionEntry]] = None
    exclude: Optional[list[SelectionEntry]] = None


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
        # A template is instantiated for each link, area or cluster of a given
        # type, which its single parameter defines (see `for_each`)
        if len(self.template_parameters) != 1:
            raise ValueError(
                f"Template '{self.name}' must have exactly one template "
                f"parameter, got {len(self.template_parameters)}"
            )
        parameter = self.parameter
        if parameter.name not in (ObjectKind.AREA, ObjectKind.LINK):
            raise ValueError(
                f"Template '{self.name}': the template parameter must be named "
                f"'area' or 'link', got '{parameter.name}'"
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
        # A typo such as ${link}.area_frm_id would be substituted as ${link}
        # and leave no placeholder for `instantiate` to report
        for match in LINK_ATTRIBUTE_PATTERN.finditer(self._body_json()):
            if match.group(1) not in LINK_ATTRIBUTES:
                raise ValueError(
                    f"Template '{self.name}': unknown link attribute "
                    f"'{match.group()}', expected one of {list(LINK_ATTRIBUTES)}"
                )
        # A placeholder no parameter gives, e.g. ${thermal} in a renewable
        # template, would only fail when the template is instantiated
        placeholders = self._placeholders()
        for match in PLACEHOLDER_PATTERN.finditer(self._body_json()):
            if match.group() not in placeholders:
                raise ValueError(
                    f"Template '{self.name}': unknown placeholder "
                    f"'{match.group()}', expected one of {sorted(placeholders)}"
                )
        # A link id contains " / ", which breaks a file path or a table key
        for comp in self.components:
            items: list[Union[ParameterConversionConfig, PropertyConversionConfig]]
            items = [*comp.parameters, *comp.properties]
            for item in items:
                external = item.value.external_data
                if external is None:
                    continue
                key = external.cell.key if external.cell else ""
                if BARE_LINK_PATTERN.search(f"{external.file} {key}"):
                    raise ValueError(
                        f"Template '{self.name}', component '{comp.id}': '${{link}}' "
                        f"in the external-data of '{item.id}', use "
                        f"'${{link}}.area_from_id' and '${{link}}.area_to_id'"
                    )
        # GemsPy maps MC year k to column k of the series of a component
        # without scenario group, unlike the legacy scenario builder
        for component in self.components:
            dependent = [p.id for p in component.parameters if p.scenario_dependent]
            if dependent and component.scenario_group is None:
                raise ValueError(
                    f"Template '{self.name}', component '{component.id}': "
                    f"scenario-dependent parameters {dependent} need a "
                    f"scenario-group"
                )
        # `include:` with its entries commented out would convert every object
        if "include" in parameter.model_fields_set and not parameter.include:
            raise ValueError(
                f"Template '{self.name}': include must not be empty: remove it "
                f"to convert every object"
            )
        self._check_entries("include", parameter.include or [])
        self._check_entries("exclude", parameter.exclude or [])
        return self

    def _check_entries(self, key: str, entries: list[SelectionEntry]) -> None:
        """Check the entries of `include` or `exclude` (`key`): each must be
        able to match an object the template is instantiated for (see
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
                properties.type not in list(ObjectKind)
                or not given
                or given - {*fields}
            ):
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, its type must be "
                    f"one of {', '.join(ObjectKind)} and it must set only "
                    f"some of {', '.join(fields)}"
                )
            # filter: {} would match every object of the type
            if properties.filter == {}:
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, filter must not "
                    f"be empty"
                )
            # A misspelt property name would match nothing
            properties_class = OBJECT_KIND_TO_PROPERTIES_CLASS[properties.type]
            known = {f.name for f in dataclass_fields(properties_class)}
            if unknown := sorted(set(properties.filter or {}) - known):
                raise ValueError(
                    f"Template '{self.name}': invalid {label}, unknown "
                    f"{properties.type} properties {unknown}"
                )
            # Only an area entry or one of the kind the template is
            # instantiated for can match
            allowed = dict.fromkeys((ObjectKind.AREA, self.for_each))
            if properties.type not in allowed:
                raise ValueError(
                    f"Template '{self.name}': {label} never matches, the "
                    f"template is instantiated for each {self.for_each}: only "
                    f"{' and '.join(allowed)} entries apply"
                )
            # filter applies to the objects the template is instantiated for:
            # an area entry cannot filter clusters or links on its area's
            if properties.filter is not None and properties.type != self.for_each:
                raise ValueError(
                    f"Template '{self.name}': {label} never matches, the "
                    f"template is instantiated for each {self.for_each}: only "
                    f"{self.for_each} entries can set filter"
                )
            # ${area} is the only placeholder, substituted in a cluster entry
            # only: {type: area, area: ${area}} matches no area
            ids = " ".join(
                v for v in (properties.area, properties.link, properties.cluster) if v
            )
            if properties.type in CLUSTER_KINDS:
                ids = ids.replace("${area}", "")
            if leftover := PLACEHOLDER_PATTERN.search(ids):
                raise ValueError(
                    f"Template '{self.name}': {label} never matches, "
                    f"'{leftover.group()}' is not substituted in an entry of "
                    f"type {properties.type}"
                )

    def _placeholders(self) -> set[str]:
        """The placeholders the template parameter gives (link attributes are
        checked apart: `${link}.area_from_id` contains `${link}`)."""
        parameter = self.parameter
        if parameter.name == ObjectKind.LINK:
            return {"${link}"}
        if parameter.cluster_type is not None:
            return {"${area}", f"${{{parameter.cluster_type}}}"}
        return {"${area}"}

    def _body_json(self) -> str:
        # json.dumps, unlike model_dump_json, keeps inf and nan constants
        return json.dumps(self.model_dump(include=set(TemplateBody.model_fields)))

    @property
    def parameter(self) -> TemplateParameter:
        """The template parameter, the only one (checked at load)."""
        return self.template_parameters[0]

    @property
    def for_each(self) -> ObjectKind:
        """The type of the study objects this template is instantiated for."""
        return ObjectKind(self.parameter.cluster_type or self.parameter.name)

    def instantiate(self, substitutions: Mapping[str, str]) -> TemplateInstance:
        """Return the template for one study object: each placeholder of
        `substitutions` replaced by its value in every string."""
        # Replaced in the JSON text of the template, the values escaped as JSON,
        # in one pass: the longest placeholder matches first ("${link}.area_from_id."
        # before "${link}"), and no substituted value is substituted again
        pattern = re.compile(
            "|".join(map(re.escape, sorted(substitutions, key=len, reverse=True)))
        )
        text = pattern.sub(
            lambda match: json.dumps(substitutions[match.group()])[1:-1],
            self._body_json(),
        )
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

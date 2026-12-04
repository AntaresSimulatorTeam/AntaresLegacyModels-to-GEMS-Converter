# Copyright (c) 2024, RTE (https://www.rte-france.com)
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
"""Load the conversion templates and list the study objects they are
instantiated for."""
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence, Union

from antares.craft.model.area import Area
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.config import (
    MODEL_NAME_TO_FILE_NAME,
    TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD,
)
from antares_gems_converter.input_converter.src.parsing import (
    CLUSTER_KINDS,
    ConversionTemplate,
    ObjectKind,
    ReferencedLegacyObjects,
    parse_conversion_template,
)

MODEL_TEMPLATE_FOLDER = Path(__file__).parents[1] / "data" / "model_configuration"


@dataclass(frozen=True)
class StudyObject:
    """A link, area or cluster of the study that a template is instantiated for."""

    kind: ObjectKind
    area: Optional[str] = None
    cluster: Optional[str] = None
    link: Optional[str] = None
    area_from: Optional[str] = None
    area_to: Optional[str] = None
    # Only a cluster can be disabled
    enabled: bool = True
    # Its antares-craft properties (AreaProperties, LinkProperties, ...)
    properties: Any = field(default=None, compare=False)

    def substitutions(self) -> dict[str, str]:
        """{placeholder: value} to instantiate a template for this object."""
        if self.kind == ObjectKind.LINK:
            assert self.link and self.area_from and self.area_to
            # The attributes of parsing.LINK_ATTRIBUTES, a following "." dropped:
            # "${link}.area_from_id._node" -> "<area from>_node"
            return {
                "${link}.area_from_id.": self.area_from,
                "${link}.area_to_id.": self.area_to,
                "${link}.area_from_id": self.area_from,
                "${link}.area_to_id": self.area_to,
                "${link}": self.link,
            }
        assert self.area
        substitutions = {"${area}": self.area}
        if self.kind in CLUSTER_KINDS:
            assert self.cluster
            # The cluster placeholder is named after the cluster type
            substitutions[f"${{{self.kind}}}"] = self.cluster
        return substitutions


def load_conversion_template(model: str) -> ConversionTemplate:
    model_conversion_template_file = (
        MODEL_TEMPLATE_FOLDER / MODEL_NAME_TO_FILE_NAME[model]
    )
    if not model_conversion_template_file.exists():
        raise FileNotFoundError(
            f"The model configuration file for {model} has not been found at the location {model_conversion_template_file}"
        )
    with model_conversion_template_file.open() as template:
        return parse_conversion_template(template)


def load_conversion_templates(models: list[str]) -> dict[str, ConversionTemplate]:
    return {model: load_conversion_template(model) for model in models}


def _has_properties(
    properties: Any, expected: Optional[Mapping[str, Union[bool, float, str]]]
) -> bool:
    """Whether the antares-craft `properties` have the `expected` values: enums
    compared by value, strings case-insensitively (as Antares does groups)."""
    for name, value in (expected or {}).items():
        actual = getattr(properties, name)
        if isinstance(actual, Enum):
            actual = actual.value
        if isinstance(actual, str) and isinstance(value, str):
            actual, value = actual.casefold(), value.casefold()
        if actual != value:
            return False
    return True


def matches(obj: StudyObject, entries: Sequence[ReferencedLegacyObjects]) -> bool:
    """Whether the study object `obj` matches one of `entries`, the entries
    of the `include` or `exclude` of a template: it has each of the ids and
    property values an entry gives.

    An area entry also matches its clusters and the links it is an end of (its
    properties are checked at load to be only in area templates). In a cluster
    entry, ${area} stands for the area of the cluster.
    """
    for entry in entries:
        properties = entry.object_properties
        if properties.type == ObjectKind.AREA:
            ids_match = properties.area is None or properties.area in (
                obj.area,
                obj.area_from,
                obj.area_to,
            )
        elif properties.type == ObjectKind.LINK:
            ids_match = properties.link in (None, obj.link)
        else:
            area = obj.area or ""
            ids_match = (
                properties.type == obj.kind
                and (
                    properties.area is None
                    or properties.area.replace("${area}", area) == obj.area
                )
                and (
                    properties.cluster is None
                    or properties.cluster.replace("${area}", area) == obj.cluster
                )
            )
        if ids_match and _has_properties(obj.properties, properties.properties):
            return True
    return False


def _all_study_objects(
    kind: ObjectKind,
    study: Study,
    areas: Mapping[str, Area],
) -> Iterator[StudyObject]:
    """Yield, in study order, every link, area or cluster of `kind` of the
    study, disabled clusters included."""
    if kind == ObjectKind.LINK:
        for link in study.get_links().values():
            yield StudyObject(
                kind,
                link=link.id,
                area_from=link.area_from_id,
                area_to=link.area_to_id,
                properties=link.properties,
            )
        return
    for area in areas.values():
        if kind == ObjectKind.AREA:
            yield StudyObject(kind, area=area.id, properties=area.properties)
            continue
        clusters = getattr(area, TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD[kind])()
        for cluster_id, cluster in clusters.items():
            yield StudyObject(
                kind,
                area=area.id,
                cluster=cluster_id,
                enabled=cluster.properties.enabled,
                properties=cluster.properties,
            )


def study_objects(
    conversion_template: ConversionTemplate,
    study: Study,
    areas: Mapping[str, Area],
    logger: logging.Logger,
) -> Iterator[StudyObject]:
    """Yield, in study order, the links, areas or clusters that
    `conversion_template` is instantiated for: those matching its `include`, if
    given, except those matching its `exclude` and the disabled clusters."""
    parameter = conversion_template.parameter
    include = parameter.include
    exclude = parameter.exclude or []
    for obj in _all_study_objects(conversion_template.for_each, study, areas):
        if include is not None and not matches(obj, include):
            continue
        if matches(obj, exclude):
            continue
        # A disabled cluster contributes nothing in Antares: no component, and
        # in hybrid mode it is not deleted, so it stays, disabled, in the study
        if not obj.enabled:
            logger.warning(
                f"{obj.kind} cluster '{obj.cluster}' in area "
                f"'{obj.area}' is disabled; skipping conversion."
            )
            continue
        yield obj


def check_include_matches_study(
    conversion_template: ConversionTemplate, study: Study, areas: Mapping[str, Area]
) -> None:
    """Raise a ValueError if an entry of the `include` of `conversion_template`
    matches none of the study's objects of the template's kind, ignoring
    `exclude` and whether clusters are enabled: a misspelt id, or an area with
    no cluster of the template's type."""
    include = conversion_template.parameter.include
    if include is None:
        return
    objects = list(_all_study_objects(conversion_template.for_each, study, areas))
    unmatched = [
        entry.id
        for entry in include
        if not any(matches(obj, [entry]) for obj in objects)
    ]
    if unmatched:
        raise ValueError(
            f"Template '{conversion_template.name}': the include entries "
            f"{unmatched} match no {conversion_template.for_each} of the study"
        )

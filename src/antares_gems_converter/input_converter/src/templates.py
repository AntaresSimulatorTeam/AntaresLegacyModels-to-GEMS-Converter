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
import fnmatch
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence, Union

import pandas as pd
from antares.craft.model.area import Area
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.config import (
    MATRIX_TYPES_TO_GET_METHOD,
    MODEL_NAME_TO_FILE_NAME,
    TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD,
    TIMESERIES_NAME_TO_METHOD,
    is_area_datum,
)
from antares_gems_converter.input_converter.src.parsing import (
    CLUSTER_KINDS,
    ConversionTemplate,
    ObjectKind,
    ObjectProperties,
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
    # The antares-craft Area, Link or cluster, which include and exclude
    # filters read
    source: Any = field(default=None, compare=False)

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


def expand_models(patterns: Sequence[str], names: Sequence[str]) -> list[str]:
    """The `names` matching one of the fnmatch `patterns` (e.g. misc_gen_*), in
    the order of `names`. Raise a ValueError for a pattern matching none."""
    if unmatched := [p for p in patterns if not fnmatch.filter(names, p)]:
        raise ValueError(
            f"Unknown models {unmatched} to convert, expected template names "
            f"or patterns among {list(names)}"
        )
    return [n for n in names if any(fnmatch.fnmatchcase(n, p) for p in patterns)]


def _read(source: Any, entry: ObjectProperties, key: str) -> Any:
    """The value of the `filter` key of `entry` on the antares-craft `source`:
    a property or a series of the object, or a datum of the area (the series
    of a matrix type for "value", a hydro property or series). A column absent
    from the matrix is an empty series."""
    if entry.type in MATRIX_TYPES_TO_GET_METHOD:
        series = getattr(source, MATRIX_TYPES_TO_GET_METHOD[entry.type])()
        if entry.column is None:
            return series
        if entry.column < series.shape[1]:
            return series.iloc[:, [entry.column]]
        return pd.DataFrame()
    if entry.type == "hydro":
        source = source.hydro
    if key in TIMESERIES_NAME_TO_METHOD:
        return getattr(source, TIMESERIES_NAME_TO_METHOD[key])()
    return getattr(source.properties, key)


def _equals(actual: Any, value: Union[bool, float, str, None]) -> bool:
    """Whether `actual` is `value`: a series is null if empty or all zeros, a
    property if unset; enums are compared by value, strings case-insensitively
    (as Antares does groups)."""
    if isinstance(actual, pd.DataFrame):
        return bool(actual.empty or (actual == 0).all().all())
    if isinstance(actual, Enum):
        actual = actual.value
    if isinstance(actual, str) and isinstance(value, str):
        actual, value = actual.casefold(), value.casefold()
    return bool(actual == value)


def _passes_filter(source: Any, entry: ObjectProperties) -> bool:
    """Whether `source` has each of the values of the `filter` of `entry`."""
    return all(
        _equals(_read(source, entry, key), value)
        for key, value in (entry.filter or {}).items()
    )


def matches(obj: StudyObject, entries: Sequence[ReferencedLegacyObjects]) -> bool:
    """Whether the study object `obj` matches one of `entries`, the entries
    of the `include` or `exclude` of a template: it has each of the ids and
    `filter` values an entry gives.

    An area entry also matches its clusters and the links it is an end of (its
    filter is checked at load to be only in area templates). An area datum
    entry (load, hydro...) filters the area on its data. In a cluster or area
    datum entry, ${area} stands for the area of the object.
    """
    for entry in entries:
        properties = entry.object_properties
        if is_area_datum(properties.type):
            # An area datum, read on the area its `area` names (${area}: the
            # area of the object), as in a parameter value; area set at load
            assert properties.area is not None
            ids_match = properties.area.replace("${area}", obj.area or "") == obj.area
        elif properties.type == ObjectKind.AREA:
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
        if ids_match and _passes_filter(obj.source, properties):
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
                source=link,
            )
        return
    for area in areas.values():
        if kind == ObjectKind.AREA:
            yield StudyObject(kind, area=area.id, source=area)
            continue
        clusters = getattr(area, TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD[kind])()
        for cluster_id, cluster in clusters.items():
            yield StudyObject(
                kind,
                area=area.id,
                cluster=cluster_id,
                enabled=cluster.properties.enabled,
                source=cluster,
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

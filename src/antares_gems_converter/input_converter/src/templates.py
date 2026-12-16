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
    TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD,
    TIMESERIES_NAME_TO_METHOD,
    is_area_datum,
)
from antares_gems_converter.input_converter.src.parsing import (
    CLUSTER_KINDS,
    ConversionTemplate,
    ObjectKind,
    ObjectSelector,
    SelectionEntry,
    parse_conversion_template,
)

MODEL_TEMPLATE_FOLDER = Path(__file__).parents[1] / "data" / "model_configuration"
# The direct equivalents of the Antares objects: converted by default
DEFAULT_TEMPLATE_FOLDER = MODEL_TEMPLATE_FOLDER / "antares_historic"
# Each replaces a set of Antares objects that imitates another one (e.g. a
# battery). Converted only if listed: the default templates convert them too
ARTEFACT_TEMPLATE_FOLDER = MODEL_TEMPLATE_FOLDER / "modelling_artefacts"
# Former model names (MODEL_NAME_TO_FILE_NAME keys), to help old configs
RENAMED_TEMPLATES = {"hydro": "lt_storage", "short-term-storage": "st_storage"}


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
            return {
                "${link}": self.link,
                "${link.area_from_id}": self.area_from,
                "${link.area_to_id}": self.area_to,
            }
        assert self.area
        substitutions = {"${area}": self.area}
        if self.kind in CLUSTER_KINDS:
            assert self.cluster
            # The cluster placeholder is named after the cluster type
            substitutions[f"${{{self.kind}}}"] = self.cluster
        return substitutions


def _read_template(path: Path) -> ConversionTemplate:
    try:
        with path.open(encoding="utf-8") as file:
            return parse_conversion_template(file)
    except Exception as e:
        raise ValueError(f"Invalid conversion template {path}: {e}") from e


def discover_templates(
    folder: Path, logger: logging.Logger
) -> dict[str, ConversionTemplate]:
    """The templates of the *.yml files of `folder` (not its subfolders), by
    template name. Raise a ValueError naming the file of an invalid template,
    or the files of two templates with the same name."""
    if yaml_files := sorted(path.name for path in folder.glob("*.yaml")):
        logger.warning(
            f"The files {yaml_files} of {folder} are not read: conversion "
            f"templates are *.yml files, rename them"
        )
    templates: dict[str, ConversionTemplate] = {}
    files: dict[str, Path] = {}
    for path in sorted(folder.glob("*.yml")):
        template = _read_template(path)
        if template.name in files:
            raise ValueError(
                f"The conversion templates {files[template.name]} and {path} "
                f"have the same name '{template.name}'"
            )
        templates[template.name] = template
        files[template.name] = path
    return templates


def available_templates(
    logger: logging.Logger, template_folder: Optional[Path] = None
) -> dict[str, ConversionTemplate]:
    """The built-in templates and those of `template_folder`, by template name.
    A user template cannot have the name of a built-in one."""
    templates = {
        **discover_templates(DEFAULT_TEMPLATE_FOLDER, logger),
        **discover_templates(ARTEFACT_TEMPLATE_FOLDER, logger),
    }
    if template_folder is not None:
        user_templates = discover_templates(template_folder, logger)
        if not user_templates:
            logger.warning(
                f"The template folder {template_folder} has no conversion template"
            )
        if clashes := sorted(templates.keys() & user_templates.keys()):
            raise ValueError(
                f"The conversion templates {clashes} of {template_folder} have the "
                f"name of a built-in template: rename them, e.g. "
                f"'my_{clashes[0]}'"
            )
        templates.update(user_templates)
    return templates


def select_templates(
    templates: Mapping[str, ConversionTemplate], models: Sequence[str]
) -> dict[str, ConversionTemplate]:
    """The `templates` that `models` lists, in its order, by name or fnmatch
    pattern (e.g. thermal*). Raise a ValueError for a model matching none."""
    selected: dict[str, ConversionTemplate] = {}
    for model in models:
        matching = {n: t for n, t in templates.items() if fnmatch.fnmatchcase(n, model)}
        if not matching:
            renamed = RENAMED_TEMPLATES.get(model)
            raise ValueError(
                f"Unknown model '{model}' to convert"
                + (f" (renamed '{renamed}')" if renamed else "")
                + f", expected template names or patterns among {list(templates)}"
            )
        selected.update(matching)
    return selected


def _read(source: Any, entry: ObjectSelector, key: str) -> Any:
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


def _passes_filter(source: Any, entry: ObjectSelector) -> bool:
    """Whether `source` has each of the values of the `filter` of `entry`."""
    return all(
        _equals(_read(source, entry, key), value)
        for key, value in (entry.filter or {}).items()
    )


def matches(obj: StudyObject, entries: Sequence[SelectionEntry]) -> bool:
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

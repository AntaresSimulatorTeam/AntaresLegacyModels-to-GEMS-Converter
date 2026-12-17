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
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence, Union

import pandas as pd
from antares.craft.model.area import Area
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.config import (
    AREA_DATA_TYPES,
    MATRIX_TYPES_TO_GET_METHOD,
    TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD,
    TIMESERIES_NAME_TO_METHOD,
)
from antares_gems_converter.input_converter.src.parsing import (
    CLUSTER_KINDS,
    ConversionTemplate,
    ObjectKind,
    ObjectSelector,
    SelectionEntry,
    TemplateParameter,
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
    """A link, area, cluster or binding constraint of the study that a template
    is instantiated for, or a term of a binding constraint."""

    kind: ObjectKind
    area: Optional[str] = None
    cluster: Optional[str] = None
    link: Optional[str] = None
    area_from: Optional[str] = None
    area_to: Optional[str] = None
    binding_constraint: Optional[str] = None
    # The terms of a binding constraint, one tuple per term parameter of the
    # template (see `_terms`)
    term_lists: tuple[tuple["StudyObject", ...], ...] = ()
    # Only a cluster or a binding constraint can be disabled
    enabled: bool = True
    # The antares-craft Area, Link or cluster, which include and exclude
    # filters read
    source: Any = field(default=None, compare=False)

    def substitutions(self) -> dict[str, str]:
        """{placeholder: value} to instantiate a template for this object."""
        if self.kind == ObjectKind.BINDING_CONSTRAINT:
            assert self.binding_constraint
            return {"${binding_constraint}": self.binding_constraint}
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

    def term_substitutions(self) -> list[list[dict[str, str]]]:
        """The substitutions of each term of each term parameter,
        for `ConversionTemplate.instantiate`."""
        return [[term.substitutions() for term in terms] for terms in self.term_lists]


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
        return series.iloc[:, entry.column : entry.column + 1]
    if entry.type == "hydro":
        source = source.hydro
    if key in TIMESERIES_NAME_TO_METHOD:
        return getattr(source, TIMESERIES_NAME_TO_METHOD[key])()
    return getattr(source.properties, key)


def _equals(actual: Any, value: Union[bool, float, str, None]) -> bool:
    """Whether `actual` is `value`: a series is null if empty or all zeros;
    enums are compared by value, strings case-insensitively (as Antares does
    groups)."""
    if isinstance(actual, pd.DataFrame):
        # Also true for an empty series
        return bool((actual == 0).all().all())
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
    entry (load, hydro...) filters the areas on their data. In a cluster
    entry, ${area} stands for the area of the cluster.
    """
    for entry in entries:
        properties = entry.object_properties
        if properties.type in (ObjectKind.AREA, *AREA_DATA_TYPES):
            ids_match = properties.area is None or properties.area in (
                obj.area,
                obj.area_from,
                obj.area_to,
            )
        elif properties.type == ObjectKind.LINK:
            ids_match = properties.link in (None, obj.link)
        elif properties.type == ObjectKind.BINDING_CONSTRAINT:
            ids_match = properties.binding_constraint_id in (
                None,
                obj.binding_constraint,
            )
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
    """Yield, in study order, every link, area, cluster or binding constraint
    of `kind` of the study, disabled ones included. Binding constraints come
    without their terms (see `_terms`)."""
    if kind == ObjectKind.BINDING_CONSTRAINT:
        for constraint in study.get_binding_constraints().values():
            yield StudyObject(
                kind,
                binding_constraint=constraint.id,
                enabled=constraint.properties.enabled,
                source=constraint,
            )
        return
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
    """Yield, in study order, the links, areas, clusters or binding constraints
    that `conversion_template` is instantiated for (see `_select`). A binding
    constraint comes with its terms (see `_terms`)."""
    objects = _all_study_objects(conversion_template.for_each, study, areas)
    selected = _select(conversion_template.parameter, objects, logger)
    if not conversion_template.term_parameters:
        yield from selected
        return
    constraints = [(obj, _term_ids(obj)) for obj in selected]
    all_term_ids = set[str]().union(*(ids for _, ids in constraints))
    # Each term parameter selects once, among the terms of every constraint
    term_objects = [
        _terms(parameter, all_term_ids, study, areas, logger)
        for parameter in conversion_template.term_parameters
    ]
    for constraint, term_ids in constraints:
        term_lists = tuple(
            tuple(o for o in terms if _term_id(o) in term_ids) for terms in term_objects
        )
        yield replace(constraint, term_lists=term_lists)


def _select(
    parameter: TemplateParameter,
    objects: Iterable[StudyObject],
    logger: logging.Logger,
) -> Iterator[StudyObject]:
    """Yield the `objects` matching the `include` of `parameter`, if given,
    except those matching its `exclude` and the disabled ones."""
    include = parameter.include
    exclude = parameter.exclude or []
    for obj in objects:
        if include is not None and not matches(obj, include):
            continue
        if matches(obj, exclude):
            continue
        # A disabled object contributes nothing in Antares: no component, and
        # in hybrid mode it is not deleted, so it stays, disabled, in the study
        if not obj.enabled:
            where = (
                f"binding constraint '{obj.binding_constraint}'"
                if obj.kind == ObjectKind.BINDING_CONSTRAINT
                else f"{obj.kind} cluster '{obj.cluster}' in area '{obj.area}'"
            )
            logger.warning(f"{where} is disabled; skipping conversion.")
            continue
        yield obj


def _term_ids(constraint: StudyObject) -> frozenset[str]:
    """The ids of the terms of non-zero weight of the binding constraint
    `constraint`. The other terms are not converted; weights and offsets are
    not checked (the template reads them, if needed, as parameters)."""
    return frozenset(
        term_id
        for term_id, term in constraint.source.get_terms().items()
        if term.weight != 0
    )


def _terms(
    parameter: TemplateParameter,
    term_ids: set[str],
    study: Study,
    areas: Mapping[str, Area],
    logger: logging.Logger,
) -> list[StudyObject]:
    """The objects the term parameter `parameter` lists (see `_select`) among
    those whose term id is in `term_ids`, in study order."""
    objects = _all_study_objects(parameter.kind, study, areas)
    return list(
        _select(parameter, (o for o in objects if _term_id(o) in term_ids), logger)
    )


def _term_id(obj: StudyObject) -> str:
    """The id antares-craft gives a term on the cluster or link `obj`."""
    if obj.kind == ObjectKind.LINK:
        assert obj.area_from and obj.area_to
        return "%".join(sorted((obj.area_from.lower(), obj.area_to.lower())))
    assert obj.area and obj.cluster
    return f"{obj.area}.{obj.cluster}".lower()


def check_include_matches_study(
    conversion_template: ConversionTemplate, study: Study, areas: Mapping[str, Area]
) -> None:
    """Raise a ValueError if an entry of the `include` of a parameter of
    `conversion_template` (the template parameter or a term parameter)
    matches none of the study's objects of its kind, ignoring `exclude` and
    whether clusters are enabled: a misspelt id, or an area with no cluster of
    the parameter's type. An entry setting only a filter, with no id to
    misspell, may match nothing: e.g. no weekly binding constraint."""
    for parameter in [
        conversion_template.parameter,
        *conversion_template.term_parameters,
    ]:
        if parameter.include is None:
            continue
        objects = list(_all_study_objects(parameter.kind, study, areas))
        unmatched = [
            entry.id
            for entry in parameter.include
            if entry.object_properties.ids
            and not any(matches(obj, [entry]) for obj in objects)
        ]
        if unmatched:
            raise ValueError(
                f"Template '{conversion_template.name}': the include entries "
                f"{unmatched} match no {parameter.kind} of the study"
            )

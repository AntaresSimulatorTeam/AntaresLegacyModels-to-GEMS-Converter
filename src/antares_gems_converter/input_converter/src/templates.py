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
    ObjectSelector,
    SelectionEntry,
    TemplateParameter,
    parse_conversion_template,
)

MODEL_TEMPLATE_FOLDER = Path(__file__).parents[1] / "data" / "model_configuration"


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
    # The group of a binding constraint, whose legacy scenario builder entries
    # it shares
    group: Optional[str] = None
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

    def term_substitutions(self) -> list[list[dict[str, str]]]:
        """The substitutions of each term of each term parameter,
        for `ConversionTemplate.instantiate`."""
        return [[term.substitutions() for term in terms] for terms in self.term_lists]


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
                group=constraint.properties.group,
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

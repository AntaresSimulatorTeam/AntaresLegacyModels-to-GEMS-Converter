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
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence, Union

import pandas as pd
from antares.craft.model.area import Area
from antares.craft.model.binding_constraint import ConstraintTerm, LinkData
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.config import (
    AREA_DATA_TYPES,
    MATRIX_TYPES_TO_GET_METHOD,
    STUDY_SETTING_KEYS,
    TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD,
    TIMESERIES_NAME_TO_METHOD,
    equals_value,
)
from antares_gems_converter.input_converter.src.parsing import (
    ConversionTemplate,
    ObjectKind,
    ObjectSelector,
    TemplateParameter,
    parse_conversion_template,
)

MODEL_TEMPLATE_FOLDER = Path(__file__).parents[1] / "data" / "model_configuration"
# The direct equivalents of the Antares objects: converted by default
DEFAULT_TEMPLATE_FOLDER = MODEL_TEMPLATE_FOLDER / "antares_historic"
# The models of libs/reference_models: alternatives to the default templates
# (e.g. st_storage_mccormick), additions (generation constraints, curtailment)
# or replacements of a set of Antares objects that imitates another one (a
# battery). Converted only if listed
REFERENCE_TEMPLATE_FOLDER = MODEL_TEMPLATE_FOLDER / "reference_models"
# Former template names (and MODEL_NAME_TO_FILE_NAME keys), to help old configs
RENAMED_TEMPLATES: dict[str, tuple[str, ...]] = {
    "hydro": ("lt_storage",),
    "short-term-storage": ("st_storage",),
    # One per unit-commitment mode: the study settings keep one
    "thermal": ("thermal_accurate", "thermal_milp", "thermal_fast"),
}


@dataclass(frozen=True)
class StudyObject:
    """A link, area, cluster, binding constraint or occurrence of a storage
    constraint of the study that a template is instantiated for, or a term of a
    binding constraint."""

    kind: ObjectKind
    area: Optional[str] = None
    cluster: Optional[str] = None
    link: Optional[str] = None
    area_from_id: Optional[str] = None
    area_to_id: Optional[str] = None
    binding_constraint: Optional[str] = None
    # One occurrence of an additional constraint of a short-term storage:
    # <constraint id>_<index from 0, as in the solver>, and the constraint id
    storage_constraint: Optional[str] = None
    storage_constraint_id: Optional[str] = None
    # The terms of a binding constraint, one tuple per term parameter of the
    # template (see `study_objects`)
    term_lists: tuple[tuple["StudyObject", ...], ...] = ()
    # Only a cluster, a binding or a storage constraint can be disabled
    enabled: bool = True
    # The antares-craft Area, Link, cluster, BindingConstraint or
    # STStorageAdditionalConstraint, which include and exclude filters read
    source: Any = field(default=None, compare=False)

    def substitutions(self, parameter: TemplateParameter) -> dict[str, str]:
        """{placeholder: value} for this object, with the placeholders that
        `parameter` declares."""
        return {
            placeholder: getattr(self, attribute)
            for placeholder, attribute in parameter.placeholder_attributes().items()
        }

    def term_substitutions(
        self, term_parameters: Sequence[TemplateParameter]
    ) -> list[list[dict[str, str]]]:
        """The substitutions of each term of each of `term_parameters`, for
        `ConversionTemplate.instantiate`."""
        return [
            [term.substitutions(parameter) for term in terms]
            for parameter, terms in zip(term_parameters, self.term_lists)
        ]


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
        **discover_templates(REFERENCE_TEMPLATE_FOLDER, logger),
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
            renamed = RENAMED_TEMPLATES.get(model, ())
            hint = " or ".join(f"'{name}'" for name in renamed)
            if len(renamed) > 1:
                hint += ": list them all, the study settings keep one"
            raise ValueError(
                f"Unknown model '{model}' to convert"
                + (f" (renamed {hint})" if renamed else "")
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
    # A storage constraint holds its properties itself
    return getattr(getattr(source, "properties", source), key)


def _equals(actual: Any, value: Union[bool, float, str, None]) -> bool:
    """Whether `actual` is `value`: a series is null if empty or all zeros;
    enums are compared by value, strings case-insensitively (as Antares does
    groups)."""
    if isinstance(actual, pd.DataFrame):
        # Also true for an empty series
        return bool((actual == 0).all().all())
    return equals_value(actual, value)


def _passes_filter(source: Any, entry: ObjectSelector) -> bool:
    """Whether `source` has each of the values of the `filter` of `entry`."""
    return all(
        _equals(_read(source, entry, key), value)
        for key, value in (entry.filter or {}).items()
    )


def _id_matches(
    id_: Optional[str], pattern: Optional[str], substitutions: Mapping[str, str]
) -> bool:
    """Whether `id_` matches the fnmatch `pattern` of an entry, if given, its
    placeholders replaced."""
    if pattern is None:
        return True
    for placeholder, value in substitutions.items():
        pattern = pattern.replace(placeholder, value)
    return id_ is not None and fnmatch.fnmatchcase(id_, pattern)


def matches(
    obj: StudyObject, entries: Sequence[ObjectSelector], parameter: TemplateParameter
) -> bool:
    """Whether the study object `obj` matches one of `entries`, the entries
    of the `include` or `exclude` of `parameter`: it has each of the ids and
    `filter` values an entry gives.

    An area entry also matches its clusters and the links it is an end of (its
    filter is checked at load to be only in area templates). An area datum
    entry (load, hydro...) filters the areas on their data. The placeholders
    of `parameter` in the ids of an entry stand for `obj`.
    """
    substitutions = obj.substitutions(parameter)
    for entry in entries:
        if entry.type in (ObjectKind.AREA, *AREA_DATA_TYPES):
            ids_match = any(
                _id_matches(area, entry.area, substitutions)
                for area in (obj.area, obj.area_from_id, obj.area_to_id)
            )
        else:
            # Checked at load: the entry is of the type of `obj`
            ids_match = (
                _id_matches(obj.link, entry.link, substitutions)
                and _id_matches(obj.area, entry.area, substitutions)
                and _id_matches(obj.cluster, entry.cluster, substitutions)
                and _id_matches(
                    obj.binding_constraint, entry.binding_constraint_id, substitutions
                )
                and _id_matches(
                    obj.storage_constraint_id, entry.storage_constraint, substitutions
                )
            )
        if ids_match and _passes_filter(obj.source, entry):
            return True
    return False


def excluding_study_entry(
    parameter: TemplateParameter, study: Study
) -> Optional[ObjectSelector]:
    """The first `{type: study}` entry of the `exclude` of `parameter` whose
    filter the study settings match, or None if the template applies to the
    study."""
    entries = parameter.study_exclusions
    if not entries:
        return None
    settings = study.get_settings()
    for entry in entries:
        if all(
            _equals(getattr(getattr(settings, STUDY_SETTING_KEYS[key]), key), value)
            for key, value in (entry.filter or {}).items()
        ):
            return entry
    return None


def _all_study_objects(
    kind: ObjectKind,
    study: Study,
    areas: Mapping[str, Area],
) -> Iterator[StudyObject]:
    """Yield, in study order, every link, area, cluster, binding constraint or
    occurrence of a storage constraint of `kind` of the study, disabled ones
    included. Binding constraints come
    without their terms (see `study_objects`)."""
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
                area_from_id=link.area_from_id,
                area_to_id=link.area_to_id,
                source=link,
            )
        return
    for area in areas.values():
        if kind == ObjectKind.AREA:
            yield StudyObject(kind, area=area.id, source=area)
            continue
        if kind == ObjectKind.ST_STORAGE_CONSTRAINT:
            for storage in area.get_st_storages().values():
                for additional in storage.get_constraints().values():
                    for index in range(len(additional.occurrences)):
                        yield StudyObject(
                            kind,
                            area=area.id,
                            cluster=storage.id,
                            storage_constraint=f"{additional.id}_{index}",
                            storage_constraint_id=additional.id,
                            enabled=storage.properties.enabled and additional.enabled,
                            source=additional,
                        )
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
    constraint comes with its terms, those of non-zero weight that each term
    parameter selects; one without active term (see `_active_terms`) is skipped,
    as Antares does. None if the study settings match a `{type: study}` entry
    of the exclude of the template."""
    if entry := excluding_study_entry(conversion_template.parameter, study):
        logger.info(
            f"Template '{conversion_template.name}' not applied: the study "
            f"settings match its exclude entry {entry.set_fields}"
        )
        return
    objects = _all_study_objects(conversion_template.for_each, study, areas)
    selected = _select(conversion_template.parameter, objects, logger)
    if conversion_template.for_each != ObjectKind.BINDING_CONSTRAINT:
        yield from selected
        return
    # Antares ignores the terms on disabled or must-run clusters
    active_clusters = {
        _term_id(cluster)
        for cluster in _all_study_objects(ObjectKind.THERMAL, study, areas)
        if cluster.enabled and not cluster.source.properties.must_run
    }
    candidates = [
        (
            parameter,
            {_term_id(o): o for o in _all_study_objects(parameter.type, study, areas)},
        )
        for parameter in conversion_template.term_parameters
    ]
    for constraint in selected:
        terms = _active_terms(constraint, active_clusters)
        if not terms:
            logger.warning(
                f"binding constraint '{constraint.binding_constraint}' has no "
                f"active term, Antares ignores it; skipping conversion."
            )
            continue
        # Weights and offsets are not checked (the template reads them, if
        # needed, as parameters)
        term_ids = [id_ for id_, term in terms.items() if term.weight != 0]
        term_lists = tuple(
            tuple(
                _select(parameter, (by_id[i] for i in term_ids if i in by_id), logger)
            )
            for parameter, by_id in candidates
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
    # The study entries are checked once, in `study_objects`
    exclude = parameter.object_exclusions
    for obj in objects:
        if include is not None and not matches(obj, include, parameter):
            continue
        if matches(obj, exclude, parameter):
            continue
        # A disabled object contributes nothing in Antares: no component, and
        # in hybrid mode it is not deleted, so it stays, disabled, in the study
        if not obj.enabled:
            if obj.kind == ObjectKind.ST_STORAGE_CONSTRAINT:
                # One warning per constraint, at its first occurrence
                if obj.storage_constraint == f"{obj.storage_constraint_id}_0":
                    _warn_disabled_storage_constraint(obj, logger)
                continue
            where = f"{obj.kind} cluster '{obj.cluster}' in area '{obj.area}'"
            if obj.kind == ObjectKind.BINDING_CONSTRAINT:
                where = f"binding constraint '{obj.binding_constraint}'"
            logger.warning(f"{where} is disabled; skipping conversion.")
            continue
        yield obj


def _warn_disabled_storage_constraint(obj: StudyObject, logger: logging.Logger) -> None:
    """Log that the constraint `obj` is skipped, as it or its storage is
    disabled."""
    where = (
        f"constraint '{obj.storage_constraint_id}' of st_storage '{obj.cluster}' "
        f"in area '{obj.area}'"
    )
    if obj.source.enabled:
        logger.warning(f"{where}: the storage is disabled; skipping conversion.")
    else:
        logger.warning(f"{where} is disabled; skipping conversion.")


def _active_terms(
    constraint: StudyObject, active_clusters: set[str]
) -> dict[str, ConstraintTerm]:
    """The terms of the binding constraint `constraint` that Antares reads, by
    term id: those on links and on `active_clusters` (term ids)."""
    return {
        term_id: term
        for term_id, term in constraint.source.get_terms().items()
        if isinstance(term.data, LinkData) or term_id in active_clusters
    }


def _term_id(obj: StudyObject) -> str:
    """The id antares-craft gives a term on the cluster or link `obj`."""
    if obj.kind == ObjectKind.LINK:
        assert obj.area_from_id and obj.area_to_id
        return "%".join(sorted((obj.area_from_id.lower(), obj.area_to_id.lower())))
    assert obj.area and obj.cluster
    return f"{obj.area}.{obj.cluster}".lower()


def check_storage_constraints_converted(
    templates: Iterable[ConversionTemplate], study: Study, areas: Mapping[str, Area]
) -> None:
    """Raise a ValueError if a short-term storage that the `templates` convert
    has an enabled additional constraint they do not convert: it would be lost,
    and hybrid mode deletes it with the storage."""
    # The conversion logs the skipped objects: not logged twice
    silent = logging.Logger("silent")
    silent.disabled = True
    converted = {
        obj
        for template in templates
        for obj in study_objects(template, study, areas, silent)
    }
    storages = {
        (obj.area, obj.cluster)
        for obj in converted
        if obj.kind == ObjectKind.ST_STORAGE
    }
    lost = dict.fromkeys(
        f"{obj.area} / {obj.cluster} / {obj.storage_constraint_id}"
        for obj in _all_study_objects(ObjectKind.ST_STORAGE_CONSTRAINT, study, areas)
        if obj.enabled and (obj.area, obj.cluster) in storages and obj not in converted
    )
    if lost:
        raise ValueError(
            f"Short-term storages are converted without their additional "
            f"constraints (area / storage / constraint): {list(lost)}. Convert them "
            f"too (models st_storage_constraint_*), or disable them in the study"
        )


def check_include_matches_study(
    conversion_template: ConversionTemplate,
    study: Study,
    areas: Mapping[str, Area],
    logger: logging.Logger,
) -> None:
    """Raise a ValueError if an entry of the `include` of a parameter of
    `conversion_template` (the template parameter or a term parameter)
    matches none of the study's objects of its kind, ignoring `exclude` and
    whether clusters are enabled: a misspelt id, or an area with no cluster of
    the parameter's type. An entry setting only a filter, with no id to
    misspell, may match nothing (e.g. no weekly binding constraint): a warning.
    Not checked when the template does not apply to the study (a `{type:
    study}` entry of its exclude)."""
    if excluding_study_entry(conversion_template.parameter, study):
        return
    for parameter in conversion_template.all_parameters:
        if parameter.include is None:
            continue
        objects = list(_all_study_objects(parameter.type, study, areas))
        unmatched = [
            entry
            for entry in parameter.include
            if not any(matches(obj, [entry], parameter) for obj in objects)
        ]
        with_ids = [entry.set_fields for entry in unmatched if entry.ids]
        if with_ids:
            raise ValueError(
                f"Template '{conversion_template.name}': the include entries "
                f"{with_ids} match no {parameter.type} of the study"
            )
        if unmatched:
            logger.warning(
                f"Template '{conversion_template.name}': the include filters "
                f"{[entry.filter for entry in unmatched]} match no "
                f"{parameter.type} of the study"
            )

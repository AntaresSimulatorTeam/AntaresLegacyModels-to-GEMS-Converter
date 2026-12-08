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
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Optional, Sequence

from antares.craft.model.area import Area
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.config import (
    TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD,
)
from antares_gems_converter.input_converter.src.parsing import (
    CLUSTER_KINDS,
    ConversionTemplate,
    ObjectKind,
    ObjectProperties,
    parse_conversion_template,
)

MODEL_TEMPLATE_FOLDER = Path(__file__).parents[1] / "data" / "model_configuration"
# The built-in area template: full mode needs it, hybrid mode cannot use it
AREA_TEMPLATE = "area"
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


def _read_template(path: Path) -> ConversionTemplate:
    try:
        with path.open(encoding="utf-8") as file:
            return parse_conversion_template(file)
    except Exception as e:
        raise ValueError(f"Invalid conversion template {path}: {e}") from e


def discover_templates(
    folder: Path, logger: Optional[logging.Logger] = None
) -> dict[str, ConversionTemplate]:
    """The templates of the *.yml files of `folder` (not its subfolders), by
    template name. Raise a ValueError naming the file of an invalid template,
    or the files of two templates with the same name."""
    if yaml_files := sorted(path.name for path in folder.glob("*.yaml")):
        (logger or logging.getLogger(__name__)).warning(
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
    template_folder: Optional[Path] = None,
    logger: Optional[logging.Logger] = None,
) -> dict[str, ConversionTemplate]:
    """The built-in templates and those of `template_folder`, by template name.
    A user template cannot have the name of a built-in one."""
    templates = discover_templates(MODEL_TEMPLATE_FOLDER, logger)
    if template_folder is not None:
        user_templates = discover_templates(template_folder, logger)
        if not user_templates:
            (logger or logging.getLogger(__name__)).warning(
                f"The template folder {template_folder} has no conversion template"
            )
        if clashes := sorted(templates.keys() & user_templates.keys()):
            raise ValueError(
                f"The conversion templates {clashes} of {template_folder} have the "
                f"name of a built-in template: rename them, e.g. "
                f"'{clashes[0]}_custom'"
            )
        templates.update(user_templates)
    return templates


def select_templates(
    templates: Mapping[str, ConversionTemplate], models: Sequence[str]
) -> dict[str, ConversionTemplate]:
    """The templates of `models`, by name; an unknown name raises a ValueError."""
    if unknown := [model for model in models if model not in templates]:
        renamed = "".join(
            f"; '{model}' is now '{RENAMED_TEMPLATES[model]}'"
            for model in unknown
            if model in RENAMED_TEMPLATES
        )
        raise ValueError(
            f"Unknown models {unknown} to convert, expected template names among "
            f"{sorted(templates)}{renamed}"
        )
    return {model: templates[model] for model in models}


def is_area_template(
    template: ConversionTemplate, templates: Mapping[str, ConversionTemplate]
) -> bool:
    """Whether `template` converts areas: it has the model of the built-in
    `area` template."""
    return template.model == templates[AREA_TEMPLATE].model


def load_conversion_template(name: str) -> ConversionTemplate:
    """The built-in template named `name`."""
    return select_templates(available_templates(), [name])[name]


def is_excluded(obj: StudyObject, exclusions: Sequence[ObjectProperties]) -> bool:
    """Whether the study object `obj` matches one of `exclusions`.

    An excluded area also excludes its clusters and the links it is an end
    of. In a cluster exclusion, ${area} stands for the area of the cluster.
    """
    for excluded in exclusions:
        if excluded.type == ObjectKind.AREA:
            matches = excluded.area in (obj.area, obj.area_from, obj.area_to)
        elif excluded.type == ObjectKind.LINK:
            matches = excluded.link == obj.link
        else:
            area = obj.area or ""
            matches = (
                excluded.type == obj.kind
                and (excluded.area or "").replace("${area}", area) == obj.area
                and (excluded.cluster or "").replace("${area}", area) == obj.cluster
            )
        if matches:
            return True
    return False


def study_objects(
    conversion_template: ConversionTemplate,
    study: Study,
    areas: Mapping[str, Area],
    logger: logging.Logger,
) -> Iterator[StudyObject]:
    """Yield, in study order, the links, areas or clusters that
    `conversion_template` is instantiated for, except those it excludes and the
    disabled clusters."""
    kind = conversion_template.for_each
    exclusions = conversion_template.excluded_objects
    if kind == ObjectKind.LINK:
        for link in study.get_links().values():
            link_object = StudyObject(
                kind,
                link=link.id,
                area_from=link.area_from_id,
                area_to=link.area_to_id,
            )
            if not is_excluded(link_object, exclusions):
                yield link_object
        return

    for area in areas.values():
        area_object = StudyObject(ObjectKind.AREA, area=area.id)
        # Its clusters are excluded too (see is_excluded): skip without listing them
        if is_excluded(area_object, exclusions):
            continue
        if kind == ObjectKind.AREA:
            yield area_object
            continue

        clusters = getattr(area, TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD[kind])()
        for cluster_id, cluster in clusters.items():
            cluster_object = StudyObject(kind, area=area.id, cluster=cluster_id)
            if is_excluded(cluster_object, exclusions):
                continue
            # A disabled cluster contributes nothing in Antares: no component, and
            # in hybrid mode it is not deleted, so it stays, disabled, in the study
            if not cluster.properties.enabled:
                logger.warning(
                    f"{kind} cluster '{cluster_id}' in area "
                    f"'{area.id}' is disabled; skipping conversion."
                )
                continue
            yield cluster_object

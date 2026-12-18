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
"""Read the legacy scenario builder (SB) entries of the legacy object a
component reads, clear the entries of deleted objects, and write
modeler-scenariobuilder.dat."""
import logging
from pathlib import Path
from typing import Optional

from antares.craft.exceptions.exceptions import InvalidRequestForScenarioBuilder
from antares.craft.model.scenario_builder import ScenarioBuilder
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.config import (
    LEGACY_SB_ATTRS,
    LEGACY_SB_FIELDS,
)
from antares_gems_converter.input_converter.src.parsing import (
    ComponentConversionConfig,
    ObjectProperties,
)

MODELER_SCENARIO_BUILDER_FILE = "modeler-scenariobuilder.dat"


def has_legacy_sb_entry(source: ObjectProperties) -> bool:
    """Whether the legacy object `source` reads has a legacy SB entry."""
    field = LEGACY_SB_FIELDS.get(source.type)
    return source.type in LEGACY_SB_ATTRS and (field is None or source.field == field)


def legacy_sb_sources(
    component: ComponentConversionConfig,
) -> dict[str, ObjectProperties]:
    """Return {parameter id: the legacy object it reads} for the
    scenario-dependent parameters of `component` that read an object with a
    legacy SB entry."""
    return {
        parameter.id: source
        for parameter in component.parameters
        if parameter.scenario_dependent
        and (source := parameter.value.object_properties) is not None
        and has_legacy_sb_entry(source)
    }


def legacy_sb_label(source: ObjectProperties) -> str:
    """The legacy object `source` reads, for messages."""
    if source.type == "link":
        return f"link {source.link}"
    if source.type == "binding_constraint":
        return f"binding_constraint {source.binding_constraint_id}"
    if source.type == "st_storage_constraint":
        return (
            f"st_storage_constraint {source.area} / {source.cluster} / "
            f"{source.storage_constraint}"
        )
    if source.cluster is not None:
        return f"{source.type} {source.area} / {source.cluster}"
    return f"{source.type} {source.area}"


def read_legacy_sb_entries(
    legacy_sb: ScenarioBuilder, source: ObjectProperties, study: Study
) -> Optional[list[int | None]]:
    """Return the legacy SB entries of the legacy object `source`, one per MC
    year: the index of its series, or None when Antares draws it at random.
    Return None when the study has no legacy SB for its type (short-term
    storage inflows and constraints before v9.3): it gives no entry. A binding
    constraint has the entries of its group, read in `study`.

    Raise a ValueError when the object is not in the study: only a
    misconfigured template can read it.
    """
    sb_matrices = getattr(legacy_sb, LEGACY_SB_ATTRS[source.type])
    # storage_inflows and storage_constraints only exist for v9.3+ studies
    if sb_matrices is None:
        return None
    try:
        if source.type == "link":
            # SB link ids are sorted alphabetically
            sb_matrix = sb_matrices.get_link(source.link)
        elif source.type == "binding_constraint":
            constraint = study.get_binding_constraints()[
                source.binding_constraint_id or ""
            ]
            sb_matrix = sb_matrices.get_group(constraint.properties.group)
        elif source.type == "st_storage":
            sb_matrix = sb_matrices.get_storage(source.area, source.cluster)
        elif source.type == "st_storage_constraint":
            sb_matrix = sb_matrices.get_constraint(
                source.area, source.cluster, source.storage_constraint
            )
        elif source.cluster is not None:
            sb_matrix = sb_matrices.get_cluster(source.area, source.cluster)
        else:
            sb_matrix = sb_matrices.get_area(source.area)
    except (InvalidRequestForScenarioBuilder, KeyError) as e:
        raise ValueError(
            f"The legacy scenario builder has no {legacy_sb_label(source)}: the "
            f"template reads a legacy object missing from the study ({e})"
        ) from e
    return sb_matrix.get_scenario()


def year_ts(entries: list[int | None], label: str) -> dict[int, int]:
    """Return {year_index: ts_index} from `entries`, the legacy SB entries of
    `label`, an object with several series. Raise a
    ValueError if some MC years have no entry: GemsPy cannot reproduce the
    random draw of Antares."""
    if all(ts is None for ts in entries):
        raise ValueError(
            f"Legacy scenario builder of {label} has no entry while it has "
            "several time series: Antares draws them at random, which "
            "GEMS cannot reproduce. Set all MC years."
        )
    if missing := [year for year, ts in enumerate(entries) if ts is None]:
        raise ValueError(
            f"Legacy scenario builder of {label} is partially filled: MC years "
            f"{missing} have no time series. Set all MC years."
        )
    return {year: ts for year, ts in enumerate(entries) if ts is not None}


def read_user_scenario_builder(
    sb_file: Optional[Path | str], logger: logging.Logger
) -> Optional[list[str]]:
    """Return the lines of `sb_file`, the user's modeler-scenariobuilder.dat,
    or None if it is not given, or cannot be read (with a warning)."""
    if sb_file is None:
        return None
    try:
        # utf-8-sig: a BOM would stick to the first group name
        return Path(sb_file).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        logger.warning(f"Could not read the scenario builder file {sb_file}: {e}")
        return None


def user_group_years(
    sb_lines: list[str], nb_years: int, sb_file: Path | str
) -> dict[str, dict[int, int]]:
    """Return {scenario group: {MC year: series}} for the lines of `sb_file`, a
    modeler-scenariobuilder.dat: `<group>, <MC year> = <series>` per line,
    blank lines and `#` comments aside. Raise a ValueError for a malformed
    line (the MC year and the series must be integers), a series below 1, an
    MC year out of the `nb_years` of the study, or an MC year a group already
    has."""
    group_years: dict[str, dict[int, int]] = {}
    first_line: dict[tuple[str, int], int] = {}
    for number, line in enumerate(sb_lines, start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        group, comma, entry = line.partition(",")
        group = group.strip()
        raw_year, equals, raw_ts = entry.partition("=")
        try:
            if not (group and comma and equals):
                raise ValueError
            year, ts = int(raw_year), int(raw_ts)
        except ValueError:
            raise ValueError(
                f"{sb_file}, line {number}: expected '<group>, <MC year> = "
                f"<series>' with integer MC year and series, got '{line}'"
            ) from None
        # GemsPy would read series 0 as the last column
        if ts < 1:
            raise ValueError(
                f"{sb_file}, line {number}: series {ts} of group '{group}', series "
                f"are numbered from 1"
            )
        if not 0 <= year < nb_years:
            raise ValueError(
                f"{sb_file}, line {number}: MC year {year} of group '{group}' is "
                f"not one of the {nb_years} MC years of the study (0 to "
                f"{nb_years - 1})"
            )
        if (previous := first_line.setdefault((group, year), number)) != number:
            raise ValueError(
                f"{sb_file}, line {number}: MC year {year} of group '{group}' is "
                f"already set on line {previous}"
            )
        group_years.setdefault(group, {})[year] = ts
    return group_years


def check_user_groups_cover(
    group_years: dict[str, dict[int, int]], nb_years: int, sb_file: Path | str
) -> None:
    """Raise a ValueError if a group of `sb_file`, the user's
    modeler-scenariobuilder.dat, misses some of the `nb_years` MC years:
    GemsPy rejects such a group."""
    missing = {
        group: sorted(set(range(nb_years)) - set(years))
        for group, years in sorted(group_years.items())
        if not set(range(nb_years)) <= set(years)
    }
    if missing:
        raise ValueError(
            f"{sb_file}: scenario groups without an entry for some of the "
            f"{nb_years} MC years (0 to {nb_years - 1}), {{group: missing MC "
            f"years}}: {missing}. Set all MC years."
        )


def clear_legacy_sb_entries(
    study: Study, sb_cleanups: list[tuple[str, str]], logger: logging.Logger
) -> None:
    """Clear the legacy SB entries of each (area, SB attribute) in `sb_cleanups`."""
    if not sb_cleanups:
        return
    try:
        legacy_sb = study.get_scenario_builder()
        for area, type_ in sb_cleanups:
            sb_area = getattr(legacy_sb, type_)
            sb_matrix = sb_area.get_area(area)
            sb_matrix.set_new_scenario([None] * len(sb_matrix.get_scenario()))
        study.set_scenario_builder(legacy_sb)
    except Exception as e:
        logger.warning(f"Failed to persist cleaned legacy scenario builder: {e}")


def write_scenario_builder_file(
    group_data: dict[str, dict[int, int]],
    series_folder: Path,
    logger: logging.Logger,
    user_lines: list[str],
) -> None:
    """Write modeler-scenariobuilder.dat: `user_lines`, the lines of the user's
    file, then one line per year of each group of `group_data`, {group: {year:
    ts index}}, sorted by group then year."""
    lines = list(user_lines)
    for group in sorted(group_data):
        for year, ts_index in sorted(group_data[group].items()):
            lines.append(f"{group}, {year} = {ts_index}")
    series_folder.mkdir(parents=True, exist_ok=True)
    dest_file = series_folder / MODELER_SCENARIO_BUILDER_FILE
    dest_file.write_text("\n".join(lines))
    logger.info(f"Generated scenario builder file at {dest_file}")

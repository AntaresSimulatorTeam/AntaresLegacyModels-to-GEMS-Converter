# Copyright (c) 2026, RTE (https://www.rte-france.com)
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
"""Scenario groups: the legacy SB entries a component reads, and the years
they give."""
from typing import Optional

import pytest
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.parsing import (
    ComponentConversionConfig,
    ObjectKind,
    ObjectProperties,
)
from antares_gems_converter.input_converter.src.scenario_builder import (
    legacy_sb_sources,
    read_legacy_sb_entries,
    year_ts,
)
from antares_gems_converter.input_converter.src.templates import (
    StudyObject,
    load_conversion_template,
)

FR = StudyObject(ObjectKind.AREA, area="fr")
FR_GAZ = StudyObject(ObjectKind.THERMAL, area="fr", cluster="gaz")
AT_FR = StudyObject(ObjectKind.LINK, link="at / fr", area_from="at", area_to="fr")


def test_read_legacy_sb_entries(fr_wind: Study):
    sb = fr_wind.get_scenario_builder()
    sb.wind.get_area("fr").set_new_scenario([2])
    sb.thermal.get_cluster("fr", "gaz").set_new_scenario([3])
    sb.renewable.get_cluster("fr", "generation").set_new_scenario([4])
    sb.link.get_link("at / fr").set_new_scenario([5])
    sb.storage_inflows.get_storage("fr", "storage_1").set_new_scenario([6])

    wind = ObjectProperties(type="wind", area="fr")
    assert read_legacy_sb_entries(sb, wind) == [2]
    gaz = ObjectProperties(type="thermal", area="fr", cluster="gaz")
    assert read_legacy_sb_entries(sb, gaz) == [3]
    generation = ObjectProperties(type="renewable", area="fr", cluster="generation")
    assert read_legacy_sb_entries(sb, generation) == [4]
    storage = ObjectProperties(
        type="st_storage", area="fr", cluster="storage_1", field="storage_inflows"
    )
    assert read_legacy_sb_entries(sb, storage) == [6]
    assert read_legacy_sb_entries(
        sb, ObjectProperties(type="link", link="at / fr")
    ) == [5]
    with pytest.raises(ValueError, match="no thermal fr / coal.*missing from"):
        read_legacy_sb_entries(
            sb, ObjectProperties(type="thermal", area="fr", cluster="coal")
        )
    # Before v9.3, no legacy SB for short-term storage inflows: no entry
    sb.storage_inflows = None
    assert read_legacy_sb_entries(sb, storage) is None


@pytest.mark.parametrize(
    "entries, message",
    [
        ([None, None], "no entry while it has 2 time series"),
        ([], "no entry while it has 2 time series"),
        ([1, None, 2, None], r"partially filled: MC years \[1, 3\]"),
    ],
)
def test_year_ts_raises_on_random_draws(entries: list, message: str):
    with pytest.raises(ValueError, match=message):
        year_ts(entries, "thermal fr / gaz", 2)


def test_year_ts():
    assert year_ts([2, 1], "thermal fr / gaz", 2) == {0: 2, 1: 1}


@pytest.mark.parametrize(
    "model, obj, source",
    [
        ("thermal", FR_GAZ, {"type": "thermal", "area": "fr", "cluster": "gaz"}),
        ("wind", FR, {"type": "wind", "area": "fr"}),
        # Several fields of the same object
        ("hydro", FR, {"type": "hydro", "area": "fr"}),
        ("link", AT_FR, {"type": "link", "link": "at / fr"}),
        (
            "short-term-storage",
            StudyObject(ObjectKind.ST_STORAGE, "fr", "s"),
            {"type": "st_storage", "area": "fr", "cluster": "s"},
        ),
        # No object with a legacy SB entry
        ("misc_gen", FR, None),
    ],
)
def test_legacy_sb_sources(model: str, obj: StudyObject, source: Optional[dict]):
    component = load_conversion_template(model).instantiate(obj.substitutions())
    found = legacy_sb_sources(component.components[0])
    expected = [] if source is None else [source]
    assert [
        f.model_dump(exclude={"field"}, exclude_none=True) for f in found
    ] == expected


def test_legacy_sb_sources_several_objects():
    value = {"object-properties": {"type": "thermal", "area": "fr", "cluster": "gaz"}}
    other = {"object-properties": {"type": "thermal", "area": "fr", "cluster": "coal"}}
    component = ComponentConversionConfig.model_validate(
        {
            "id": "c",
            "parameters": [
                {"id": "p", "scenario-dependent": True, "value": value},
                {"id": "q", "scenario-dependent": True, "value": other},
            ],
        }
    )
    assert legacy_sb_sources(component) == [
        ObjectProperties(**value["object-properties"]),
        ObjectProperties(**other["object-properties"]),
    ]
    # A parameter that is not scenario-dependent does not count
    component.parameters[1].scenario_dependent = False
    assert legacy_sb_sources(component) == [
        ObjectProperties(**value["object-properties"])
    ]

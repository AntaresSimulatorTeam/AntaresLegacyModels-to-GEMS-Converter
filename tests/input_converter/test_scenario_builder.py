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
from antares.craft.model.binding_constraint import BindingConstraintProperties
from antares.craft.model.st_storage import Occurrence, STStorageAdditionalConstraint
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
from antares_gems_converter.input_converter.src.templates import StudyObject
from tests.input_converter.conftest import load_conversion_template

FR = StudyObject(ObjectKind.AREA, area="fr")
FR_GAZ = StudyObject(ObjectKind.THERMAL, area="fr", cluster="gaz")
AT_FR = StudyObject(ObjectKind.LINK, link="at / fr", area_from_id="at", area_to_id="fr")


def test_read_legacy_sb_entries(fr_wind: Study):
    fr_wind.create_binding_constraint(
        name="bc", properties=BindingConstraintProperties(group="g")
    )
    fr_wind.get_areas()["fr"].get_st_storages()["storage_1"].create_constraints(
        [STStorageAdditionalConstraint(name="c", occurrences=[Occurrence([1])])]
    )
    sb = fr_wind.get_scenario_builder()
    sb.wind.get_area("fr").set_new_scenario([2])
    sb.thermal.get_cluster("fr", "gaz").set_new_scenario([3])
    sb.renewable.get_cluster("fr", "generation").set_new_scenario([4])
    sb.link.get_link("at / fr").set_new_scenario([5])
    sb.storage_inflows.get_storage("fr", "storage_1").set_new_scenario([6])
    sb.binding_constraint.get_group("g").set_new_scenario([7])
    sb.storage_constraints.get_constraint("fr", "storage_1", "c").set_new_scenario([8])

    wind = ObjectProperties(type="wind", area="fr")
    assert read_legacy_sb_entries(sb, wind, fr_wind) == [2]
    gaz = ObjectProperties(type="thermal", area="fr", cluster="gaz")
    assert read_legacy_sb_entries(sb, gaz, fr_wind) == [3]
    generation = ObjectProperties(type="renewable", area="fr", cluster="generation")
    assert read_legacy_sb_entries(sb, generation, fr_wind) == [4]
    storage = ObjectProperties(
        type="st_storage", area="fr", cluster="storage_1", field="storage_inflows"
    )
    assert read_legacy_sb_entries(sb, storage, fr_wind) == [6]
    constraint = ObjectProperties(
        type="st_storage_constraint",
        area="fr",
        cluster="storage_1",
        storage_constraint="c",
        field="hourly_bound",
    )
    assert read_legacy_sb_entries(sb, constraint, fr_wind) == [8]
    assert read_legacy_sb_entries(
        sb, ObjectProperties(type="link", link="at / fr"), fr_wind
    ) == [5]
    with pytest.raises(ValueError, match="no thermal fr / coal.*missing from"):
        read_legacy_sb_entries(
            sb, ObjectProperties(type="thermal", area="fr", cluster="coal"), fr_wind
        )
    # A binding constraint has the entries of its group
    bc = ObjectProperties(type="binding_constraint", binding_constraint_id="bc")
    assert read_legacy_sb_entries(sb, bc, fr_wind) == [7]
    with pytest.raises(ValueError, match="no binding_constraint cb.*missing from"):
        read_legacy_sb_entries(
            sb,
            ObjectProperties(type="binding_constraint", binding_constraint_id="cb"),
            fr_wind,
        )
    # Before v9.3, no legacy SB for short-term storage inflows: no entry
    sb.storage_inflows = None
    assert read_legacy_sb_entries(sb, storage, fr_wind) is None


@pytest.mark.parametrize(
    "entries, message",
    [
        ([None, None], "no entry while it has several time series"),
        ([1, None, 2, None], r"partially filled: MC years \[1, 3\]"),
    ],
)
def test_year_ts_raises_on_random_draws(entries: list, message: str):
    with pytest.raises(ValueError, match=message):
        year_ts(entries, "thermal fr / gaz")


def test_year_ts():
    assert year_ts([2, 1], "thermal fr / gaz") == {0: 2, 1: 1}


@pytest.mark.parametrize(
    "model, obj, source",
    [
        (
            "thermal_accurate",
            FR_GAZ,
            {"type": "thermal", "area": "fr", "cluster": "gaz"},
        ),
        ("wind", FR, {"type": "wind", "area": "fr"}),
        # Several fields of the same object
        ("lt_storage", FR, {"type": "hydro", "area": "fr"}),
        ("link", AT_FR, {"type": "link", "link": "at / fr"}),
        (
            "st_storage",
            StudyObject(ObjectKind.ST_STORAGE, "fr", "s"),
            {"type": "st_storage", "area": "fr", "cluster": "s"},
        ),
        (
            "st_storage_constraint_less",
            StudyObject(
                ObjectKind.ST_STORAGE_CONSTRAINT,
                "fr",
                "s",
                storage_constraint="c_0",
                storage_constraint_id="c",
            ),
            {
                "type": "st_storage_constraint",
                "area": "fr",
                "cluster": "s",
                "storage_constraint": "c",
            },
        ),
        # No object with a legacy SB entry
        ("misc_gen_biomass", FR, None),
    ],
)
def test_legacy_sb_sources(model: str, obj: StudyObject, source: Optional[dict]):
    template = load_conversion_template(model)
    component = template.instantiate(obj.substitutions(template.parameter))
    found = legacy_sb_sources(component.components[0]).values()
    assert bool(found) == (source is not None)
    assert all(
        f.model_dump(exclude={"field"}, exclude_none=True) == source for f in found
    )


def test_legacy_sb_sources_several_objects():
    series = {"type": "thermal", "area": "fr", "field": "thermal_series"}
    value = {"object-properties": {**series, "cluster": "gaz"}}
    other = {"object-properties": {**series, "cluster": "coal"}}
    dependent = {"time-dependent": True, "scenario-dependent": True}
    component = ComponentConversionConfig.model_validate(
        {
            "id": "c",
            "parameters": [
                {"id": "p", **dependent, "value": value},
                {"id": "q", **dependent, "value": other},
            ],
        }
    )
    assert legacy_sb_sources(component) == {
        "p": ObjectProperties(**value["object-properties"]),
        "q": ObjectProperties(**other["object-properties"]),
    }
    # A parameter that is not scenario-dependent does not count
    component.parameters[1].scenario_dependent = False
    assert list(legacy_sb_sources(component)) == ["p"]

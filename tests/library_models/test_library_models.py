# Copyright (c) 2025, RTE (https://www.rte-france.com)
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
"""E2E tests of library models on their own, without conversion template
(thermal_fast of antares_legacy_models.yml, models of andromede_v1_models.yml):
small studies, with the area and load of antares_legacy_models.yml, solved with
antares-modeler."""
from pathlib import Path

import numpy as np

from tests.library_models.gems_study import (
    GemsResult,
    GemsStudy,
    Value,
    component,
    connection,
)

LIBS_DIR = Path("src/antares_gems_converter/libs")
LEGACY_LIBRARY = LIBS_DIR / "antares_historic" / "antares_legacy_models.yml"
ANDROMEDE_LIBRARY = LIBS_DIR / "reference_models" / "andromede_v1_models.yml"
LEGACY = "antares_legacy_models"
ANDROMEDE = "andromede-v1-models"

REL_TOL = 1e-6
NUM_TIME_STEPS = 168
HOURS = np.arange(NUM_TIME_STEPS)
DAILY_SHAPE = np.sin(2 * np.pi * (HOURS - 6) / 24)
SOLAR = 1100 * np.maximum(0, DAILY_SHAPE)
LOAD = 900 + 400 * DAILY_SHAPE + 100 * np.sin(2 * np.pi * HOURS / NUM_TIME_STEPS)
# Parameters of thermal_fast that these tests do not use
UNUSED_THERMAL_FAST_PARAMETERS: dict[str, Value] = dict(
    startup_cost=0,
    fixed_cost=0,
    min_up_duration=1,
    min_down_duration=1,
    **{
        f"{pollutant}_emissions_rate": 0
        for pollutant in (
            "co2",
            "nh3",
            "so2",
            "nox",
            "pm2_5",
            "pm5",
            "pm10",
            "nmvoc",
            "op1",
            "op2",
            "op3",
            "op4",
            "op5",
        )
    },
)
# Models with a category of antares_legacy_taxonomy, whose components set the
# properties carrier, technology and name
TAXONOMY_MODELS = {"thermal_fast", "short_term_storage_mccormick"}


def study(load: np.ndarray = LOAD, spillage_cost: float = 100) -> GemsStudy:
    """A study with one area and its load."""
    result = GemsStudy(
        libraries=[LEGACY_LIBRARY, ANDROMEDE_LIBRARY],
        components=[
            component(
                "area",
                f"{LEGACY}.area",
                spillage_cost=spillage_cost,
                unsupplied_energy_cost=3000,
            ),
            component("load", f"{LEGACY}.load", load="load"),
        ],
        data_series={"load": load},
    )
    result.connections.append(
        connection("area", "balance_port", "load", "balance_port")
    )
    return result


def library_component(
    component_id: str, library: str, model: str, **parameters: Value
) -> dict:
    result = component(component_id, f"{library}.{model}", **parameters)
    if model in TAXONOMY_MODELS:
        result["properties"] = [
            {"id": "carrier", "value": "electricity"},
            {"id": "technology", "value": model},
            {"id": "name", "value": component_id},
        ]
    return result


def connect_to_area(gems_study: GemsStudy, comp: dict) -> None:
    gems_study.components.append(comp)
    gems_study.connections.append(
        connection("area", "balance_port", comp["id"], "balance_port")
    )


def solve(
    gems_study: GemsStudy, tmp_path: Path, name: str, exec_folder: Path
) -> GemsResult:
    return gems_study.solve(tmp_path.absolute() / name, exec_folder)


def thermal_fast(component_id: str, capacity: float, cost: float) -> dict:
    return library_component(
        component_id,
        LEGACY,
        "thermal_fast",
        cluster_min_gen_modulation=0,
        cluster_max_generation=capacity,
        min_power_per_unit=0,
        max_power_per_unit=100,
        generation_cost=cost,
        market_bid_cost=cost,
        num_units=capacity / 100,
        spinning=0,
        **UNUSED_THERMAL_FAST_PARAMETERS,
    )


# ---------------------------------------------------------------- storage


def storage_study(withdrawal_at_max_injection: float) -> GemsStudy:
    result = study(load=400 + 100 * DAILY_SHAPE - SOLAR, spillage_cost=50)
    connect_to_area(result, thermal_fast("gas", capacity=1000, cost=80))
    result.data_series["injection_modulation"] = np.where(HOURS % 24 < 18, 1.0, 0.8)
    connect_to_area(
        result,
        library_component(
            "storage",
            ANDROMEDE,
            "short_term_storage_mccormick",
            reservoir_capacity=1000,
            nominal_injection_capacity=300,
            nominal_withdrawal_capacity=300,
            injection_efficiency=0.8,
            withdrawal_efficiency=1,
            lower_rule_curve=0.1,
            upper_rule_curve=0.9,
            max_injection_modulation="injection_modulation",
            max_withdrawal_modulation=1,
            inflows=0,
            initial_level=0.5,
            injection_cost=0,
            withdrawal_cost=0,
            level_cost=0.01,
            is_overflow_allowed=0,
            is_injection_variation_penalized=0,
            is_withdrawal_variation_penalized=0,
            injection_variation_penalty=0,
            withdrawal_variation_penalty=0,
            overflow_cost=0,
            is_initial_level_optimized=0,
            hurdle_cost=0.5,
            is_mccormick_cut=1,
            withdrawal_at_max_injection=withdrawal_at_max_injection,
        ),
    )
    return result


def test_grand_maison_mccormick_is_looser(
    tmp_path: Path, antares_exec_folder: Path
) -> None:
    usual = solve(storage_study(0), tmp_path, "usual", antares_exec_folder)
    grand_maison = solve(
        storage_study(100), tmp_path, "grand_maison", antares_exec_folder
    )
    assert grand_maison.objective < usual.objective * (1 - 100 * REL_TOL)


# ---------------------------------------------------------------- generation constraints

# Component -> (cost, capacity) of the clusters under the constraint
CONSTRAINED_CLUSTERS = {
    "cp0": (10, 500),
    "epr": (12, 400),
    "n4": (14, 300),
    "p4": (16, 200),
}
AVAILABILITY_COEFFICIENT = 0.2
# With the availability of the clusters (1400 MW), a bound of 600 + 80 * day
DAILY_RIGHT_HAND_SIDE = 320 + 80 * (HOURS // 24)


def generation_constraint_study(model: str) -> GemsStudy:
    """The clusters under the generation constraint model, with a right hand side
    that changes from day to day."""
    result = study(spillage_cost=10)
    for component_id, (cost, capacity) in CONSTRAINED_CLUSTERS.items():
        connect_to_area(result, thermal_fast(component_id, capacity, cost))
    connect_to_area(result, thermal_fast("gas", capacity=2000, cost=70))
    result.data_series["right_hand_side"] = DAILY_RIGHT_HAND_SIDE
    result.components.append(
        library_component(
            "constraint",
            ANDROMEDE,
            model,
            right_hand_side="right_hand_side",
            availability_coefficient=AVAILABILITY_COEFFICIENT,
        )
    )
    for component_id in CONSTRAINED_CLUSTERS:
        result.connections.append(
            connection(
                component_id,
                "generation_constraint_port",
                "constraint",
                "generation_constraint_port",
            )
        )
    return result


def test_daily_generation_constraint_is_tighter_than_weekly(
    tmp_path: Path, antares_exec_folder: Path
) -> None:
    """The daily constraint is not the weekly one: the days are constrained one by one."""
    daily = solve(
        generation_constraint_study("generation_constraint_daily_less"),
        tmp_path,
        "daily",
        antares_exec_folder,
    )
    weekly = solve(
        generation_constraint_study("generation_constraint_weekly_less"),
        tmp_path,
        "weekly",
        antares_exec_folder,
    )
    assert weekly.objective < daily.objective * (1 - 100 * REL_TOL)

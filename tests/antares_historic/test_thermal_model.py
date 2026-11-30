import os
from dataclasses import replace
from pathlib import Path
from time import time
from types import NoneType
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from antares.craft import ThermalClusterGroup, ThermalClusterProperties
from antares.craft.model.study import read_study_local
from yaml import safe_load

from antares_gems_converter.input_converter.src.logger import Logger
from antares_gems_converter.input_converter.src.parsing import ConversionTemplate
from antares_gems_converter.input_converter.src.templates import (
    load_conversion_template,
)
from tests.antares_historic.utils import (
    convert_study,
    createThermalTestAntaresStudy,
    first_optim_relgap,
    random_availability_ratio,
)

## TESTING PROCEDURE FOR GEMS MODEL REPRENSENTING ANTARES v9.3 "THERMAL CLUSTER"  : CONSTANT DATA  ##
LOAD_FILES_DIR = Path("tests/antares_historic/data")
THERMAL_TEST_REL_ACCURACY = 5 * 1e-5
THERMAL_TEST_SOLVER = "highs"
MODIFICATION_RATIO = 1.2
LOAD_TIME_SERIE_FILES = [
    "load_matrix_1.txt",
    # "load_matrix_2.txt", #uncomment to test with different load profile
    # "load_matrix_original.txt",
]

## TESTING PROCEDURE FOR GEMS MODEL REPRENSENTING ANTARES v9.3 "THERMAL CLUSTERS"  : TESTS  ##

# General tests [OK:test_general_thermal]

# Testing Boolean/discrete parameters
## enabled: [OK : test_disabled_cluster]
## group: [TODO]
## gen_ts: [TODO]
## must_run: [TODO]
## law_forced: [TODO]
## law_planned: [TODO]
## cost_generation: [TODO]


# Testing Float parameters
## nominal_capacity [OK : test_nominal_capacity]
## min_stable_power: [OK : test_min_stable_power]
## min_up_time: [OK : test_min_up_time]
## min_down_time: [OK : test_min_down_time]
## marginal_cost: [OK : test_marginal_cost_marketbid_equals]
## spread_cost: [TODO]
## fixed_cost: [OK : test_fixed_cost]
## startup_cost: [OK : test_startup_cost]
## market_bid_cost: [OK : test_marginal_cost_marketbid_equals]
## spinning: [OK : test_spinning]
## volatility_forced: [TODO]
## volatility_planned: [TODO]
## efficiency:  [TODO]
## variable_o_m_cost: [TODO]
## co2, nh3, so2:, nox, pm2_5, pm5, pm10, nmvoc, op1, op2, op3, op4, op5 [TODO]


# Testing Timeseries parameters
## series (availability) : [OK : test_availability_series]
## modulations : [TODO]
## min_gen_modulation : [OK : test_min_gen_modulation]
## co2_cost_matrix : [TODO]
## fuel_cost_matrix : [TODO]


def thermal_test_procedure(
    study_name: str,
    study_path: Path,
    marg_cluster_properties: ThermalClusterProperties,
    load_time_serie_file: Path,
    exec_folder: Path,
    cluster_data_frame: Optional[pd.DataFrame] = None,
    modulation_data_frame: Optional[pd.DataFrame] = None,
) -> None:
    if type(cluster_data_frame) == NoneType:
        cluster_data_frame = pd.DataFrame(
            data=marg_cluster_properties.unit_count
            * marg_cluster_properties.nominal_capacity
            * np.ones((8760, 1))
        )

    createThermalTestAntaresStudy(
        study_name,
        study_path,
        load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame,
        modulation_data_frame=modulation_data_frame,
    )
    original_study_path, converted_study_path = convert_study(
        study_path, study_name, ["thermal"]
    )
    rel_gap = first_optim_relgap(
        exec_folder, original_study_path, converted_study_path, THERMAL_TEST_SOLVER
    )
    assert rel_gap < THERMAL_TEST_REL_ACCURACY

    cluster_data_frame_perturbated = cluster_data_frame * 0.9
    study_name_perturbated = study_name + "_perturbated"

    createThermalTestAntaresStudy(
        study_name_perturbated,
        study_path,
        load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame_perturbated,
    )
    orig_path_perturbated = study_path / study_name_perturbated
    rel_gap_perturbated = first_optim_relgap(
        exec_folder,
        orig_path_perturbated,
        converted_study_path,
        THERMAL_TEST_SOLVER,
    )
    assert rel_gap_perturbated > 10 * THERMAL_TEST_REL_ACCURACY


@pytest.fixture(scope="session")
def cluster_list_general_test() -> list[ThermalClusterProperties]:
    return [
        ThermalClusterProperties(
            nominal_capacity=40,
            unit_count=3,
            marginal_cost=5,
            market_bid_cost=5,
            # startup_cost=1000,
            # fixed_cost=1000,
            # min_down_time=3,
            # min_up_time=3,
            group=ThermalClusterGroup.GAS,
        ),
        ThermalClusterProperties(
            nominal_capacity=40,
            unit_count=3,
            marginal_cost=5,
            market_bid_cost=5,
            startup_cost=1000,
            fixed_cost=1000,
            # min_down_time=3,
            # min_up_time=3,
            group=ThermalClusterGroup.GAS,
        ),
        ThermalClusterProperties(
            nominal_capacity=40,
            unit_count=3,
            marginal_cost=5,
            market_bid_cost=5,
            startup_cost=1000,
            fixed_cost=1000,
            min_down_time=3,
            min_up_time=3,
            group=ThermalClusterGroup.GAS,
        ),
        ThermalClusterProperties(
            nominal_capacity=100,
            marginal_cost=10,
            market_bid_cost=10,
            fixed_cost=1000,
            group=ThermalClusterGroup.NUCLEAR,
        ),
        ThermalClusterProperties(
            nominal_capacity=100,
            marginal_cost=10,
            market_bid_cost=10,
            startup_cost=1000,
            fixed_cost=1000,
            min_down_time=2,
            min_up_time=2,
            group=ThermalClusterGroup.NUCLEAR,
        ),
        ThermalClusterProperties(
            nominal_capacity=100,
            marginal_cost=27.7,
            market_bid_cost=27.7,
            startup_cost=10000,
            fixed_cost=100,
            min_down_time=2,
            min_up_time=2,
            group=ThermalClusterGroup.NUCLEAR,
        ),
        ThermalClusterProperties(
            nominal_capacity=100,
            marginal_cost=200,
            market_bid_cost=200,
            startup_cost=10000,
            fixed_cost=100,
            min_down_time=2,
            min_up_time=5,
            group=ThermalClusterGroup.NUCLEAR,
        ),
    ]  # ,


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_general_thermal(
    cluster_list_general_test: list[ThermalClusterProperties],
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    for marg_cluster_properties in cluster_list_general_test:
        study_name = f"e2e_general_test_{str(int(100*time()))}"
        thermal_test_procedure(
            study_name,
            auto_generated_studies_path,
            marg_cluster_properties,
            LOAD_FILES_DIR / load_time_serie_file,
            antares_exec_folder,
        )


@pytest.mark.parametrize("base_capacity", [50, 100, 200])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_nominal_capacity(
    base_capacity: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # Setup thermal cluster properties
    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=base_capacity,
        marginal_cost=20,
        market_bid_cost=20,
        fixed_cost=500,
        group=ThermalClusterGroup.NUCLEAR,
    )

    # Run base test
    study_name_base = f"e2e_capacity_base_{str(int(100*time()))}"
    cluster_data_frame_base = pd.DataFrame(
        data=marg_cluster_properties.unit_count
        * marg_cluster_properties.nominal_capacity
        * np.ones((8760, 1))
    )
    createThermalTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame_base,
    )
    orig_path_base, conv_path_base = convert_study(
        auto_generated_studies_path, study_name_base, ["thermal"]
    )
    rel_gap_base = first_optim_relgap(
        antares_exec_folder, orig_path_base, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_base < THERMAL_TEST_REL_ACCURACY

    # Test +20% capacity
    marg_cluster_plus = ThermalClusterProperties(
        nominal_capacity=base_capacity * MODIFICATION_RATIO,
        marginal_cost=10,
        market_bid_cost=10,
        fixed_cost=500,
        group=ThermalClusterGroup.NUCLEAR,
    )
    study_name_plus = f"e2e_capacity_plus_{str(int(100*time()))}"
    cluster_data_frame_plus = pd.DataFrame(
        data=marg_cluster_plus.unit_count
        * marg_cluster_plus.nominal_capacity
        * np.ones((8760, 1))
    )
    createThermalTestAntaresStudy(
        study_name_plus,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_plus,
        cluster_data_frame_plus,
    )
    orig_path_plus = auto_generated_studies_path / study_name_plus
    rel_gap_plus = first_optim_relgap(
        antares_exec_folder, orig_path_plus, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_plus > THERMAL_TEST_REL_ACCURACY

    # Test -20% capacity
    marg_cluster_minus = ThermalClusterProperties(
        nominal_capacity=base_capacity / MODIFICATION_RATIO,
        marginal_cost=20,
        market_bid_cost=20,
        fixed_cost=500,
        group=ThermalClusterGroup.NUCLEAR,
    )
    study_name_minus = f"e2e_capacity_minus_{str(int(100*time()))}"
    cluster_data_frame_minus = pd.DataFrame(
        data=marg_cluster_minus.unit_count
        * marg_cluster_minus.nominal_capacity
        * np.ones((8760, 1))
    )
    createThermalTestAntaresStudy(
        study_name_minus,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_minus,
        cluster_data_frame_minus,
    )
    orig_path_minus = auto_generated_studies_path / study_name_minus
    rel_gap_minus = first_optim_relgap(
        antares_exec_folder, orig_path_minus, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_minus > THERMAL_TEST_REL_ACCURACY


@pytest.mark.parametrize("base_startup_cost", [50, 1000, 5000])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_startup_cost(
    base_startup_cost: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # Setup thermal cluster properties with base startup cost
    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=100,
        marginal_cost=20,
        market_bid_cost=20,
        startup_cost=base_startup_cost,
        fixed_cost=500,
        group=ThermalClusterGroup.NUCLEAR,
    )

    # Run base test
    study_name_base = f"e2e_startup_base_{str(int(100*time()))}"
    cluster_data_frame_base = pd.DataFrame(
        data=marg_cluster_properties.unit_count
        * marg_cluster_properties.nominal_capacity
        * np.ones((8760, 1))
    )
    createThermalTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame_base,
    )
    orig_path_base, conv_path_base = convert_study(
        auto_generated_studies_path, study_name_base, ["thermal"]
    )
    rel_gap_base = first_optim_relgap(
        antares_exec_folder, orig_path_base, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_base < THERMAL_TEST_REL_ACCURACY

    for perturbation in [MODIFICATION_RATIO, 1 / MODIFICATION_RATIO]:
        # Test +/-20% startup cost
        marg_cluster = ThermalClusterProperties(
            nominal_capacity=marg_cluster_properties.nominal_capacity,
            marginal_cost=marg_cluster_properties.marginal_cost,
            market_bid_cost=marg_cluster_properties.market_bid_cost,
            startup_cost=base_startup_cost * perturbation,
            group=ThermalClusterGroup.NUCLEAR,
        )
        study_name = f"e2e_startup_{str(int(100*time()))}"
        cluster_data_frame = pd.DataFrame(
            data=marg_cluster.unit_count
            * marg_cluster.nominal_capacity
            * np.ones((8760, 1))
        )
        createThermalTestAntaresStudy(
            study_name,
            auto_generated_studies_path,
            LOAD_FILES_DIR / load_time_serie_file,
            marg_cluster,
            cluster_data_frame,
        )
        orig_path_perturbated = auto_generated_studies_path / study_name
        rel_gap = first_optim_relgap(
            antares_exec_folder,
            orig_path_perturbated,
            conv_path_base,
            THERMAL_TEST_SOLVER,
        )
        assert rel_gap > THERMAL_TEST_REL_ACCURACY


@pytest.mark.parametrize("base_fixed_cost", [250, 500, 1000])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_fixed_cost(
    base_fixed_cost: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # Setup thermal cluster properties with base fixed cost
    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=100,
        marginal_cost=20,
        market_bid_cost=20,
        fixed_cost=base_fixed_cost,
        group=ThermalClusterGroup.NUCLEAR,
    )

    # Run base test
    study_name_base = f"e2e_fixedcost_base_{str(int(100*time()))}"
    cluster_data_frame_base = pd.DataFrame(
        data=marg_cluster_properties.unit_count
        * marg_cluster_properties.nominal_capacity
        * np.ones((8760, 1))
    )
    createThermalTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame_base,
    )
    orig_path_base, conv_path_base = convert_study(
        auto_generated_studies_path, study_name_base, ["thermal"]
    )
    rel_gap_base = first_optim_relgap(
        antares_exec_folder, orig_path_base, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_base < THERMAL_TEST_REL_ACCURACY
    for perturbation in [MODIFICATION_RATIO, 1 / MODIFICATION_RATIO]:
        # Test +/-20% fixed cost
        marg_cluster = ThermalClusterProperties(
            nominal_capacity=marg_cluster_properties.nominal_capacity,
            marginal_cost=marg_cluster_properties.marginal_cost,
            market_bid_cost=marg_cluster_properties.market_bid_cost,
            fixed_cost=base_fixed_cost * perturbation,
            group=ThermalClusterGroup.NUCLEAR,
        )
        study_name = f"e2e_fixedcost_{str(int(100*time()))}"
        cluster_data_frame = pd.DataFrame(
            data=marg_cluster.unit_count
            * marg_cluster.nominal_capacity
            * np.ones((8760, 1))
        )
        createThermalTestAntaresStudy(
            study_name,
            auto_generated_studies_path,
            LOAD_FILES_DIR / load_time_serie_file,
            marg_cluster,
            cluster_data_frame,
        )
        orig_path_perturbated = auto_generated_studies_path / study_name
        rel_gap = first_optim_relgap(
            antares_exec_folder,
            orig_path_perturbated,
            conv_path_base,
            THERMAL_TEST_SOLVER,
        )
        assert rel_gap > THERMAL_TEST_REL_ACCURACY


@pytest.mark.parametrize("base_marginal_cost", [1, 10, 100])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_marginal_cost_marketbid_equals(
    base_marginal_cost: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # Setup thermal cluster properties
    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=50,
        marginal_cost=base_marginal_cost,
        market_bid_cost=base_marginal_cost,
        group=ThermalClusterGroup.NUCLEAR,
    )

    # Run base test
    study_name_base = f"e2e_marginal_base_{str(int(100*time()))}"
    cluster_data_frame_base = pd.DataFrame(
        data=marg_cluster_properties.unit_count
        * marg_cluster_properties.nominal_capacity
        * np.ones((8760, 1))
    )
    createThermalTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame_base,
    )
    orig_path_base, conv_path_base = convert_study(
        auto_generated_studies_path, study_name_base, ["thermal"]
    )
    rel_gap_base = first_optim_relgap(
        antares_exec_folder, orig_path_base, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_base < THERMAL_TEST_REL_ACCURACY
    for perturbation in [MODIFICATION_RATIO, 1 / MODIFICATION_RATIO]:
        # Test +/-20% marginal cost
        marg_cluster = ThermalClusterProperties(
            nominal_capacity=marg_cluster_properties.nominal_capacity,
            marginal_cost=base_marginal_cost * perturbation,
            market_bid_cost=base_marginal_cost * perturbation,
            group=ThermalClusterGroup.NUCLEAR,
        )
        study_name = f"e2e_marginal_{str(int(100*time()))}"
        cluster_data_frame = pd.DataFrame(
            data=marg_cluster.unit_count
            * marg_cluster.nominal_capacity
            * np.ones((8760, 1))
        )
        createThermalTestAntaresStudy(
            study_name,
            auto_generated_studies_path,
            LOAD_FILES_DIR / load_time_serie_file,
            marg_cluster,
            cluster_data_frame,
        )
        orig_path_perturbated = auto_generated_studies_path / study_name
        rel_gap = first_optim_relgap(
            antares_exec_folder,
            orig_path_perturbated,
            conv_path_base,
            THERMAL_TEST_SOLVER,
        )
        assert rel_gap > THERMAL_TEST_REL_ACCURACY


@pytest.mark.parametrize("base_min_down_time", [2, 4, 6])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_min_down_time(
    base_min_down_time: int,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # Ensure min_down_time is < min_up_time for all tests
    base_min_up_time = base_min_down_time + 2

    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=100,
        marginal_cost=20,
        market_bid_cost=20,
        fixed_cost=500,
        min_down_time=base_min_down_time,
        min_up_time=base_min_up_time,
        group=ThermalClusterGroup.NUCLEAR,
    )

    study_name_base = f"e2e_mindown_base_{str(int(100*time()))}"
    cluster_data_frame_base = pd.DataFrame(
        data=marg_cluster_properties.unit_count
        * marg_cluster_properties.nominal_capacity
        * np.ones((8760, 1))
    )
    createThermalTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame_base,
    )
    orig_path_base, conv_path_base = convert_study(
        auto_generated_studies_path, study_name_base, ["thermal"]
    )
    rel_gap_base = first_optim_relgap(
        antares_exec_folder, orig_path_base, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_base < THERMAL_TEST_REL_ACCURACY

    for perturbation in [1, -1]:
        perturbed_min_down_time = base_min_down_time + perturbation
        # Always keep min_up_time > min_down_time
        marg_cluster = ThermalClusterProperties(
            nominal_capacity=marg_cluster_properties.nominal_capacity,
            marginal_cost=marg_cluster_properties.marginal_cost,
            market_bid_cost=marg_cluster_properties.market_bid_cost,
            fixed_cost=marg_cluster_properties.fixed_cost,
            min_down_time=perturbed_min_down_time,
            min_up_time=marg_cluster_properties.min_up_time,
            group=ThermalClusterGroup.NUCLEAR,
        )
        study_name = f"e2e_mindown_{str(int(100*time()))}"
        cluster_data_frame = pd.DataFrame(
            data=marg_cluster.unit_count
            * marg_cluster.nominal_capacity
            * np.ones((8760, 1))
        )
        createThermalTestAntaresStudy(
            study_name,
            auto_generated_studies_path,
            LOAD_FILES_DIR / load_time_serie_file,
            marg_cluster,
            cluster_data_frame,
        )
        orig_path_perturbated = auto_generated_studies_path / study_name
        rel_gap = first_optim_relgap(
            antares_exec_folder,
            orig_path_perturbated,
            conv_path_base,
            THERMAL_TEST_SOLVER,
        )
        assert rel_gap > rel_gap_base


@pytest.mark.parametrize("base_min_up_time", [3, 4, 6])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_min_up_time(
    base_min_up_time: int,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # Ensure min_down_time < min_up_time for all tests
    base_min_down_time = max(1, base_min_up_time - 1)

    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=100,
        marginal_cost=20,
        market_bid_cost=20,
        fixed_cost=500,
        min_down_time=base_min_down_time,
        min_up_time=base_min_up_time,
        group=ThermalClusterGroup.NUCLEAR,
    )

    study_name_base = f"e2e_minup_base_{str(int(100*time()))}"
    cluster_data_frame_base = pd.DataFrame(
        data=marg_cluster_properties.unit_count
        * marg_cluster_properties.nominal_capacity
        * np.ones((8760, 1))
    )
    createThermalTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame_base,
    )
    orig_path_base, conv_path_base = convert_study(
        auto_generated_studies_path, study_name_base, ["thermal"]
    )
    rel_gap_base = first_optim_relgap(
        antares_exec_folder, orig_path_base, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_base < THERMAL_TEST_REL_ACCURACY

    for perturbation in [1, -1]:
        perturbed_min_up_time = base_min_up_time + perturbation
        marg_cluster = ThermalClusterProperties(
            nominal_capacity=marg_cluster_properties.nominal_capacity,
            marginal_cost=marg_cluster_properties.marginal_cost,
            market_bid_cost=marg_cluster_properties.market_bid_cost,
            fixed_cost=marg_cluster_properties.fixed_cost,
            min_down_time=marg_cluster_properties.min_down_time,
            min_up_time=perturbed_min_up_time,
            group=ThermalClusterGroup.NUCLEAR,
        )
        study_name = f"e2e_minup_{str(int(100*time()))}"
        cluster_data_frame = pd.DataFrame(
            data=marg_cluster.unit_count
            * marg_cluster.nominal_capacity
            * np.ones((8760, 1))
        )
        createThermalTestAntaresStudy(
            study_name,
            auto_generated_studies_path,
            LOAD_FILES_DIR / load_time_serie_file,
            marg_cluster,
            cluster_data_frame,
        )
        orig_path_perturbated = auto_generated_studies_path / study_name
        rel_gap = first_optim_relgap(
            antares_exec_folder,
            orig_path_perturbated,
            conv_path_base,
            THERMAL_TEST_SOLVER,
        )
        assert rel_gap > rel_gap_base


@pytest.mark.parametrize("base_min_stable_power", [20, 40, 60])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_min_stable_power(
    base_min_stable_power: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # Setup thermal cluster properties with base min_stable_power
    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=100,
        marginal_cost=20,
        market_bid_cost=20,
        fixed_cost=500,
        startup_cost=1000,
        min_stable_power=base_min_stable_power,
        group=ThermalClusterGroup.NUCLEAR,
    )

    # Run base test
    study_name_base = f"e2e_minstable_base_{str(int(100*time()))}"
    cluster_data_frame_base = pd.DataFrame(
        data=marg_cluster_properties.unit_count
        * marg_cluster_properties.nominal_capacity
        * np.ones((8760, 1))
    )
    createThermalTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame_base,
    )
    orig_path_base, conv_path_base = convert_study(
        auto_generated_studies_path, study_name_base, ["thermal"]
    )
    rel_gap_base = first_optim_relgap(
        antares_exec_folder, orig_path_base, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_base < THERMAL_TEST_REL_ACCURACY

    for perturbation in [MODIFICATION_RATIO, 1 / MODIFICATION_RATIO]:
        # Test +/-20% min_stable_power
        marg_cluster = ThermalClusterProperties(
            nominal_capacity=marg_cluster_properties.nominal_capacity,
            marginal_cost=marg_cluster_properties.marginal_cost,
            market_bid_cost=marg_cluster_properties.market_bid_cost,
            fixed_cost=marg_cluster_properties.fixed_cost,
            min_stable_power=base_min_stable_power * perturbation,
            group=ThermalClusterGroup.NUCLEAR,
        )
        study_name = f"e2e_minstable_{str(int(100*time()))}"
        cluster_data_frame = pd.DataFrame(
            data=marg_cluster.unit_count
            * marg_cluster.nominal_capacity
            * np.ones((8760, 1))
        )
        createThermalTestAntaresStudy(
            study_name,
            auto_generated_studies_path,
            LOAD_FILES_DIR / load_time_serie_file,
            marg_cluster,
            cluster_data_frame,
        )
        orig_path_perturbated = auto_generated_studies_path / study_name
        rel_gap = first_optim_relgap(
            antares_exec_folder,
            orig_path_perturbated,
            conv_path_base,
            THERMAL_TEST_SOLVER,
        )
        assert rel_gap > THERMAL_TEST_REL_ACCURACY


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_availability_series(
    cluster_list_general_test: list[ThermalClusterProperties],
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    for marg_cluster_properties in cluster_list_general_test:
        availability_ratio = random_availability_ratio()
        df = pd.DataFrame(
            data=marg_cluster_properties.unit_count
            * marg_cluster_properties.nominal_capacity
            * availability_ratio
        )
        study_name = f"e2e_general_test_{str(int(100*time()))}"
        thermal_test_procedure(
            study_name,
            auto_generated_studies_path,
            marg_cluster_properties,
            LOAD_FILES_DIR / load_time_serie_file,
            antares_exec_folder,
            cluster_data_frame=df,
        )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_availability_with_min_stable_power(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # Setup thermal cluster properties with base min_stable_power
    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=100,
        marginal_cost=20,
        market_bid_cost=20,
        fixed_cost=500,
        startup_cost=1000,
        min_stable_power=50,
        group=ThermalClusterGroup.NUCLEAR,
        unit_count=3,
    )

    # Run base test
    study_name_base = f"e2e_minstable_base_{str(int(100*time()))}"
    cluster_data_frame_base = pd.DataFrame(
        data=marg_cluster_properties.unit_count
        * marg_cluster_properties.nominal_capacity
        * random_availability_ratio(seed=1000)
    )
    modulation = np.ones((8760, 4), dtype=np.float64)
    modulation[:, 3] = random_availability_ratio(seed=2000)[:, 0]
    createThermalTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame_base,
        modulation_data_frame=pd.DataFrame(modulation),
    )
    orig_path_base, conv_path_base = convert_study(
        auto_generated_studies_path, study_name_base, ["thermal"]
    )
    rel_gap_base = first_optim_relgap(
        antares_exec_folder, orig_path_base, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_base < THERMAL_TEST_REL_ACCURACY

    for perturbation in [MODIFICATION_RATIO, 1 / MODIFICATION_RATIO]:
        # Test +/-20% min_stable_power
        marg_cluster = ThermalClusterProperties(
            nominal_capacity=marg_cluster_properties.nominal_capacity,
            marginal_cost=marg_cluster_properties.marginal_cost,
            market_bid_cost=marg_cluster_properties.market_bid_cost,
            fixed_cost=marg_cluster_properties.fixed_cost,
            min_stable_power=marg_cluster_properties.min_stable_power * perturbation,
            group=ThermalClusterGroup.NUCLEAR,
            unit_count=marg_cluster_properties.unit_count,
        )
        study_name = f"e2e_minstable_{str(int(100*time()))}"
        createThermalTestAntaresStudy(
            study_name,
            auto_generated_studies_path,
            LOAD_FILES_DIR / load_time_serie_file,
            marg_cluster,
            cluster_data_frame_base,
            modulation_data_frame=pd.DataFrame(modulation),
        )
        orig_path_perturbated = auto_generated_studies_path / study_name
        rel_gap = first_optim_relgap(
            antares_exec_folder,
            orig_path_perturbated,
            conv_path_base,
            THERMAL_TEST_SOLVER,
        )
        assert rel_gap > THERMAL_TEST_REL_ACCURACY


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_min_gen_modulation(
    cluster_list_general_test: list[ThermalClusterProperties],
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    for marg_cluster_properties in cluster_list_general_test:
        availability = np.concatenate(
            [
                random_availability_ratio(seed=1000),
                random_availability_ratio(seed=2000),
            ],
            axis=1,
        )
        df = pd.DataFrame(
            data=marg_cluster_properties.unit_count
            * marg_cluster_properties.nominal_capacity
            * availability
        )
        study_name = f"e2e_general_test_{str(int(100*time()))}"
        modulation = np.ones((8760, 4), dtype=np.float64)
        modulation[:, 3] = random_availability_ratio(seed=3000)[:, 0]
        thermal_test_procedure(
            study_name,
            auto_generated_studies_path,
            marg_cluster_properties,
            LOAD_FILES_DIR / load_time_serie_file,
            antares_exec_folder,
            cluster_data_frame=df,
            modulation_data_frame=pd.DataFrame(modulation),
        )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_spinning(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # Setup thermal cluster properties
    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=50,
        marginal_cost=15,
        market_bid_cost=15,
        spinning=5,
        group=ThermalClusterGroup.NUCLEAR,
    )

    # Run base test
    study_name_base = f"e2e_spinning_base_{str(int(100*time()))}"
    cluster_data_frame_base = pd.DataFrame(
        data=marg_cluster_properties.unit_count
        * marg_cluster_properties.nominal_capacity
        * random_availability_ratio(seed=1000)
    )
    modulation = np.ones((8760, 4), dtype=np.float64)
    modulation[:, 3] = random_availability_ratio(seed=2000)[:, 0]
    createThermalTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame_base,
        modulation_data_frame=pd.DataFrame(modulation),
    )
    orig_path_base, conv_path_base = convert_study(
        auto_generated_studies_path, study_name_base, ["thermal"]
    )
    rel_gap_base = first_optim_relgap(
        antares_exec_folder, orig_path_base, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_base < THERMAL_TEST_REL_ACCURACY
    for perturbation in [MODIFICATION_RATIO, 1 / MODIFICATION_RATIO]:
        # Test +/-20% marginal cost
        marg_cluster = ThermalClusterProperties(
            nominal_capacity=marg_cluster_properties.nominal_capacity,
            marginal_cost=marg_cluster_properties.marginal_cost,
            market_bid_cost=marg_cluster_properties.market_bid_cost,
            spinning=marg_cluster_properties.spinning * perturbation,
            group=marg_cluster_properties.group,
        )
        study_name = f"e2e_spinning_{str(int(100*time()))}"

        createThermalTestAntaresStudy(
            study_name,
            auto_generated_studies_path,
            LOAD_FILES_DIR / load_time_serie_file,
            marg_cluster,
            cluster_data_frame_base,
            modulation_data_frame=pd.DataFrame(modulation),
        )
        orig_path_perturbated = auto_generated_studies_path / study_name
        rel_gap = first_optim_relgap(
            antares_exec_folder,
            orig_path_perturbated,
            conv_path_base,
            THERMAL_TEST_SOLVER,
        )
        assert rel_gap > THERMAL_TEST_REL_ACCURACY


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_disabled_cluster(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # The two base clusters stay enabled; a cheap marginal cluster is disabled
    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=100,
        unit_count=2,
        marginal_cost=1,
        market_bid_cost=1,
        group=ThermalClusterGroup.GAS,
        enabled=False,
    )
    cluster_data_frame = pd.DataFrame(
        data=marg_cluster_properties.unit_count
        * marg_cluster_properties.nominal_capacity
        * np.ones((8760, 1))
    )

    # Run base test: the disabled cluster must not be converted
    study_name_base = f"e2e_disabled_base_{str(int(100*time()))}"
    createThermalTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        cluster_data_frame,
    )
    orig_path_base, conv_path_base = convert_study(
        auto_generated_studies_path, study_name_base, ["thermal"]
    )
    rel_gap_base = first_optim_relgap(
        antares_exec_folder, orig_path_base, conv_path_base, THERMAL_TEST_SOLVER
    )
    assert rel_gap_base < THERMAL_TEST_REL_ACCURACY

    # Same study with the cluster enabled: it must change the optimum
    study_name_enabled = f"e2e_disabled_enabled_{str(int(100*time()))}"
    createThermalTestAntaresStudy(
        study_name_enabled,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        replace(marg_cluster_properties, enabled=True),
        cluster_data_frame,
    )
    rel_gap_enabled = first_optim_relgap(
        antares_exec_folder,
        auto_generated_studies_path / study_name_enabled,
        conv_path_base,
        THERMAL_TEST_SOLVER,
    )
    assert rel_gap_enabled > 10 * THERMAL_TEST_REL_ACCURACY


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES)
def test_restricted_thermal_clusters(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    """A thermal template restricted to some clusters (values): the clusters
    not listed stay legacy, so the objective is unchanged."""
    study_name = f"e2e_restricted_clusters_{str(int(100*time()))}"
    marg_cluster_properties = ThermalClusterProperties(
        nominal_capacity=100,
        marginal_cost=27.7,
        market_bid_cost=27.7,
        startup_cost=10000,
        fixed_cost=100,
        min_down_time=2,
        min_up_time=2,
        group=ThermalClusterGroup.NUCLEAR,
    )
    createThermalTestAntaresStudy(
        study_name,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        marg_cluster_properties,
        pd.DataFrame(data=100 * np.ones((8760, 1))),
    )
    data = load_conversion_template("thermal").model_dump()
    data["template_parameters"][0]["values"] = [
        {
            "id": cluster,
            "object-properties": {
                "type": "thermal",
                "area": "unique",
                "cluster": cluster,
            },
        }
        for cluster in ("prod2", "prod3")
    ]
    thermal = ConversionTemplate.model_validate(data)
    original_study_path, converted_study_path = convert_study(
        auto_generated_studies_path, study_name, ["thermal"], {"thermal": thermal}
    )

    system = safe_load((converted_study_path / "input" / "system.yml").read_text())
    component_ids = [component["id"] for component in system["system"]["components"]]
    assert component_ids == ["unique_thermal_prod2", "unique_thermal_prod3"]
    converted_study = read_study_local(converted_study_path)
    assert set(converted_study.get_areas()["unique"].get_thermals()) == {"prod"}

    rel_gap = first_optim_relgap(
        antares_exec_folder,
        original_study_path,
        converted_study_path,
        THERMAL_TEST_SOLVER,
    )
    assert rel_gap < THERMAL_TEST_REL_ACCURACY

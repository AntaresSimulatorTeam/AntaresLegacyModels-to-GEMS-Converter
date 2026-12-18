from dataclasses import replace
from pathlib import Path
from time import time
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from antares.craft import STStorageProperties
from antares.craft.model.st_storage import (
    AdditionalConstraintOperator,
    AdditionalConstraintVariable,
    Occurrence,
    STStorageAdditionalConstraint,
)

from tests.antares_historic.utils import (
    convert_study,
    createSTSTestAntaresStudy,
    first_optim_relgap,
)

## TESTING PROCEDURE FOR GEMS MODEL REPRENSENTING ANTARES v9.3 "SHORT TERM STORAGE"  ##

LOAD_FILES_DIR = Path("tests/antares_historic/data")
STS_TEST_REL_ACCURACY = 1e-6
STS_TEST_SOLVER = "highs"
MODIFICATION_RATIO = 1.2
LOAD_TIME_SERIE_FILES_STS = [
    "load_matrix_1.txt",
    # "load_matrix_2.txt", #uncomment to test with different load profile
    # "load_matrix_original.txt",
]
BASE_STS_PROPERTIES = STStorageProperties(
    group="battery",
    injection_nominal_capacity=100,
    withdrawal_nominal_capacity=100,
    reservoir_capacity=300,
    efficiency=1,
    initial_level=0.5,
    allow_overflow=False,
)

## TESTING PROCEDURE FOR GEMS MODEL REPRENSENTING ANTARES v9.3 "SHORT TERM STORAGE"  : TESTS  ##

# General tests [OK:sts_list_general_test]

# Testing Boolean/discrete parameters
## initial_level_optim [OK : test_initial_level_optim]
## enabled [OK : test_disabled_sts]
## penalize_variation_injection [OK : test_penalize_variation_injection]
## penalize_variation_withdrawal [OK : test_penalize_variation_withdrawal]
## allow_overflow [OK : test_allow_overflow]
## overflow cost, from the hydro properties of the area [OK : test_overflow_cost]

# Testing Float parameters
## injection_nominal_capacity [OK : test_injection_nominal_capacity]
## withdrawal_nominal_capacity [OK: test_withdrawal_nominal_capacity]
## reservoir_capacity [OK: test_reservoir_capacity]
## efficiency [OK : test_efficiency]
## efficiency_withdrawal [OK : test_efficiency_withdrawal]
## initial_level [OK : test_initial_level]

# Testing Timeseries parameters
## p_max_injection [OK : test_p_max_injection]
## p_max_withdrawal [OK : test_p_max_withdrawal]
## lower_rule_curve [OK : test_lower_rule_curve]
## upper_rule_curve [OK : test_upper_rule_curve]
## storage_inflows [OK : test_storage_inflows]
## cost_injection [OK : test_cost_injection]
## cost_withdrawal [OK : test_cost_withdrawal]
## cost_level [OK : test_cost_level]
## cost_variation_injection [OK : test_cost_variation_injection]
## cost_variation_withdrawal [OK : test_cost_variation_withdrawal]

# Testing additional constraints [OK : test_additional_constraints, test_additional_constraint_shifted_weeks]


def random_series(low: float, high: float) -> pd.DataFrame:
    """A reproducible hourly series, uniform between `low` and `high`."""
    return pd.DataFrame(np.random.default_rng(1000).uniform(low, high, (8760, 1)))


def sts_test_procedure(
    study_name: str,
    study_path: Path,
    sts_properties: STStorageProperties,
    load_time_serie_file: Path,
    exec_folder: Path,
) -> None:
    createSTSTestAntaresStudy(
        study_name,
        study_path,
        load_time_serie_file,
        sts_properties,
    )
    original_study_path, converted_study_path = convert_study(
        study_path, study_name, ["st_storage"]
    )
    rel_gap = first_optim_relgap(
        exec_folder, original_study_path, converted_study_path, STS_TEST_SOLVER
    )
    assert rel_gap < STS_TEST_REL_ACCURACY


def sts_test_procedure_float_param(
    sts_properties: STStorageProperties,
    tested_param: str,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # Run base test
    study_name_base = f"e2e_{str(int(100*time()))}"

    createSTSTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        sts_properties,
    )
    original_study_path, converted_study_path = convert_study(
        auto_generated_studies_path, study_name_base, ["st_storage"]
    )
    rel_gap = first_optim_relgap(
        antares_exec_folder, original_study_path, converted_study_path, STS_TEST_SOLVER
    )
    assert rel_gap < STS_TEST_REL_ACCURACY

    ref_value_param = getattr(sts_properties, tested_param)

    for modification in [MODIFICATION_RATIO, 1 / MODIFICATION_RATIO]:
        sts_properties_perturbated = replace(
            sts_properties, **{tested_param: ref_value_param * modification}
        )

        study_name_perturbated = f"e2e_{str(int(100*time()))}"

        createSTSTestAntaresStudy(
            study_name_perturbated,
            auto_generated_studies_path,
            LOAD_FILES_DIR / load_time_serie_file,
            sts_properties_perturbated,
        )
        rel_gap = first_optim_relgap(
            antares_exec_folder,
            auto_generated_studies_path / study_name_perturbated,
            converted_study_path,
            STS_TEST_SOLVER,
        )
        assert rel_gap > 100 * STS_TEST_REL_ACCURACY


@pytest.fixture(scope="session")
def sts_list_general_test() -> list[STStorageProperties]:
    return [
        BASE_STS_PROPERTIES,
        replace(BASE_STS_PROPERTIES, efficiency=0.8),
        replace(BASE_STS_PROPERTIES, reservoir_capacity=100, efficiency=0.8),
        replace(
            BASE_STS_PROPERTIES,
            reservoir_capacity=100,
            efficiency=0.8,
            initial_level=0.2,
        ),
        replace(BASE_STS_PROPERTIES, efficiency_withdrawal=0.9, efficiency=0.85),
    ]  # ,


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_general_sts(
    sts_list_general_test: list[STStorageProperties],
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    for sts_properties in sts_list_general_test:
        study_name = f"e2e_general_test_{str(int(100*time()))}"
        sts_test_procedure(
            study_name,
            auto_generated_studies_path,
            sts_properties,
            LOAD_FILES_DIR / load_time_serie_file,
            antares_exec_folder,
        )


@pytest.mark.parametrize("injection_nominal_capacity_base", [50.0, 100.0, 200.0])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_injection_nominal_capacity(
    injection_nominal_capacity_base: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    sts_properties = replace(
        BASE_STS_PROPERTIES,
        injection_nominal_capacity=injection_nominal_capacity_base,
    )

    sts_test_procedure_float_param(
        sts_properties,
        "injection_nominal_capacity",
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("withdrawal_nominal_capacity_base", [50.0, 100.0, 200.0])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_withdrawal_nominal_capacity(
    withdrawal_nominal_capacity_base: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    sts_properties = replace(
        BASE_STS_PROPERTIES,
        withdrawal_nominal_capacity=withdrawal_nominal_capacity_base,
    )

    sts_test_procedure_float_param(
        sts_properties,
        "withdrawal_nominal_capacity",
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("reservoir_capacity_base", [100.0, 200.0, 300.0])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_reservoir_capacity(
    reservoir_capacity_base: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    sts_properties = replace(
        BASE_STS_PROPERTIES,
        reservoir_capacity=reservoir_capacity_base,
    )

    sts_test_procedure_float_param(
        sts_properties,
        "reservoir_capacity",
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("efficiency_base", [0.5, 0.6, 0.7])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_efficiency(
    efficiency_base: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    sts_properties = replace(
        BASE_STS_PROPERTIES,
        efficiency=efficiency_base,
    )

    sts_test_procedure_float_param(
        sts_properties,
        "efficiency",
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("efficiency_withdrawal_base", [0.5, 0.6, 0.7])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_efficiency_withdrawal(
    efficiency_withdrawal_base: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    sts_properties = replace(
        BASE_STS_PROPERTIES,
        efficiency_withdrawal=efficiency_withdrawal_base,
        efficiency=0.5 / MODIFICATION_RATIO,
    )

    sts_test_procedure_float_param(
        sts_properties,
        "efficiency_withdrawal",
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("initial_level_base", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_initial_level(
    initial_level_base: float,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    sts_properties = replace(
        BASE_STS_PROPERTIES,
        initial_level=initial_level_base,
    )

    sts_test_procedure_float_param(
        sts_properties,
        "initial_level",
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


## ---- Timeseries parameter test helpers ---- ##


def sts_test_procedure_timeseries_param(
    tested_param_key: str,
    base_timeseries: pd.DataFrame,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
    sts_properties: STStorageProperties = BASE_STS_PROPERTIES,
) -> None:
    """Test that a timeseries parameter is correctly handled by the GEMS model.

    Creates a base study with the given timeseries, converts it, verifies near-zero
    relative gap, then creates a perturbed study with MODIFICATION_RATIO * base_timeseries
    and verifies the gap with the original converted study is significantly larger.
    """
    base_sts_timeseries = {tested_param_key: base_timeseries}

    study_name_base = f"e2e_{str(int(100*time()))}"
    createSTSTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        sts_properties,
        sts_timeseries=base_sts_timeseries,
    )
    original_study_path, converted_study_path = convert_study(
        auto_generated_studies_path, study_name_base, ["st_storage"]
    )
    rel_gap = first_optim_relgap(
        antares_exec_folder, original_study_path, converted_study_path, STS_TEST_SOLVER
    )
    assert rel_gap < STS_TEST_REL_ACCURACY

    perturbed_timeseries = base_timeseries * MODIFICATION_RATIO
    perturbed_sts_timeseries = {tested_param_key: perturbed_timeseries}

    study_name_perturbed = f"e2e_{str(int(100*time()))}"
    createSTSTestAntaresStudy(
        study_name_perturbed,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        sts_properties,
        sts_timeseries=perturbed_sts_timeseries,
    )
    rel_gap_perturbed = first_optim_relgap(
        antares_exec_folder,
        auto_generated_studies_path / study_name_perturbed,
        converted_study_path,
        STS_TEST_SOLVER,
    )
    assert rel_gap_perturbed > 100 * STS_TEST_REL_ACCURACY


## ---- Tests for timeseries parameters ---- ##


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_p_max_injection(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    base_timeseries = random_series(0.2, 0.8)
    sts_test_procedure_timeseries_param(
        "pmax_injection",
        base_timeseries,
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_p_max_withdrawal(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    base_timeseries = random_series(0.2, 0.8)
    sts_test_procedure_timeseries_param(
        "pmax_withdrawal",
        base_timeseries,
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_lower_rule_curve(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    base_timeseries = random_series(0, 0.2)
    sts_test_procedure_timeseries_param(
        "lower_rule_curve",
        base_timeseries,
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_upper_rule_curve(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    base_timeseries = random_series(0.6, 0.8)
    sts_test_procedure_timeseries_param(
        "upper_rule_curve",
        base_timeseries,
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_storage_inflows(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    base_timeseries = random_series(1, 9)
    sts_test_procedure_timeseries_param(
        "storage_inflows",
        base_timeseries,
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


## ---- Tests for cost timeseries parameters ---- ##


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_cost_injection(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    base_timeseries = random_series(1, 9)
    sts_test_procedure_timeseries_param(
        "cost_injection",
        base_timeseries,
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_cost_withdrawal(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    base_timeseries = random_series(1, 9)
    sts_test_procedure_timeseries_param(
        "cost_withdrawal",
        base_timeseries,
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_cost_level(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    base_timeseries = random_series(0.5, 1.5)
    sts_test_procedure_timeseries_param(
        "cost_level",
        base_timeseries,
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_cost_variation_injection(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    base_timeseries = random_series(0.5, 1.5)
    sts_test_procedure_timeseries_param(
        "cost_variation_injection",
        base_timeseries,
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
        sts_properties=replace(BASE_STS_PROPERTIES, penalize_variation_injection=True),
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_cost_variation_withdrawal(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    base_timeseries = random_series(0.5, 1.5)
    sts_test_procedure_timeseries_param(
        "cost_variation_withdrawal",
        base_timeseries,
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
        sts_properties=replace(BASE_STS_PROPERTIES, penalize_variation_withdrawal=True),
    )


def sts_test_procedure_bool_param(
    sts_properties: STStorageProperties,
    tested_param: str,
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
    sts_timeseries: Optional[dict[str, pd.DataFrame]] = None,
) -> None:
    # Run base test
    study_name_base = f"e2e_{str(int(100*time()))}"

    createSTSTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        sts_properties,
        sts_timeseries=sts_timeseries,
    )
    original_study_path, converted_study_path = convert_study(
        auto_generated_studies_path, study_name_base, ["st_storage"]
    )
    rel_gap = first_optim_relgap(
        antares_exec_folder, original_study_path, converted_study_path, STS_TEST_SOLVER
    )
    assert rel_gap < STS_TEST_REL_ACCURACY

    ref_value_param = getattr(sts_properties, tested_param)
    sts_properties_perturbated = replace(
        sts_properties, **{tested_param: not ref_value_param}
    )

    study_name_perturbated = f"e2e_{str(int(100*time()))}"

    createSTSTestAntaresStudy(
        study_name_perturbated,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        sts_properties_perturbated,
        sts_timeseries=sts_timeseries,
    )
    rel_gap = first_optim_relgap(
        antares_exec_folder,
        auto_generated_studies_path / study_name_perturbated,
        converted_study_path,
        STS_TEST_SOLVER,
    )
    assert rel_gap > 100 * STS_TEST_REL_ACCURACY


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_allow_overflow(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    sts_properties = BASE_STS_PROPERTIES
    sts_timeseries = {"storage_inflows": pd.DataFrame(100 * np.ones((8760, 1)))}
    sts_test_procedure_bool_param(
        sts_properties,
        "allow_overflow",
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
        sts_timeseries=sts_timeseries,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_initial_level_optim(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # The optimized initial level is converted; fixing it to an empty level
    # changes the optimum
    sts_properties = replace(
        BASE_STS_PROPERTIES, initial_level=0.0, initial_level_optim=True
    )
    sts_test_procedure_bool_param(
        sts_properties,
        "initial_level_optim",
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_penalize_variation_injection(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    sts_properties = replace(BASE_STS_PROPERTIES, penalize_variation_injection=False)
    sts_timeseries = {
        "cost_variation_injection": pd.DataFrame(1.0 * np.ones((8760, 1)))
    }
    sts_test_procedure_bool_param(
        sts_properties,
        "penalize_variation_injection",
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
        sts_timeseries=sts_timeseries,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_penalize_variation_withdrawal(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    sts_properties = replace(BASE_STS_PROPERTIES, penalize_variation_withdrawal=False)
    sts_timeseries = {
        "cost_variation_withdrawal": pd.DataFrame(1.0 * np.ones((8760, 1)))
    }
    sts_test_procedure_bool_param(
        sts_properties,
        "penalize_variation_withdrawal",
        load_time_serie_file,
        auto_generated_studies_path,
        antares_exec_folder,
        sts_timeseries=sts_timeseries,
    )


@pytest.mark.parametrize("load_time_serie_file", LOAD_TIME_SERIE_FILES_STS)
def test_disabled_sts(
    load_time_serie_file: str,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # The base storage stays enabled; a second storage is disabled
    disabled_sts_properties = replace(BASE_STS_PROPERTIES, enabled=False)

    # Run base test: the disabled storage must not be converted
    study_name_base = f"e2e_disabled_base_{str(int(100*time()))}"
    createSTSTestAntaresStudy(
        study_name_base,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        BASE_STS_PROPERTIES,
        extra_sts_properties={"sts_disabled": disabled_sts_properties},
    )
    original_study_path, converted_study_path = convert_study(
        auto_generated_studies_path, study_name_base, ["st_storage"]
    )
    rel_gap = first_optim_relgap(
        antares_exec_folder, original_study_path, converted_study_path, STS_TEST_SOLVER
    )
    assert rel_gap < STS_TEST_REL_ACCURACY

    # Same study with the second storage enabled: it must change the optimum
    study_name_enabled = f"e2e_disabled_enabled_{str(int(100*time()))}"
    createSTSTestAntaresStudy(
        study_name_enabled,
        auto_generated_studies_path,
        LOAD_FILES_DIR / load_time_serie_file,
        BASE_STS_PROPERTIES,
        extra_sts_properties={
            "sts_disabled": replace(disabled_sts_properties, enabled=True)
        },
    )
    rel_gap_enabled = first_optim_relgap(
        antares_exec_folder,
        auto_generated_studies_path / study_name_enabled,
        converted_study_path,
        STS_TEST_SOLVER,
    )
    assert rel_gap_enabled > 100 * STS_TEST_REL_ACCURACY


def test_overflow_cost(
    auto_generated_studies_path: Path, antares_exec_folder: Path
) -> None:
    # The inflows exceed the withdrawal capacity: the storage must overflow
    sts_properties = replace(BASE_STS_PROPERTIES, allow_overflow=True)
    sts_timeseries = {"storage_inflows": random_series(110, 150)}
    base_cost = 1000.0

    def create_study(study_name: str, cost: float) -> None:
        createSTSTestAntaresStudy(
            study_name,
            auto_generated_studies_path,
            LOAD_FILES_DIR / LOAD_TIME_SERIE_FILES_STS[0],
            sts_properties,
            sts_timeseries=sts_timeseries,
            overflow_spilled_cost_difference=cost,
        )

    create_study("e2e_sts_overflow_cost", base_cost)
    original_study_path, converted_study_path = convert_study(
        auto_generated_studies_path, "e2e_sts_overflow_cost", ["st_storage"]
    )
    rel_gap = first_optim_relgap(
        antares_exec_folder, original_study_path, converted_study_path, STS_TEST_SOLVER
    )
    assert rel_gap < STS_TEST_REL_ACCURACY

    create_study("e2e_sts_overflow_cost_perturbed", base_cost * MODIFICATION_RATIO)
    rel_gap = first_optim_relgap(
        antares_exec_folder,
        auto_generated_studies_path / "e2e_sts_overflow_cost_perturbed",
        converted_study_path,
        STS_TEST_SOLVER,
    )
    assert rel_gap > 100 * STS_TEST_REL_ACCURACY


## ---- Tests for additional constraints ---- ##


def additional_constraint_test_procedure(
    study_name: str,
    constraint: STStorageAdditionalConstraint,
    rhs: pd.DataFrame,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
    simulation_start: int = 1,
) -> None:
    """The converted constraint gives the legacy objective, which a perturbed
    right-hand side changes."""
    sts_properties = replace(
        BASE_STS_PROPERTIES, efficiency=0.8, efficiency_withdrawal=0.9
    )

    def create_study(name: str, right_hand_side: pd.DataFrame) -> None:
        createSTSTestAntaresStudy(
            name,
            auto_generated_studies_path,
            LOAD_FILES_DIR / LOAD_TIME_SERIE_FILES_STS[0],
            sts_properties,
            sts_constraints=[(constraint, right_hand_side)],
            simulation_start=simulation_start,
        )

    create_study(study_name, rhs)
    original_study_path, converted_study_path = convert_study(
        auto_generated_studies_path,
        study_name,
        ["st_storage", "st_storage_constraint_*"],
    )
    rel_gap = first_optim_relgap(
        antares_exec_folder, original_study_path, converted_study_path, STS_TEST_SOLVER
    )
    assert rel_gap < STS_TEST_REL_ACCURACY

    create_study(f"{study_name}_perturbed", rhs * MODIFICATION_RATIO)
    rel_gap = first_optim_relgap(
        antares_exec_folder,
        auto_generated_studies_path / f"{study_name}_perturbed",
        converted_study_path,
        STS_TEST_SOLVER,
    )
    assert rel_gap > 100 * STS_TEST_REL_ACCURACY


@pytest.mark.parametrize(
    "variable, operator",
    # netting, with both weights, for each operator (model); each other
    # variable once
    [
        *(
            (AdditionalConstraintVariable.NETTING, operator)
            for operator in AdditionalConstraintOperator
        ),
        (AdditionalConstraintVariable.INJECTION, AdditionalConstraintOperator.GREATER),
        (AdditionalConstraintVariable.WITHDRAWAL, AdditionalConstraintOperator.LESS),
    ],
)
def test_additional_constraints(
    variable: AdditionalConstraintVariable,
    operator: AdditionalConstraintOperator,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    # The first two occurrences overlap
    hours = [range(3, 40, 3), range(30, 90, 4), [100, 101, 102, 110, 150, 168]]
    # Short names: Windows limits the paths of the series to 260 characters
    constraint = STStorageAdditionalConstraint(
        name="c",
        variable=variable,
        operator=operator,
        occurrences=[Occurrence(list(h)) for h in hours],
    )
    rhs = random_series(10, 20)
    if (variable, operator) == (
        AdditionalConstraintVariable.NETTING,
        AdditionalConstraintOperator.LESS,
    ):
        rhs = -rhs  # The storage must empty
    additional_constraint_test_procedure(
        f"sts_{variable.value}_{operator.value}",
        constraint,
        rhs,
        auto_generated_studies_path,
        antares_exec_folder,
    )


def test_additional_constraint_shifted_weeks(
    auto_generated_studies_path: Path, antares_exec_folder: Path
) -> None:
    # The weeks start on the third day of the year. The first occurrence covers
    # the whole week: its mask and its bound are constant
    additional_constraint_test_procedure(
        "sts_shifted",
        STStorageAdditionalConstraint(
            name="c",
            variable=AdditionalConstraintVariable.WITHDRAWAL,
            operator=AdditionalConstraintOperator.LESS,
            occurrences=[
                Occurrence(list(range(1, 169))),
                Occurrence(list(range(1, 25))),
            ],
        ),
        pd.DataFrame(5 * np.ones((8760, 1))),
        auto_generated_studies_path,
        antares_exec_folder,
        simulation_start=3,
    )

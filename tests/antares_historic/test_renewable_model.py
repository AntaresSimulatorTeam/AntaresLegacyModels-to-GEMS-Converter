from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import pytest
from antares.craft.model.renewable import (
    RenewableClusterProperties,
    TimeSeriesInterpretation,
)

from tests.antares_historic.utils import (
    convert_study,
    createRenewableTestAntaresStudy,
    first_optim_relgap,
    random_availability_ratio,
)

LOAD_FILE = Path("tests/antares_historic/data/load_matrix_1.txt")
TEST_REL_ACCURACY = 1e-6
TEST_SOLVER = "highs"
MODIFICATION_RATIO = 1.2


@pytest.mark.parametrize(
    "ts_interpretation, series_scale",
    [
        (TimeSeriesInterpretation.POWER_GENERATION, 100),  # series in MW
        (TimeSeriesInterpretation.PRODUCTION_FACTOR, 1),  # series in [0, 1]
    ],
)
def test_renewable(
    ts_interpretation: TimeSeriesInterpretation,
    series_scale: float,
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
) -> None:
    properties = RenewableClusterProperties(
        unit_count=2, nominal_capacity=50, ts_interpretation=ts_interpretation
    )
    # The legacy solver rounds renewable generation to the MW, the converter does
    # not: use whole MW of the 100 MW installed
    ratio = np.round(100 * random_availability_ratio()) / 100
    series = pd.DataFrame(series_scale * ratio)

    def create_study(renewable_series: pd.DataFrame) -> str:
        study_name = f"renewable_test_study_{str(int(100*time()))}"
        createRenewableTestAntaresStudy(
            study_name,
            auto_generated_studies_path,
            LOAD_FILE,
            properties,
            renewable_series,
        )
        return study_name

    original_study_path, converted_study_path = convert_study(
        auto_generated_studies_path,
        create_study(series),
        ["renewable_power_generation", "renewable_production_factor"],
    )
    # A cluster left legacy would also give the same objective
    system = (converted_study_path / "input" / "system.yml").read_text()
    assert "unique_renewable_pv" in system
    rel_gap = first_optim_relgap(
        antares_exec_folder, original_study_path, converted_study_path, TEST_SOLVER
    )
    assert rel_gap < TEST_REL_ACCURACY

    # The objective depends on the series
    perturbed_study_path = auto_generated_studies_path / create_study(
        series / MODIFICATION_RATIO
    )
    rel_gap = first_optim_relgap(
        antares_exec_folder, perturbed_study_path, converted_study_path, TEST_SOLVER
    )
    assert rel_gap > 10 * TEST_REL_ACCURACY

from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import pytest

from antares_gems_converter.input_converter.src.converter import AntaresStudyConverter
from antares_gems_converter.input_converter.src.parsing import (
    ConversionTemplate,
    parse_conversion_template,
)
from tests.antares_historic.utils import (
    convert_study,
    createMiscGenTestAntaresStudy,
    first_optim_relgap,
)

LOAD_FILES_DIR = Path("tests/antares_historic/data")
MISC_GEN_TEMPLATE = Path(
    "src/antares_gems_converter/input_converter/data/model_configuration/"
    "antares_historic/misc_gen.yml"
)
TEST_REL_ACCURACY = 1e-6
TEST_SOLVER = "highs"


def _misc_gen_template_from_external_data() -> ConversionTemplate:
    """The misc_gen template, its series read from ${area}/misc_gen.csv."""
    with MISC_GEN_TEMPLATE.open() as file:
        template = parse_conversion_template(file)
    data = template.model_dump(by_alias=True, exclude_none=True)
    for component in data["components"]:
        for parameter in component["parameters"]:
            parameter["value"] = {
                "external-data": {"file": "${area}/misc_gen.csv"},
                "column": parameter["value"]["column"],
            }
    return ConversionTemplate.model_validate(data)


def test_misc_gen_from_external_data(
    auto_generated_studies_path: Path,
    antares_exec_folder: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The legacy misc gen series, read from an external file instead of the study
    study_name = f"external_data_test_study_{str(int(100*time()))}"
    misc_gen = pd.DataFrame(100 * np.random.default_rng(1).random((8760, 8)))
    createMiscGenTestAntaresStudy(
        study_name,
        auto_generated_studies_path,
        LOAD_FILES_DIR / "load_matrix_1.txt",
        misc_gen,
    )
    folder = tmp_path / "external"
    (folder / "unique").mkdir(parents=True)
    misc_gen.add_prefix("s").to_csv(folder / "unique" / "misc_gen.csv", index=False)
    template = _misc_gen_template_from_external_data()
    monkeypatch.setattr(
        AntaresStudyConverter,
        "check_templates",
        lambda self: {"misc_gen": template},
    )

    original_study_path, converted_study_path = convert_study(
        auto_generated_studies_path, study_name, ["misc_gen"], folder
    )

    rel_gap = first_optim_relgap(
        antares_exec_folder, original_study_path, converted_study_path, TEST_SOLVER
    )
    assert rel_gap < TEST_REL_ACCURACY

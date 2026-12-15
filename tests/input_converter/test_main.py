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
import shutil
import sys
from pathlib import Path

import pytest

from antares_gems_converter.input_converter.src.data_preprocessing.data_classes import (
    ConversionMode,
)
from antares_gems_converter.input_converter.src.data_preprocessing.preprocessing import (
    ModelConversionPreprocessor,
)
from antares_gems_converter.input_converter.src.main import main
from antares_gems_converter.input_converter.src.templates import MODEL_TEMPLATE_FOLDER

RESOURCES = Path(__file__).parent / "resources"
STUDY_NAME = "mini_test_batterie_BP23"
LIB_PATHS = [
    Path("src/antares_gems_converter/libs/antares_historic/antares_legacy_models.yml"),
    Path("src/antares_gems_converter/libs/reference_models/andromede_v1_models.yml"),
]


def _run_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str) -> Path:
    """Write `config` (with `{study}`, `{output}` and `{libs}` placeholders) to an
    INI file, run the CLI on it and return the converted study folder."""
    study_path = tmp_path / "input" / STUDY_NAME
    shutil.copytree(RESOURCES / STUDY_NAME, study_path)
    output_folder = tmp_path / "output"
    output_folder.mkdir()
    # Spaces after the commas: users write lists this way.
    libs = ", ".join(str(lib.absolute()) for lib in LIB_PATHS)

    conf_path = tmp_path / "config.ini"
    conf_path.write_text(
        config.format(study=study_path, output=output_folder, libs=libs)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "antares-to-gems",
            "--conf",
            str(conf_path),
            "--logging",
            str(tmp_path / "log"),
        ],
    )
    main()
    return output_folder / STUDY_NAME


STUDY_SECTION = (
    "[study]\nstudy_path = {study}\noutput_folder = {output}\nlib_paths = {libs}\n"
)


# No model_list: every template but area
@pytest.mark.parametrize("model_list", ["battery", ""])
def test_main_hybrid_mode_upper_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_list: str
) -> None:
    output = _run_main(
        tmp_path,
        monkeypatch,
        STUDY_SECTION + f"mode = HYBRID\nmodel_list = {model_list}\n",
    )
    system = (output / "input" / "system.yml").read_text()
    assert "fr_battery" in system
    assert "area-connections" in system


def test_main_full_mode_with_template_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    templates = tmp_path / "templates"
    templates.mkdir()
    load = (MODEL_TEMPLATE_FOLDER / "load.yml").read_text(encoding="utf-8")
    (templates / "my_load.yml").write_text(
        load.replace("name: load", "name: my_load").replace("_load", "_my_load")
    )
    output = _run_main(
        tmp_path,
        monkeypatch,
        STUDY_SECTION + f"mode = FULL\ntemplate_folder = {templates}\n",
    )
    # No model_list: the user templates are converted too
    assert "fr_my_load" in (output / "input" / "system.yml").read_text()


def test_main_empty_hybrid_model_list_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As in the former config.ini
    output = _run_main(
        tmp_path,
        monkeypatch,
        STUDY_SECTION + "mode = hybrid\nmodel_list = battery\n[hybrid]\nmodel_list =\n",
    )
    assert "fr_battery" in (output / "input" / "system.yml").read_text()


def test_main_user_scenario_builder_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The user file is passed to the converter, and written with the output
    sb_file = tmp_path / "user.dat"
    sb_file.write_text("my_group, 0 = 1")
    output = _run_main(
        tmp_path,
        monkeypatch,
        "[study]\nstudy_path = {study}\noutput_folder = {output}\n"
        f"lib_paths = {{libs}}\nmodeler_scenario_builder_file = {sb_file}\n",
    )
    written = output / "input" / "data-series" / "modeler-scenariobuilder.dat"
    assert written.read_text().splitlines()[0] == "my_group, 0 = 1"


@pytest.mark.parametrize(
    "config, message",
    [
        (
            "[study]\nstudy_path = {study}\noutput_folder = {output}\n"
            "lib_paths = {libs}\nmode = partial\n",
            "Invalid conversion mode 'partial'",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_folder = {output}\n"
            "lib_paths = {libs}\ntemplate_folder = {output}/missing\n",
            "Invalid template_folder",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_folder = {output}\n",
            "No option 'lib_paths'",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_folder = {output}\n"
            "lib_paths = {libs}\nmode = hybrid\n[hybrid]\nmodel_list = battery\n",
            "'model_list' moved from the 'hybrid' section",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_folder = {output}\n"
            "lib_paths = {libs}\nmodeler_scenario_builder_file = absent.dat\n",
            "Invalid path in configuration file.*absent.dat",
        ),
    ],
)
def test_main_invalid_config_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str, message: str
) -> None:
    with pytest.raises(SystemExit, match=message):
        _run_main(tmp_path, monkeypatch, config)


def test_preprocessed_values_not_shared_between_instances(tmp_path: Path) -> None:
    first = ModelConversionPreprocessor(None, ConversionMode.FULL, tmp_path)  # type: ignore
    second = ModelConversionPreprocessor(None, ConversionMode.FULL, tmp_path)  # type: ignore
    first.preprocessed_values["reservoir_capacity"] = 10.0
    assert second.preprocessed_values == {}

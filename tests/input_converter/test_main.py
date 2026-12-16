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
from antares_gems_converter.input_converter.src import main as main_module
from antares_gems_converter.input_converter.src.main import main

RESOURCES = Path(__file__).parent / "resources"
STUDY_NAME = "mini_test_batterie_BP23"
# Absolute: some tests change the working directory
LIB_PATHS = [
    Path(
        "src/antares_gems_converter/libs/antares_historic/antares_legacy_models.yml"
    ).absolute(),
    Path(
        "src/antares_gems_converter/libs/reference_models/andromede_v1_models.yml"
    ).absolute(),
]


def _run_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str) -> Path:
    """Write `config` (with `{study}`, `{output}` and `{libs}` placeholders) to an
    INI file, run the CLI on it and return the converted study folder."""
    study_path = tmp_path / "input" / STUDY_NAME
    shutil.copytree(RESOURCES / STUDY_NAME, study_path)
    output_path = tmp_path / "output"
    # Spaces after the commas: users write lists this way.
    libs = ", ".join(str(lib.absolute()) for lib in LIB_PATHS)

    conf_path = tmp_path / "config.ini"
    conf_path.write_text(config.format(study=study_path, output=output_path, libs=libs))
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
    return output_path


def test_main_hybrid_mode_upper_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = _run_main(
        tmp_path,
        monkeypatch,
        "[study]\nstudy_path = {study}\noutput_path = {output}\n"
        "lib_paths = {libs}\nmode = HYBRID\n\n[hybrid]\nmodel_list = battery\n",
    )
    system = (output / "input" / "system.yml").read_text()
    assert "fr_battery" in system
    assert "area-connections" in system


def test_main_full_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = _run_main(
        tmp_path,
        monkeypatch,
        "[study]\nstudy_path = {study}\noutput_path = {output}\n"
        "lib_paths = {libs}\nmode = FULL\n",
    )
    assert (output / "input" / "system.yml").is_file()


def test_main_user_scenario_builder_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The user file is passed to the converter, and written with the output
    sb_file = tmp_path / "user.dat"
    sb_file.write_text("my_group, 0 = 1")
    output = _run_main(
        tmp_path,
        monkeypatch,
        "[study]\nstudy_path = {study}\noutput_path = {output}\n"
        f"lib_paths = {{libs}}\nmodeler_scenario_builder_file = {sb_file}\n",
    )
    written = output / "input" / "data-series" / "modeler-scenariobuilder.dat"
    assert written.read_text().splitlines()[0] == "my_group, 0 = 1"


@pytest.mark.parametrize(
    "config, message",
    [
        (
            "[study]\nstudy_path = {study}\noutput_path = {output}\n"
            "lib_paths = {libs}\nmode = partial\n",
            "Invalid conversion mode 'partial'",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_path = {output}\n"
            "lib_paths = {libs}\nmode = hybrid\n",
            "no 'model_list'",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_path = {output}\n",
            "No option 'lib_paths'",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_folder = {output}\n"
            "lib_paths = {libs}\nmode = FULL\n"
            "external_data_folder = {output}/absent\n",
            "absent",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_path = {output}\n"
            "lib_paths = {libs}\nmode = FULL\n"
            "external_data_folder = {output}/absent\n",
            "absent",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_path = {output}\n"
            "lib_paths = {libs}\nmodeler_scenario_builder_file = absent.dat\n",
            "Invalid path in configuration file.*absent.dat",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_path =\nlib_paths = {libs}\n",
            "'output_path' is empty",
        ),
        (
            "[study]\nstudy_path =\noutput_path = {output}\nlib_paths = {libs}\n",
            "'study_path' is empty",
        ),
        (
            "[study]\nstudy_path = {study}\noutput_path = {output}\n"
            "lib_paths = {libs}\noverwrite = maybe\n",
            "Invalid 'overwrite'",
        ),
    ],
)
def test_main_invalid_config_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str, message: str
) -> None:
    with pytest.raises(SystemExit, match=message):
        _run_main(tmp_path, monkeypatch, config)


@pytest.mark.parametrize(
    "value, expected",
    [("", None), ("external", Path("external"))],
    ids=["empty", "relative"],
)
def test_main_external_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, expected
) -> None:
    # A relative folder is relative to the working directory
    monkeypatch.chdir(tmp_path)
    (tmp_path / "external").mkdir()
    received = {}

    class SpyConverter:
        def __init__(self, **kwargs) -> None:
            received.update(kwargs)

        def process_all(self) -> None:
            pass

    monkeypatch.setattr(main_module, "AntaresStudyConverter", SpyConverter)
    _run_main(
        tmp_path,
        monkeypatch,
        "[study]\nstudy_path = {study}\noutput_folder = {output}\n"
        f"lib_paths = {{libs}}\nmode = FULL\nexternal_data_folder = {value}\n",
    )
    assert received["external_data_folder"] == expected


def test_preprocessed_values_not_shared_between_instances(tmp_path: Path) -> None:
    first = ModelConversionPreprocessor(None, ConversionMode.FULL, tmp_path)  # type: ignore
    second = ModelConversionPreprocessor(None, ConversionMode.FULL, tmp_path)  # type: ignore
    first.preprocessed_values["reservoir_capacity"] = 10.0
    assert second.preprocessed_values == {}

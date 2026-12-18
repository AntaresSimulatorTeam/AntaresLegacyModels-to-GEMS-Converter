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
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from antares_gems_converter.input_converter.src.conversion_config import (
    ConversionConfig,
    read_conversion_config,
)
from antares_gems_converter.input_converter.src.main import main
from antares_gems_converter.input_converter.src.templates import DEFAULT_TEMPLATE_FOLDER

RESOURCES = Path(__file__).parent / "resources"
STUDY_NAME = "mini_test_batterie_BP23"
LIB_PATHS = [
    Path("src/antares_gems_converter/libs/antares_historic/antares_legacy_models.yml"),
    Path("src/antares_gems_converter/libs/reference_models/andromede_v1_models.yml"),
]
EXAMPLE_CONFIG = Path("src/antares_gems_converter/input_converter/data/config.yml")


def _config(tmp_path: Path, **options) -> dict:
    """The required keys, with the study of the resources, and `options`
    (snake_case)."""
    config = {
        "study-path": str(RESOURCES / STUDY_NAME),
        "output-path": str(tmp_path / "output"),
        "lib-paths": [str(lib.absolute()) for lib in LIB_PATHS],
    }
    config.update({key.replace("_", "-"): value for key, value in options.items()})
    return {"conversion": config}


def _run_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options) -> Path:
    """Run the CLI on a copy of the study and return the converted study folder."""
    study_path = tmp_path / "input" / STUDY_NAME
    shutil.copytree(RESOURCES / STUDY_NAME, study_path)
    conf_path = tmp_path / "config.yml"
    config = _config(tmp_path, study_path=str(study_path), **options)
    conf_path.write_text(yaml.safe_dump(config))
    log_path = tmp_path / "log"
    monkeypatch.setattr(
        sys,
        "argv",
        ["antares-to-gems", "--conf", str(conf_path), "--logging", str(log_path)],
    )
    main()
    return tmp_path / "output"


def test_main_hybrid_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = _run_main(
        tmp_path, monkeypatch, mode="hybrid", models_to_convert=["battery"]
    )
    system = (output / "input" / "system.yml").read_text()
    assert "fr_battery" in system
    assert "area-connections" in system


def test_main_default_models_and_user_scenario_builder_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sb_file = tmp_path / "user.dat"
    sb_file.write_text("my_group, 0 = 1")
    output = _run_main(
        tmp_path,
        monkeypatch,
        # A key without value is the same as no key
        models_to_convert=None,
        modeler_scenario_builder_file=str(sb_file),
    )
    system = (output / "input" / "system.yml").read_text()
    assert "id: fr_node" in system and "id: fr_load" in system
    assert "fr_battery" not in system
    written = output / "input" / "data-series" / "modeler-scenariobuilder.dat"
    assert written.read_text().splitlines()[0] == "my_group, 0 = 1"


def test_main_user_template_reading_external_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    templates, external = tmp_path / "templates", tmp_path / "external"
    templates.mkdir()
    external.mkdir()
    load = pd.DataFrame({"load": np.arange(8760.0)})
    load.to_csv(external / "load.csv", index=False)
    template = yaml.safe_load(
        (DEFAULT_TEMPLATE_FOLDER / "load.yml").read_text(encoding="utf-8")
    )
    template["template"]["name"] = "my_load"
    [parameter] = template["template"]["components"][0]["parameters"]
    parameter["value"] = {"external-data": {"file": "load.csv"}}
    (templates / "my_load.yml").write_text(yaml.safe_dump(template))
    output = _run_main(
        tmp_path,
        monkeypatch,
        template_folder=str(templates),
        external_data_folder=str(external),
        models_to_convert=["area", "my_load"],
    )
    assert "fr_load" in (output / "input" / "system.yml").read_text()
    written = pd.read_csv(
        output / "input" / "data-series" / "load_fr_load.tsv", sep="\t", header=None
    )
    assert written[0].to_numpy() == pytest.approx(load["load"].to_numpy())


def test_main_exits_with_all_the_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="(?s)Aborting.*mode: .*template-folder: "):
        _run_main(tmp_path, monkeypatch, mode="partial", template_folder="absent")


@pytest.mark.parametrize(
    "options, message",
    [
        ({"model_list": ["area"]}, "model-list: Extra inputs are not permitted"),
        ({"study_path": ""}, "study-path: .*the path is empty"),
        ({"output_path": "absent/output"}, "output-path: .*absent does not exist"),
    ],
)
def test_invalid_option(tmp_path: Path, options: dict, message: str) -> None:
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(_config(tmp_path, **options)))
    with pytest.raises(ValueError, match=message):
        read_conversion_config(path)


@pytest.mark.parametrize(
    "content, message",
    [
        ("study-path: here", "single root key, 'conversion'"),
        ('conversion: "C:\\Users"', "not a valid YAML file"),
    ],
)
def test_invalid_file(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "config.yml"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        read_conversion_config(path)


def test_example_config_has_every_option() -> None:
    text = EXAMPLE_CONFIG.read_text(encoding="utf-8")
    keys = re.findall(r"^  (?:# )?([a-z-]+):", text, flags=re.MULTILINE)
    assert sorted(keys) == sorted(
        str(field.alias) for field in ConversionConfig.model_fields.values()
    )

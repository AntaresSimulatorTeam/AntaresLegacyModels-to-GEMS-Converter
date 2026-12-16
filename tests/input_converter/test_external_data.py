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
"""Template values read from the external data folder (external-data)."""
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import pytest
from antares.craft.model.settings.general import GeneralParametersUpdate
from antares.craft.model.settings.study_settings import StudySettingsUpdate
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.converter import AntaresStudyConverter
from antares_gems_converter.input_converter.src.data_preprocessing.preprocessing import (
    SERIES_FOLDER,
)
from antares_gems_converter.input_converter.src.logger import Logger
from antares_gems_converter.input_converter.src.parsing import ConversionTemplate

TABLE = "area,cost,carrier\nfr,10,electricity\nit,20,gas\n"
AREAS = ["fr", "it"]


def _template(
    parameters: list[dict],
    properties: Optional[list[dict]] = None,
    parameter_name: str = "area",
    name: str = "external",
    scenario_group: Optional[str] = None,
) -> ConversionTemplate:
    component: dict = {
        "id": f"${{{parameter_name}}}_external",
        "parameters": parameters,
        "properties": properties or [],
    }
    if scenario_group is not None:
        component["scenario-group"] = scenario_group
    return ConversionTemplate.model_validate(
        {
            "name": name,
            "model": "lib.model",
            "template-parameters": [{"name": parameter_name}],
            "components": [component],
        }
    )


def _parameter(
    value: dict, time_dependent=False, scenario_dependent=False, id="p"
) -> dict:
    return {
        "id": id,
        "time-dependent": time_dependent,
        "scenario-dependent": scenario_dependent,
        "value": value,
    }


def _external(file: str, key: Optional[str] = None, field: Optional[str] = None):
    """An external-data value: a series file, or a cell when key is given."""
    external: dict = {"file": file}
    if key is not None:
        external["cell"] = {"key": key, "field": field}
    return {"external-data": external}


def _converter(
    study: Study,
    external_data_folder: Optional[Union[Path, str]],
    sb_file: Optional[Path] = None,
):
    return AntaresStudyConverter(
        study_input=study,
        logger=Logger(__name__, study.path),
        models_to_convert=[],
        output_folder=study.path.parent / "converter_output",
        external_data_folder=external_data_folder,
        modeler_scenario_builder_file=sb_file,
    )


def _written(converter: AntaresStudyConverter, name: str) -> pd.DataFrame:
    return pd.read_csv(
        converter.output_folder / "input" / SERIES_FOLDER / f"{name}.tsv",
        sep="\t",
        header=None,
    )


def _write_csv_series(path: Path, data) -> None:
    pd.DataFrame(data).add_prefix("s").to_csv(path, index=False)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    folder = tmp_path / "external"
    folder.mkdir()
    return folder


@pytest.mark.parametrize(
    "parameters, properties, match",
    [
        pytest.param(
            [_parameter({"constant": 1, **_external("a.csv")})],
            [],
            "exactly one of",
            id="two sources",
        ),
        pytest.param([_parameter({})], [], "exactly one of", id="no source"),
        pytest.param(
            [_parameter({"object-properties": {"type": "unknown"}})],
            [],
            "Unknown value type",
            id="unknown object type",
        ),
        pytest.param(
            [_parameter({**_external("a.csv", "k", "f"), "column": 0})],
            [],
            "column does not apply",
            id="column with a cell",
        ),
        pytest.param(
            [_parameter({**_external("a.csv"), "column": -1})],
            [],
            "greater than or equal to 0",
            id="negative column",
        ),
        pytest.param(
            [_parameter({"external-data": {"file": "a.csv", "cell": {"key": "k"}}})],
            [],
            "cell.field",
            id="cell without field",
        ),
        pytest.param(
            [_parameter(_external("a.csv", "k", "f"), time_dependent=True)],
            [],
            "neither time- nor scenario-dependent",
            id="time-dependent cell",
        ),
        pytest.param(
            [],
            [{"id": "c", "value": _external("a.csv")}],
            "must set a cell",
            id="property from a series",
        ),
    ],
)
def test_rejected_at_load(parameters, properties, match):
    with pytest.raises(ValueError, match=match):
        _template(parameters, properties)


@pytest.mark.parametrize(
    "value", [_external("${link}.csv"), _external("t.csv", "${link}", "cost")]
)
def test_bare_link_rejected_at_load(value):
    with pytest.raises(ValueError, match="area_from_id"):
        _template([_parameter(value)], parameter_name="link")


def _error(
    value,
    match,
    time_dependent=True,
    scenario_dependent=False,
    has_folder=True,
    id=None,
):
    return pytest.param(
        value, time_dependent, scenario_dependent, has_folder, match, id=id
    )


@pytest.mark.parametrize(
    "value, time_dependent, scenario_dependent, has_folder, match",
    [
        _error(
            _external("a.csv"),
            "no external_data_folder",
            has_folder=False,
            id="no folder",
        ),
        _error(_external("../outside.csv"), "is outside", id="outside"),
        _error(_external("absent.csv"), "not found", id="absent"),
        _error(_external("series.txt"), ".csv or .tsv", id="extension"),
        _error(
            _external("t.tsv", "fr", "cost"),
            "'12,5' is not a number",
            False,
            id="cell comma",
        ),
        _error(_external("short.csv"), "expected 8760", id="rows"),
        _error(_external("series.csv"), "and 1 column", id="columns"),
        _error({**_external("series.csv"), "column": 2}, "no column 2", id="column"),
        _error(_external("t.csv", "de", "cost"), "not in the table", False, id="key"),
        _error(_external("t.csv", "fr", "x"), "not in the table", False, id="field"),
        _error(
            _external("empty.csv", "fr", "cost"), "'cost': empty", False, id="empty"
        ),
        _error(
            _external("duplicates.csv", "fr", "cost"),
            "duplicate keys",
            False,
            id="duplicates",
        ),
    ],
)
def test_conversion_errors(
    local_study_w_areas: Study,
    folder: Path,
    value,
    time_dependent,
    scenario_dependent,
    has_folder,
    match,
):
    (folder.parent / "outside.csv").write_text("1\n")
    _write_csv_series(folder / "series.csv", np.ones((8760, 2)))
    (folder / "series.txt").write_text("1\n")
    (folder / "t.tsv").write_text("area\tcost\nfr\t12,5\n")
    (folder / "short.csv").write_text("s\n1\n2\n3\n")
    (folder / "t.csv").write_text(TABLE)
    (folder / "empty.csv").write_text("area,cost\nfr,\n")
    (folder / "duplicates.csv").write_text("area,cost\nfr,1\nfr,2\n")
    template = _template([_parameter(value, time_dependent, scenario_dependent)])
    converter = _converter(local_study_w_areas, folder if has_folder else None)

    with pytest.raises(ValueError, match=match):
        converter.apply_conversion_template(template)


@pytest.mark.parametrize(
    "file, content, match",
    [
        pytest.param("s.csv", "12,5\n", "a header row is needed", id="no header"),
        pytest.param(
            "s.csv",
            "s1,s2\n12,5,3,2\n",
            "Expected 2 fields in line 2, saw 4",
            id="decimal comma",
        ),
        pytest.param("s.csv", "s1,\n1,2\n", "non-empty and unique", id="empty name"),
        pytest.param(
            "s.csv", "s1,s1\n1,2\n", "non-empty and unique", id="duplicate name"
        ),
        pytest.param(
            "s.tsv",
            "1\t12,5\n",
            "could not convert.*'12,5'.*decimal separator",
            id="tsv decimal comma",
        ),
        pytest.param("s.tsv", "1\t2\n3\n", "empty, nan or infinite", id="short row"),
        pytest.param("s.tsv", "inf\n", "empty, nan or infinite", id="inf"),
    ],
)
def test_malformed_series_file(
    local_study_w_areas: Study, folder: Path, file, content, match
):
    (folder / file).write_text(content)
    template = _template(
        [_parameter(_external(file), scenario_dependent=True)], scenario_group="g"
    )

    with pytest.raises(ValueError, match=match):
        _converter(local_study_w_areas, folder).apply_conversion_template(template)


def test_series_column_and_operation(local_study_w_areas: Study, folder: Path):
    series = {
        area: pd.DataFrame(np.random.default_rng(i).random((8760, 3)))
        for i, area in enumerate(AREAS)
    }
    for area, data in series.items():
        (folder / area).mkdir()
        data.to_csv(folder / area / "series.tsv", sep="\t", header=False, index=False)
    template = _template(
        [
            _parameter(
                {
                    **_external("${area}/series.tsv"),
                    "column": 1,
                    "operation": {"multiply-by": 2},
                },
                time_dependent=True,
            )
        ]
    )
    converter = _converter(local_study_w_areas, folder)

    fragment = converter.apply_conversion_template(template)

    for component, (area, data) in zip(fragment.components, series.items()):
        assert component.parameters[0].value == f"p_{area}_external"
        written = _written(converter, f"p_{area}_external")
        assert written[0].to_numpy() == pytest.approx(2 * data[1].to_numpy())


@pytest.mark.parametrize(
    "time_dependent, data",
    [(True, np.random.default_rng(0).random((8760, 3))), (False, [[1.0, 2.0, 3.0]])],
)
def test_scenario_dependent_series(
    local_study_w_areas: Study, folder: Path, time_dependent, data
):
    # Several columns: one series per scenario, written as a matrix. No legacy
    # object is read: the scenario group comes from the user file
    _write_csv_series(folder / "series.csv", data)
    template = _template(
        [_parameter(_external("series.csv"), time_dependent, scenario_dependent=True)],
        scenario_group="g",
    )
    sb_file = folder.parent / "user.dat"
    sb_file.write_text("g, 0 = 3")
    converter = _converter(local_study_w_areas, folder, sb_file)

    fragment = converter.apply_conversion_template(template)

    assert fragment.components[0].scenario_group == "g"
    parameter = fragment.components[0].parameters[0]
    assert (parameter.time_dependent, parameter.scenario_dependent) == (
        time_dependent,
        True,
    )
    assert _written(converter, "p_fr_external").to_numpy() == pytest.approx(
        np.array(data)
    )


def _three_mc_years_with_load_sb(study: Study, load_sb: list[int | None]) -> None:
    """3 MC years; each area has 3 load series and the legacy SB `load_sb`."""
    study.update_settings(
        StudySettingsUpdate(general_parameters=GeneralParametersUpdate(nb_years=3))
    )
    sb = study.get_scenario_builder()
    for area in AREAS:
        study.get_areas()[area].set_load(pd.DataFrame(np.ones((8760, 3))))
        sb.load.get_area(area).set_new_scenario(load_sb)
    study.set_scenario_builder(sb)


def _load_and_external(file: str) -> list[dict]:
    """A legacy load parameter and an external series, in one component."""
    return [
        _parameter(
            {"object-properties": {"type": "load", "area": "${area}"}},
            True,
            True,
            id="legacy",
        ),
        _parameter(_external(file), True, True, id="external"),
    ]


@pytest.mark.parametrize(
    "columns, user_group, valid",
    [(3, False, True), (2, False, False), (2, True, False)],
)
def test_scenario_group_columns(
    local_study_w_areas: Study, folder: Path, columns, user_group, valid
):
    # The external columns are drawn with the series numbers of the group: the
    # legacy SB entries of the load, or the user file
    _three_mc_years_with_load_sb(local_study_w_areas, [3, 1, 2])
    data = np.random.default_rng(0).random((8760, columns))
    _write_csv_series(folder / "series.csv", data)
    template = _template(
        _load_and_external("series.csv"),
        name="load",
        scenario_group="load_${area}_group",
    )
    sb_file = None
    if user_group:
        sb_file = folder.parent / "user.dat"
        sb_file.write_text("\n".join(f"load_fr_group, {y} = 3" for y in range(3)))
    converter = _converter(local_study_w_areas, folder, sb_file)

    if not valid:
        with pytest.raises(ValueError, match="2 columns, 3 needed"):
            converter.apply_conversion_template(template)
        return
    fragment = converter.apply_conversion_template(template)

    component = fragment.components[0]
    assert component.scenario_group == "load_fr_group"
    assert fragment.group_data["load_fr_group"] == {0: 3, 1: 1, 2: 2}
    assert component.parameters[1].scenario_dependent


def test_single_value_series_is_a_scalar(local_study_w_areas: Study, folder: Path):
    (folder / "value.csv").write_text("s\n5\n")
    template = _template([_parameter(_external("value.csv"))])

    # The folder can also be given as a str
    fragment = _converter(local_study_w_areas, str(folder)).apply_conversion_template(
        template
    )

    assert [c.parameters[0].value for c in fragment.components] == [5.0, 5.0]


def test_table_cells(local_study_w_areas: Study, folder: Path):
    (folder / "table.csv").write_text(TABLE)
    template = _template(
        [_parameter(_external("table.csv", "${area}", "cost"))],
        [
            {"id": "carrier", "value": _external("table.csv", "${area}", "carrier")},
            {
                "id": "double_cost",
                "value": {
                    **_external("table.csv", "${area}", "cost"),
                    "operation": {"multiply-by": 2},
                },
            },
        ],
    )

    fragment = _converter(local_study_w_areas, folder).apply_conversion_template(
        template
    )

    assert [
        (c.parameters[0].value, [p.value for p in c.properties])
        for c in fragment.components
    ] == [(10.0, ["electricity", "20.0"]), (20.0, ["gas", "40.0"])]


def test_divide_by_cell(local_study_w_areas: Study, folder: Path):
    (folder / "table.csv").write_text(TABLE)
    _write_csv_series(folder / "series.csv", np.arange(8760.0))
    template = _template(
        [
            _parameter(_external("table.csv", "${area}", "cost"), id="cost"),
            _parameter(
                {**_external("series.csv"), "operation": {"divide-by": "cost"}},
                time_dependent=True,
            ),
        ]
    )
    converter = _converter(local_study_w_areas, folder)

    converter.apply_conversion_template(template)

    for area, cost in zip(AREAS, [10, 20]):
        written = _written(converter, f"p_{area}_external")
        assert written[0].to_numpy() == pytest.approx(np.arange(8760.0) / cost)


def test_external_file_read_once(
    local_study_w_areas: Study, folder: Path, monkeypatch: pytest.MonkeyPatch
):
    _write_csv_series(folder / "series.csv", np.random.default_rng(0).random((8760, 2)))
    template = _template(
        [
            _parameter({**_external("series.csv"), "column": i}, True, id=f"p{i}")
            for i in range(2)
        ]
    )
    read_csv = pd.read_csv
    paths: list = []

    def counting_read_csv(path, *args, **kwargs):
        paths.append(path)
        return read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", counting_read_csv)

    _converter(local_study_w_areas, folder).apply_conversion_template(template)

    # Two parameters, two areas: one read
    assert paths.count((folder / "series.csv").resolve()) == 1

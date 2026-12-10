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
from typing import Optional

import numpy as np
import pandas as pd
import pytest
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
) -> ConversionTemplate:
    return ConversionTemplate.model_validate(
        {
            "name": "external",
            "model": "lib.model",
            "template-parameters": [{"name": parameter_name}],
            "components": [
                {
                    "id": f"${{{parameter_name}}}_external",
                    "parameters": parameters,
                    "properties": properties or [],
                }
            ],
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


def _converter(study: Study, external_data_folder: Optional[Path]):
    return AntaresStudyConverter(
        study_input=study,
        logger=Logger(__name__, study.path),
        models_to_convert=[],
        output_folder=study.path.parent / "converter_output",
        external_data_folder=external_data_folder,
    )


def _written(converter: AntaresStudyConverter, name: str) -> pd.DataFrame:
    return pd.read_csv(
        converter.output_folder / "input" / SERIES_FOLDER / f"{name}.tsv",
        sep="\t",
        header=None,
    )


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
        _error(_external("../outside.csv"), "outside", id="outside"),
        _error(_external("absent.csv"), "not found", id="absent"),
        _error(_external("series.txt"), ".csv or .tsv", id="extension"),
        _error(_external("text.csv"), "text.csv", False, id="not a number"),
        _error(_external("holes.csv"), "missing values", False, True, id="holes"),
        _error(_external("short.csv"), "expected 8760", id="rows"),
        _error(_external("series.csv"), "and 1 column", id="columns"),
        _error({**_external("series.csv"), "column": 2}, "no column 2", id="column"),
        _error(_external("t.csv", "de", "cost"), "not in the table", False, id="key"),
        _error(_external("t.csv", "fr", "x"), "not in the table", False, id="field"),
        _error(_external("t.csv", "fr", "carrier"), "not a number", False, id="text"),
        _error(_external("empty.csv", "fr", "cost"), "empty", False, id="empty"),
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
    pd.DataFrame(np.ones((8760, 2))).to_csv(
        folder / "series.csv", header=False, index=False
    )
    (folder / "series.txt").write_text("1\n")
    (folder / "text.csv").write_text("a\n")
    (folder / "holes.csv").write_text("1,2\n3\n")
    (folder / "short.csv").write_text("1\n2\n3\n")
    (folder / "t.csv").write_text(TABLE)
    (folder / "empty.csv").write_text("area,cost\nfr,\n")
    (folder / "duplicates.csv").write_text("area,cost\nfr,1\nfr,2\n")
    template = _template([_parameter(value, time_dependent, scenario_dependent)])
    converter = _converter(local_study_w_areas, folder if has_folder else None)

    with pytest.raises(ValueError, match=match):
        converter.apply_conversion_template(template)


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
    # Several columns: one series per scenario, written as a matrix
    pd.DataFrame(data).to_csv(folder / "series.csv", header=False, index=False)
    template = _template(
        [_parameter(_external("series.csv"), time_dependent, scenario_dependent=True)]
    )
    converter = _converter(local_study_w_areas, folder)

    fragment = converter.apply_conversion_template(template)

    parameter = fragment.components[0].parameters[0]
    assert (parameter.time_dependent, parameter.scenario_dependent) == (
        time_dependent,
        True,
    )
    assert _written(converter, "p_fr_external").to_numpy() == pytest.approx(
        np.array(data)
    )


def test_single_value_series_is_a_scalar(local_study_w_areas: Study, folder: Path):
    (folder / "value.csv").write_text("5\n")
    template = _template([_parameter(_external("value.csv"))])

    fragment = _converter(local_study_w_areas, folder).apply_conversion_template(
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
    pd.DataFrame(np.arange(8760.0)).to_csv(
        folder / "series.csv", header=False, index=False
    )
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
    pd.DataFrame(np.random.default_rng(0).random((8760, 2))).to_csv(
        folder / "series.csv", header=False, index=False
    )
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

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
from gems_craft.study.resolve_components import build_data_base
from gems_craft.study.scenario_builder import ScenarioBuilder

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
    parameter_type: str = "area",
    scenario_group: Optional[str] = None,
) -> ConversionTemplate:
    component: dict = {
        "id": f"${{{parameter_type}}}_external",
        "parameters": parameters,
        "properties": properties or [],
    }
    if scenario_group is not None:
        component["scenario-group"] = scenario_group
    return ConversionTemplate.model_validate(
        {
            "name": "external",
            "model": "lib.model",
            "template-parameters": [
                {
                    "type": parameter_type,
                    "placeholders": {parameter_type: f"${{{parameter_type}}}"},
                }
            ],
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
    **kwargs,
):
    return AntaresStudyConverter(
        study_input=study,
        logger=Logger(__name__, study.path),
        models_to_convert=[],
        output_path=study.path.parent / "converter_output",
        external_data_folder=external_data_folder,
        modeler_scenario_builder_file=sb_file,
        **kwargs,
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
            "do not apply to an external-data cell",
            id="column with a cell",
        ),
        pytest.param(
            [
                _parameter(
                    {**_external("a.csv", "k", "f"), "operation": {"type": "max"}}
                )
            ],
            [],
            "do not apply to an external-data cell",
            id="max of a cell",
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
        pytest.param(
            [_parameter(_external("a.tsv", "k", "f"))],
            [],
            "read from a .csv",
            id="cell of a tsv",
        ),
    ],
)
def test_rejected_at_load(parameters, properties, match):
    with pytest.raises(ValueError, match=match):
        _template(parameters, properties)


def _error(
    value,
    match,
    time_dependent=True,
    has_folder=True,
    id=None,
):
    return pytest.param(value, time_dependent, has_folder, match, id=id)


@pytest.mark.parametrize(
    "value, time_dependent, has_folder, match",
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
            _external("comma.csv", "fr", "cost"),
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
    has_folder,
    match,
):
    (folder.parent / "outside.csv").write_text("1\n")
    _write_csv_series(folder / "series.csv", np.ones((8760, 2)))
    (folder / "series.txt").write_text("1\n")
    (folder / "comma.csv").write_text('area,cost\nfr,"12,5"\n')
    (folder / "short.csv").write_text("s\n1\n2\n3\n")
    (folder / "t.csv").write_text(TABLE)
    (folder / "empty.csv").write_text("area,cost\nfr,\n")
    (folder / "duplicates.csv").write_text("area,cost\nfr,1\nfr,2\n")
    template = _template([_parameter(value, time_dependent)])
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
        pytest.param("s.csv", "s1,s2\n", "no row after", id="header only"),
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


def test_scenario_dependent_value(local_study_w_areas: Study, folder: Path):
    # One row: a value per scenario, constant over time. No legacy object is
    # read: the scenario group comes from the user file
    data = [[1.0, 2.0, 3.0]]
    _write_csv_series(folder / "series.csv", data)
    template = _template(
        [_parameter(_external("series.csv"), scenario_dependent=True)],
        scenario_group="g",
    )
    sb_file = folder.parent / "user.dat"
    sb_file.write_text("g, 0 = 3")
    converter = _converter(local_study_w_areas, folder, sb_file)

    fragment = converter.apply_conversion_template(template)

    assert fragment.components[0].scenario_group == "g"
    parameter = fragment.components[0].parameters[0]
    assert parameter.scenario_dependent and not parameter.time_dependent
    assert _written(converter, "p_fr_external").to_numpy() == pytest.approx(
        np.array(data)
    )


def _three_mc_years_with_load_sb(
    study: Study, load_sb: list[int], load_series: int = 3
) -> None:
    """3 MC years; each area has `load_series` load series and the legacy SB
    `load_sb`."""
    study.update_settings(
        StudySettingsUpdate(general_parameters=GeneralParametersUpdate(nb_years=3))
    )
    load = pd.DataFrame(np.random.default_rng(1).random((8760, load_series)))
    sb = study.get_scenario_builder()
    for area in AREAS:
        study.get_areas()[area].set_load(load)
        sb.load.get_area(area).set_new_scenario(load_sb)
    study.set_scenario_builder(sb)


def _template_with_load_and_other(value: dict) -> ConversionTemplate:
    """A template whose component has two scenario-dependent parameters: `load`,
    the load of the study, and `other`, which reads `value`."""
    load = {"object-properties": {"type": "load", "area": "${area}"}}
    return _template(
        [
            _parameter(load, True, True, id="load"),
            _parameter(value, True, True, id="other"),
        ],
        scenario_group="load_${area}_group",
    )


def test_too_few_external_columns(local_study_w_areas: Study, folder: Path):
    # The group of the user file reads series 3
    _write_csv_series(folder / "series.csv", np.random.default_rng(0).random((8760, 2)))
    template = _template(
        [_parameter(_external("series.csv"), True, True)], scenario_group="g"
    )
    sb_file = folder.parent / "user.dat"
    sb_file.write_text("g, 0 = 3")

    with pytest.raises(ValueError, match="2 columns, 3 needed"):
        _converter(local_study_w_areas, folder, sb_file).apply_conversion_template(
            template
        )


@pytest.mark.parametrize("columns, column", [(1, None), (2, 1)])
def test_single_external_series_in_a_group(
    local_study_w_areas: Study, folder: Path, columns, column
):
    # The load is drawn among 3 series, the external parameter reads only one:
    # it does not depend on the scenario, and needs no 3 columns
    _three_mc_years_with_load_sb(local_study_w_areas, [3, 1, 2])
    data = np.random.default_rng(0).random((8760, columns))
    _write_csv_series(folder / "series.csv", data)
    template = _template_with_load_and_other(
        {**_external("series.csv"), "column": column}
    )
    converter = _converter(local_study_w_areas, folder)

    fragment = converter.apply_conversion_template(template)

    assert fragment.group_data["load_fr_group"] == {0: 3, 1: 1, 2: 2}
    component = fragment.components[0]
    assert component.scenario_group == "load_fr_group"
    load, external = component.parameters
    assert load.scenario_dependent
    assert external.time_dependent and not external.scenario_dependent
    written = _written(converter, "other_fr_external")
    assert written.to_numpy() == pytest.approx(data[:, [column or 0]])


MISC_GEN = {"object-properties": {"type": "misc_gen", "area": "${area}"}}


@pytest.mark.parametrize(
    "load_series, value",
    [(1, _external("series.csv")), (3, _external("series.csv")), (3, MISC_GEN)],
    ids=["single load series", "several load series", "misc gen"],
)
def test_series_without_legacy_sb_need_a_user_group(
    local_study_w_areas: Study, folder: Path, load_series, value
):
    # The legacy SB entries of the load never draw the series of `value`, which
    # have none
    _three_mc_years_with_load_sb(local_study_w_areas, [1, 1, 1], load_series)
    data = np.random.default_rng(0).random((8760, 8))
    _write_csv_series(folder / "series.csv", data)
    for area in AREAS:
        local_study_w_areas.get_areas()[area].set_misc_gen(pd.DataFrame(data))
    template = _template_with_load_and_other(value)

    with pytest.raises(ValueError, match=r"\['other'\]: define it in the user file"):
        _converter(local_study_w_areas, folder).apply_conversion_template(template)

    sb_file = folder.parent / "user.dat"
    sb_file.write_text(
        "\n".join(f"load_{a}_group, {y} = {y + 1}" for a in AREAS for y in range(3))
    )
    converter = _converter(local_study_w_areas, folder, sb_file)
    for component in converter.apply_conversion_template(template).components:
        load, other = component.parameters
        assert load.scenario_dependent == (load_series > 1)
        assert other.scenario_dependent


def test_gemspy_reads_the_external_columns_of_the_group(
    local_study_w_areas: Study, folder: Path
):
    _three_mc_years_with_load_sb(local_study_w_areas, [1, 1, 1])
    data = np.random.default_rng(0).random((8760, 3))
    _write_csv_series(folder / "series.csv", data)
    series = _external("series.csv")
    template = _template(
        [
            _parameter(series, True, True, id="several"),
            _parameter({**series, "column": 1}, True, True, id="single"),
        ],
        scenario_group="g",
    )
    sb_file = folder.parent / "user.dat"
    sb_file.write_text("g, 0 = 3\ng, 1 = 1\ng, 2 = 2")
    converter = _converter(local_study_w_areas, folder, sb_file)

    system, _ = converter.system_and_scenario_groups({"external": template})

    database = build_data_base(
        system,
        converter.output_folder / "input" / SERIES_FOLDER,
        ScenarioBuilder.load(sb_file),
    )
    hours, years = [0, 8759], [0, 1, 2]
    several = database.get_values("fr_external", "several", hours, years)
    assert several == pytest.approx(data[hours][:, [2, 0, 1]])
    single = database.get_values("fr_external", "single", hours, years)
    assert single == pytest.approx(data[hours][:, [1, 1, 1]])


def test_overwrite_keeps_external_data(local_study_w_areas: Study):
    folder = local_study_w_areas.path.parent / "converter_output" / "external"
    folder.mkdir(parents=True)
    (folder / "value.csv").write_text("s\n5\n")

    with pytest.raises(ValueError, match="cannot be overwritten"):
        _converter(local_study_w_areas, folder, overwrite=True)

    assert (folder / "value.csv").read_text() == "s\n5\n"


def test_max_of_external_series(local_study_w_areas: Study, folder: Path):
    # A maximum is a scalar, whatever the shape of the file: no group
    data = np.random.default_rng(0).random((8760, 3))
    _write_csv_series(folder / "series.csv", data)
    value = {**_external("series.csv"), "operation": {"type": "max"}}
    template = _template(
        [_parameter(value), _parameter(value, True, True, id="q")], scenario_group="g"
    )

    fragment = _converter(local_study_w_areas, folder).apply_conversion_template(
        template
    )

    for component in fragment.components:
        assert component.scenario_group is None
        assert [p.value for p in component.parameters] == pytest.approx(
            [data.max()] * 2
        )


def test_single_value_series_is_a_scalar(local_study_w_areas: Study, folder: Path):
    (folder / "value.csv").write_text("s\n5\n")
    template = _template([_parameter(_external("value.csv"))])

    # The folder can also be given as a str
    fragment = _converter(local_study_w_areas, str(folder)).apply_conversion_template(
        template
    )

    assert [c.parameters[0].value for c in fragment.components] == [5.0, 5.0]


def test_link_files_and_keys(local_study_w_links: Study, folder: Path):
    # One file per link, found with the link attributes, and a table keyed by
    # link id, whose "NA" and "None" are texts, not missing values
    (folder / "links.csv").write_text(
        "link,carrier\nat / fr,NA\nat / it,None\nfr / it,gas\n"
    )
    for i, link in enumerate(["at_fr", "at_it", "fr_it"]):
        (folder / f"{link}.csv").write_text(f"s\n{i}\n")
    file = "${link.area_from_id}_${link.area_to_id}.csv"
    carrier = {"id": "carrier", "value": _external("links.csv", "${link}", "carrier")}
    template = _template(
        [_parameter(_external(file))], [carrier], parameter_type="link"
    )

    fragment = _converter(local_study_w_links, folder).apply_conversion_template(
        template
    )

    assert {
        c.id: (c.parameters[0].value, c.properties[0].value)
        for c in fragment.components
    } == {
        "at_fr_external": (0.0, "NA"),
        "at_it_external": (1.0, "None"),
        "fr_it_external": (2.0, "gas"),
    }
    # The " / " of a link id would break the path
    with pytest.raises(ValueError, match="link.area_from_id"):
        _template([_parameter(_external("${link}.csv"))], parameter_type="link")


def test_table_cells(local_study_w_areas: Study, folder: Path):
    (folder / "table.csv").write_text(TABLE)
    cost = _external("table.csv", "${area}", "cost")
    # A scalar of the study: 0.5
    unsupplied = {"type": "area", "area": "${area}", "field": "energy_cost_unsupplied"}
    template = _template(
        [_parameter({**cost, "operation": {"multiply-by": unsupplied}})],
        [
            {"id": "carrier", "value": _external("table.csv", "${area}", "carrier")},
            {
                "id": "double_cost",
                "value": {**cost, "operation": {"multiply-by": 2}},
            },
        ],
    )

    fragment = _converter(local_study_w_areas, folder).apply_conversion_template(
        template
    )

    assert [
        (c.parameters[0].value, [p.value for p in c.properties])
        for c in fragment.components
    ] == [(5.0, ["electricity", "20.0"]), (10.0, ["gas", "40.0"])]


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


def test_operand_not_kept_between_components(local_study_w_areas: Study, folder: Path):
    # cost is a scalar in the first component and a series in the second, which
    # must not use the first one's
    (folder / "table.csv").write_text(TABLE)
    _write_csv_series(folder / "series.csv", np.arange(8760.0))
    series = _external("series.csv")
    [first] = _template(
        [_parameter(_external("table.csv", "${area}", "cost"), id="cost")]
    ).components
    template = _template(
        [
            _parameter(series, True, id="cost"),
            _parameter({**series, "operation": {"divide-by": "cost"}}, True),
        ]
    )
    first.id = "${area}_first"
    template.components.insert(0, first)

    with pytest.raises(ValueError, match="Missing value for key 'cost'"):
        _converter(local_study_w_areas, folder).apply_conversion_template(template)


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

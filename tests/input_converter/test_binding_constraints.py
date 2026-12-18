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
"""Binding constraints as template parameters, with their terms."""
import logging
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from antares.craft.model.binding_constraint import (
    BindingConstraintFrequency,
    BindingConstraintOperator,
    BindingConstraintProperties,
    ClusterData,
    ConstraintTerm,
    LinkData,
)
from antares.craft.model.study import Study
from antares.craft.model.thermal import ThermalClusterProperties
from gems_craft.model.parsing import parse_yaml_library
from gems_craft.model.resolve_library import resolve_library
from gems_craft.study.resolve_components import resolve_system

from antares_gems_converter.input_converter.src.converter import AntaresStudyConverter
from antares_gems_converter.input_converter.src.data_preprocessing.data_classes import (
    ConversionMode,
)
from antares_gems_converter.input_converter.src.data_preprocessing.preprocessing import (
    ModelConversionPreprocessor,
    binding_constraint_rhs,
)
from antares_gems_converter.input_converter.src.deletion import delete_legacy_objects
from antares_gems_converter.input_converter.src.logger import Logger
from antares_gems_converter.input_converter.src.parsing import (
    ConversionValue,
    ObjectKind,
)
from antares_gems_converter.input_converter.src.templates import (
    StudyObject,
    check_include_matches_study,
    study_objects,
)
from tests.input_converter.conftest import (
    LIB_PATHS,
    entry,
    load_conversion_template,
    make_template,
    with_entries,
)

GAZ_TERM = ConstraintTerm(data=ClusterData(area="fr", cluster="gaz"), weight=1)
AT_FR_TERM = ConstraintTerm(data=LinkData(area1="fr", area2="at"), weight=1)
# A twin of gaz, not connected: its weight gives the coefficient
TWIN_TERM = ConstraintTerm(
    data=ClusterData(area="y_twins", cluster="twin"), weight=-0.96
)
LEAP_HOURS = 8784


def _add_twin(study: Study) -> None:
    study.create_area("y_twins")
    study.get_areas()["y_twins"].create_thermal_cluster(
        "twin", ThermalClusterProperties(unit_count=1, nominal_capacity=2.0)
    )


BC = {
    "type": "binding_constraint",
    "placeholders": {"binding_constraint": "${binding_constraint}"},
}
THERMAL_LIST = {
    "type": "thermal",
    "placeholders": {"area": "${area}", "cluster": "${thermal}"},
}
LINK_LIST = {"type": "link", "placeholders": {"link": "${link}"}}
FR = entry("area", area="fr")
LESS = BindingConstraintProperties(operator=BindingConstraintOperator.LESS)


def _bc(*terms: dict) -> dict:
    """A binding_constraint parameter with `terms`."""
    return {**BC, "terms": list(terms)}


@pytest.mark.parametrize(
    "template_parameters, body, error",
    [
        (
            [{**LINK_LIST, "terms": [THERMAL_LIST]}],
            {},
            "only a binding_constraint parameter has terms",
        ),
        ([_bc()], {}, "terms must not be empty"),
        # `terms:` with its entries commented out
        ([{**BC, "terms": None}], {}, "terms must not be empty"),
        (
            [_bc({**THERMAL_LIST, "type": "renewable"})],
            {},
            "lists the terms of one of",
        ),
        ([_bc({**LINK_LIST, "terms": [LINK_LIST]})], {}, "without terms"),
        ([_bc(LINK_LIST, LINK_LIST)], {}, "several parameters declare"),
        (
            [_bc({**LINK_LIST, "include": [entry("thermal", area="fr", cluster="c")]})],
            {},
            "only area and link entries apply",
        ),
        # Declared by the other list, not by the one of the entry
        (
            [
                _bc(
                    THERMAL_LIST,
                    {**LINK_LIST, "include": [entry("area", area="${area}")]},
                )
            ],
            {},
            "unknown placeholder",
        ),
        (
            [_bc(THERMAL_LIST, LINK_LIST)],
            {"components": [{"id": "${thermal}_${link}", "parameters": []}]},
            "uses the terms of several parameters",
        ),
        ([_bc(THERMAL_LIST)], {"model": "lib.${thermal}"}, "are only allowed in"),
        (
            [{**BC, "exclude": [FR]}],
            {},
            "only binding_constraint entries apply",
        ),
        (
            [
                _bc(
                    {
                        **THERMAL_LIST,
                        "exclude": [
                            {
                                "type": "study",
                                "filter": {"unit_commitment_mode": "fast"},
                            }
                        ],
                    }
                )
            ],
            {},
            "only the template parameter excludes study entries",
        ),
    ],
)
def test_invalid_binding_constraint_template(
    template_parameters: list[dict], body: dict, error: str
):
    with pytest.raises(ValueError, match=error):
        make_template(template_parameters, **body)


def test_binding_constraints_selected(local_study_w_thermal: Study):
    study = local_study_w_thermal
    study.create_binding_constraint(name="bc", terms=[GAZ_TERM], properties=LESS)
    study.create_binding_constraint(
        name="bc_off",
        terms=[GAZ_TERM],
        properties=replace(LESS, enabled=False),
    )
    study.create_binding_constraint(
        name="bc_excluded", terms=[GAZ_TERM], properties=LESS
    )
    template = with_entries(
        load_conversion_template("generation_constraint_hourly_less"),
        exclude=[entry("binding_constraint", binding_constraint_id="bc_excluded")],
    )

    objects = study_objects(template, study, study.get_areas(), logging.getLogger())

    assert [o.binding_constraint for o in objects] == ["bc"]


@pytest.mark.parametrize(
    "model",
    [
        "generation_constraint_hourly_less",
        "generation_constraint_hourly_greater",
        "generation_constraint_daily_less",
        "generation_constraint_weekly_less",
        "generation_constraint_weekly_greater",
    ],
)
def test_generation_constraint_templates(local_study_w_thermal: Study, model: str):
    # Each keeps the constraints of its time step and operator
    study = local_study_w_thermal
    for time_step in BindingConstraintFrequency:
        for operator in BindingConstraintOperator:
            study.create_binding_constraint(
                name=f"{time_step.value}_{operator.value}",
                terms=[GAZ_TERM],
                properties=BindingConstraintProperties(
                    time_step=time_step, operator=operator
                ),
            )

    objects = study_objects(
        load_conversion_template(model), study, study.get_areas(), logging.getLogger()
    )

    assert [o.binding_constraint for o in objects] == [
        model.removeprefix("generation_constraint_")
    ]


GAZ = StudyObject(ObjectKind.THERMAL, area="fr", cluster="gaz")
AT_FR = StudyObject(ObjectKind.LINK, link="at / fr", area_from_id="at", area_to_id="fr")


@pytest.mark.parametrize(
    "term, lists, expected",
    [
        # Weights and offsets are not checked
        (
            ConstraintTerm(
                data=ClusterData(area="fr", cluster="gaz"), weight=2, offset=1
            ),
            [THERMAL_LIST],
            ((GAZ,),),
        ),
        # Skipped: weight 0, not kept by include
        (
            ConstraintTerm(data=ClusterData(area="fr", cluster="gaz"), weight=0),
            [THERMAL_LIST],
            ((),),
        ),
        (TWIN_TERM, [{**THERMAL_LIST, "include": [FR]}], ((),)),
    ],
)
def test_terms(
    local_study_w_thermal: Study,
    term: ConstraintTerm,
    lists: list[dict],
    expected: tuple,
):
    study = local_study_w_thermal
    _add_twin(study)
    study.create_binding_constraint(name="bc", terms=[term])

    [obj] = study_objects(
        make_template([_bc(*lists)]), study, study.get_areas(), logging.getLogger()
    )

    assert obj.term_lists == expected


def test_terms_of_several_constraints(local_study_w_thermal: Study):
    study = local_study_w_thermal
    study.create_binding_constraint(name="bc1", terms=[GAZ_TERM])
    study.create_binding_constraint(name="bc2", terms=[GAZ_TERM, AT_FR_TERM])

    # Two lists of the same type, with their own placeholders
    gaz_list = {
        "type": "thermal",
        "placeholders": {"cluster": "${gaz}"},
        "include": [entry("thermal", cluster="g*")],
    }

    objects = study_objects(
        make_template([_bc(THERMAL_LIST, LINK_LIST, gaz_list)]),
        study,
        study.get_areas(),
        logging.getLogger(),
    )

    assert [(o.binding_constraint, o.term_lists) for o in objects] == [
        ("bc1", ((GAZ,), (), (GAZ,))),
        ("bc2", ((GAZ,), (AT_FR,), (GAZ,))),
    ]


@pytest.mark.parametrize("parameter", [BC, _bc(THERMAL_LIST)])
def test_inactive_terms(
    local_study_w_thermal: Study, parameter: dict, caplog: pytest.LogCaptureFixture
):
    # Antares ignores the terms on disabled or must-run clusters, and the
    # constraints left without term
    study = local_study_w_thermal
    fr = study.get_areas()["fr"]
    fr.create_thermal_cluster("off", ThermalClusterProperties(enabled=False))
    fr.create_thermal_cluster("must_run", ThermalClusterProperties(must_run=True))
    inactive = [
        ConstraintTerm(data=ClusterData(area="fr", cluster=cluster), weight=1)
        for cluster in ("off", "must_run")
    ]
    study.create_binding_constraint(name="bc", terms=[GAZ_TERM, *inactive])
    study.create_binding_constraint(name="bc_link", terms=[AT_FR_TERM, *inactive])
    study.create_binding_constraint(name="bc_inactive", terms=inactive)
    study.create_binding_constraint(name="bc_empty")

    objects = study_objects(
        make_template([parameter]), study, study.get_areas(), logging.getLogger()
    )

    has_terms = "terms" in parameter
    assert [(o.binding_constraint, o.term_lists) for o in objects] == [
        ("bc", ((GAZ,),) if has_terms else ()),
        ("bc_link", ((),) if has_terms else ()),
    ]
    for skipped in ("bc_inactive", "bc_empty"):
        assert f"'{skipped}' has no active term" in caplog.text


def test_instantiate_repeats_term_items():
    units = {
        "type": "thermal",
        "placeholders": {"area": "${unit_area}", "cluster": "${unit}"},
    }
    lines = {"type": "link", "placeholders": {"link": "${line}"}}
    template = make_template(
        [_bc(units, lines)],
        components=[
            {"id": "${binding_constraint}", "parameters": []},
            {"id": "${unit_area}_${unit}_copy", "parameters": []},
        ],
        connections=[
            {
                "component1": "${line.area_from_id}_node",
                "port1": "out",
                "component2": "${binding_constraint}",
                "port2": "flow",
            }
        ],
        **{
            "area-connections": [
                {
                    "component": "${unit_area}_thermal_${unit}",
                    "port": "p",
                    "area": "${unit_area}",
                }
            ]
        },
    )
    it_coal = StudyObject(ObjectKind.THERMAL, area="it", cluster="coal")

    constraint = StudyObject(
        ObjectKind.BINDING_CONSTRAINT,
        binding_constraint="bc",
        term_lists=((GAZ, it_coal), (AT_FR,)),
    )

    instance = template.instantiate(
        constraint.substitutions(template.parameter),
        constraint.term_substitutions(template.term_parameters),
    )

    assert [c.id for c in instance.components] == ["bc", "fr_gaz_copy", "it_coal_copy"]
    assert [(c.component1, c.component2) for c in instance.connections] == [
        ("at_node", "bc")
    ]
    assert [(c.component, c.area) for c in instance.area_connections] == [
        ("fr_thermal_gaz", "fr"),
        ("it_thermal_coal", "it"),
    ]
    with pytest.raises(ValueError, match="2 term lists expected, got 0"):
        template.instantiate({"${binding_constraint}": "bc"})


def test_term_include_must_match_the_study(local_study_w_thermal: Study):
    study = local_study_w_thermal
    template = make_template(
        [_bc({**THERMAL_LIST, "include": [entry("area", area="frr")]})]
    )
    with pytest.raises(ValueError, match=r"'frr'}\] match no thermal"):
        check_include_matches_study(
            template, study, study.get_areas(), logging.getLogger()
        )


@pytest.mark.parametrize(
    "operator, matrix, expected",
    [
        # {field: value}, None: a ValueError
        (
            BindingConstraintOperator.LESS,
            "less",
            {"rhs": 5.0, "rhs_less": 5.0, "rhs_greater": None},
        ),
        (
            BindingConstraintOperator.GREATER,
            "greater",
            {"rhs": 5.0, "rhs_less": None, "rhs_greater": 5.0},
        ),
        (
            BindingConstraintOperator.EQUAL,
            "equal",
            {"rhs": 5.0, "rhs_less": 5.0, "rhs_greater": 5.0},
        ),
        (
            BindingConstraintOperator.BOTH,
            "less",
            {"rhs": None, "rhs_less": 5.0, "rhs_greater": 0.0},
        ),
    ],
)
def test_rhs_by_operator(
    local_study_w_thermal: Study,
    operator: BindingConstraintOperator,
    matrix: str,
    expected: dict[str, Optional[float]],
):
    # The matrices not given are empty: a right-hand side of 0, the Antares default
    constraint = local_study_w_thermal.create_binding_constraint(
        name="bc",
        terms=[GAZ_TERM],
        properties=BindingConstraintProperties(operator=operator),
        **{f"{matrix}_term_matrix": pd.DataFrame(5.0 * np.ones((LEAP_HOURS, 1)))},
    )
    for field, value in expected.items():
        if value is None:
            with pytest.raises(ValueError, match=f"no {field} for operator"):
                binding_constraint_rhs(constraint, field)
            continue
        assert (binding_constraint_rhs(constraint, field) == value).all().all(), field


def test_hourly_rhs(local_study_w_thermal: Study):
    # A constant right-hand side whose last day, read in leap years only, is 0
    matrix = pd.DataFrame(5.0 * np.ones((LEAP_HOURS, 1)))
    matrix.iloc[8760:] = 0
    constraint = local_study_w_thermal.create_binding_constraint(
        name="bc", terms=[GAZ_TERM], properties=LESS, less_term_matrix=matrix
    )
    rhs = binding_constraint_rhs(constraint, "rhs")
    assert rhs.shape == (8760, 1) and (rhs == 5).all().all()


@pytest.mark.parametrize(
    "time_step", [BindingConstraintFrequency.DAILY, BindingConstraintFrequency.WEEKLY]
)
def test_rhs_by_time_step(
    local_study_w_thermal: Study, time_step: BindingConstraintFrequency
):
    constraint = local_study_w_thermal.create_binding_constraint(
        name="bc",
        terms=[GAZ_TERM],
        properties=replace(LESS, time_step=time_step),
        less_term_matrix=pd.DataFrame(np.arange(366.0).reshape(-1, 1)),
    )
    rhs = binding_constraint_rhs(constraint, "rhs")

    # One row per day: its value / 24 at each of its hours
    assert rhs.shape == (8760, 1)
    assert rhs.iloc[24:48, 0].tolist() == [1 / 24] * 24
    assert rhs.iloc[:168, 0].sum() == pytest.approx(sum(range(7)))


def _bc_value(field: str, operation: Optional[dict] = None) -> ConversionValue:
    """The value of `field` of the binding constraint bc."""
    return ConversionValue.model_validate(
        {
            "object-properties": {
                "type": "binding_constraint",
                "binding-constraint-id": "bc",
                "field": field,
            },
            **({"operation": operation} if operation else {}),
        }
    )


def test_unknown_term_field(local_study_w_thermal: Study, tmp_path: Path):
    local_study_w_thermal.create_binding_constraint(name="bc", terms=[GAZ_TERM])
    preprocessor = ModelConversionPreprocessor(
        local_study_w_thermal, ConversionMode.HYBRID, tmp_path
    )
    # A ValueError, not a KeyError that the converter would only log
    with pytest.raises(ValueError, match=r"'fr.gas' is neither .* \['fr.gaz'\]"):
        preprocessor.calculate_binding_constraint_data_values(_bc_value("fr.gas"))


def test_term_weight_operands(local_study_w_thermal: Study, tmp_path: Path):
    study = local_study_w_thermal
    study.create_binding_constraint(
        name="bc",
        terms=[ConstraintTerm(data=ClusterData(area="fr", cluster="gaz"), weight=3)],
    )
    preprocessor = ModelConversionPreprocessor(study, ConversionMode.HYBRID, tmp_path)
    capacity = {"type": "thermal", "area": "fr", "cluster": "gaz"}
    # A weight can be an operand of another parameter, and take one
    assert preprocessor.convert_param_value("weight", _bc_value("fr.gaz"), "bc") == 3
    assert preprocessor.convert_param_value(
        "per_capacity",
        _bc_value(
            "fr.gaz",
            {"divide-by": [{**capacity, "field": "nominal_capacity"}, "weight"]},
        ),
        "bc",
    ) == pytest.approx(3 / 2 / 3)


def test_hybrid_conversion(local_study_w_thermal: Study):
    study = local_study_w_thermal
    study.create_binding_constraint(
        name="bc",
        terms=[GAZ_TERM],
        properties=replace(LESS, group="g"),
        less_term_matrix=pd.DataFrame(np.arange(2.0 * LEAP_HOURS).reshape(-1, 2)),
    )
    sb = study.get_scenario_builder()
    sb.binding_constraint.get_group("g").set_new_scenario([2])
    study.set_scenario_builder(sb)
    converter = AntaresStudyConverter(
        # A path: given a Study, antares-craft deletes in the source files
        study_input=study.path,
        logger=Logger(__name__, study.path),
        mode="hybrid",
        lib_paths=LIB_PATHS,
        models_to_convert=["thermal_accurate", "generation_constraint_hourly_less"],
        output_path=study.path.parent / "converter_output",
    )

    system, groups = converter.system_and_scenario_groups(converter.check_templates())

    constraint = next(c for c in system.components if c.id == "bc")
    assert constraint.model == "andromede-v1-models.generation_constraint_hourly_less"
    parameters = {p.id: p for p in constraint.parameters}
    assert parameters["availability_coefficient"].value == pytest.approx(0)
    rhs = parameters["right_hand_side"]
    assert rhs.value == "right_hand_side_bc"
    assert rhs.time_dependent and rhs.scenario_dependent
    series = (
        converter.output_folder / "input" / "data-series" / "right_hand_side_bc.tsv"
    )
    assert pd.read_csv(series, sep="\t", header=None).shape == (8760, 2)
    assert groups["binding_constraint_bc_group"] == {0: 2}
    assert {
        (c.component1, c.port1, c.port2)
        for c in system.connections
        if c.component2 == "bc"
    } == {
        ("fr_thermal_gaz", "generation_constraint_port", "generation_constraint_port")
    }
    # GemsPy resolves the components against their models and the connections
    # against their ports
    schemas = []
    for lib in LIB_PATHS:
        with open(lib) as file:
            schemas.append(parse_yaml_library(file))
    resolve_system(system, resolve_library(schemas))
    sb_file = converter.study.path / "settings" / "scenariobuilder.dat"
    assert "bc,g," in sb_file.read_text()
    # The constraint is deleted before the cluster it references
    delete_legacy_objects(
        converter.study, converter.areas, converter.legacy_objects, converter.logger
    )
    assert not converter.study.get_binding_constraints()
    assert "gaz" not in converter.study.get_areas()["fr"].get_thermals()
    # antares-craft clears the scenario builder entries of the group deleted
    assert "bc,g," not in sb_file.read_text()

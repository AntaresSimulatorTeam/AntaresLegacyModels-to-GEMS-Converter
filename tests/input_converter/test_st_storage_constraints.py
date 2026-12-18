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
"""Additional constraints of the short-term storages."""
import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from antares.craft.model.settings.general import GeneralParametersUpdate
from antares.craft.model.settings.study_settings import StudySettingsUpdate
from antares.craft.model.st_storage import (
    AdditionalConstraintOperator,
    AdditionalConstraintVariable,
    Occurrence,
    STStorageAdditionalConstraint,
    STStorageProperties,
)
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.converter import AntaresStudyConverter
from antares_gems_converter.input_converter.src.templates import study_objects
from tests.input_converter.conftest import LIB_PATHS, entry, make_template

STORAGE_ID = "fr_short_term_storage_battery"
NETTING_LESS = STStorageAdditionalConstraint(
    name="netting",
    variable=AdditionalConstraintVariable.NETTING,
    operator=AdditionalConstraintOperator.LESS,
    occurrences=[Occurrence([1, 2, 168]), Occurrence([24])],
)
INJECTION_GREATER = STStorageAdditionalConstraint(
    name="injection",
    variable=AdditionalConstraintVariable.INJECTION,
    operator=AdditionalConstraintOperator.GREATER,
    occurrences=[Occurrence([5])],
)
WITHDRAWAL_EQUAL = STStorageAdditionalConstraint(
    name="withdrawal",
    variable=AdditionalConstraintVariable.WITHDRAWAL,
    operator=AdditionalConstraintOperator.EQUAL,
    occurrences=[Occurrence([6])],
)


@pytest.fixture
def study_w_constraints(local_study_w_areas: Study) -> Study:
    """A storage with an enabled constraint per variable and a disabled one."""
    storage = local_study_w_areas.get_areas()["fr"].create_st_storage(
        "battery", STStorageProperties(efficiency=0.8, efficiency_withdrawal=0.9)
    )
    disabled = replace(NETTING_LESS, name="disabled", enabled=False)
    storage.create_constraints(
        [NETTING_LESS, INJECTION_GREATER, WITHDRAWAL_EQUAL, disabled]
    )
    # Two series, the second one drawn
    rhs = pd.DataFrame(np.arange(2.0 * 8760).reshape(-1, 2))
    storage.set_constraint_term("netting", rhs)
    sb = local_study_w_areas.get_scenario_builder()
    sb.storage_constraints.get_constraint("fr", "battery", "netting").set_new_scenario(
        [2]
    )
    local_study_w_areas.set_scenario_builder(sb)
    return local_study_w_areas


def _converter(study: Study, mode: str, models: list[str]) -> AntaresStudyConverter:
    return AntaresStudyConverter(
        study_input=study.path,
        logger=logging.getLogger(__name__),
        mode=mode,
        lib_paths=LIB_PATHS,
        models_to_convert=models,
        output_path=study.path.parent / "converter_output",
    )


def test_hybrid_conversion(study_w_constraints: Study):
    converter = _converter(
        study_w_constraints, "hybrid", ["st_storage", "st_storage_constraint_*"]
    )
    system, groups = converter.system_and_scenario_groups(converter.check_templates())

    # One component per occurrence, none for the disabled constraint
    constraints = {
        c.id.removeprefix(f"{STORAGE_ID}_constraint_"): c
        for c in system.components
        if c.id != STORAGE_ID
    }
    model = "antares_legacy_models.short_term_storage_constraint"
    assert {id_: c.model for id_, c in constraints.items()} == {
        "netting_0": f"{model}_less",
        "netting_1": f"{model}_less",
        "injection_0": f"{model}_greater",
        "withdrawal_0": f"{model}_equal",
    }
    assert {(c.component1, c.port1, c.port2) for c in system.connections} == {
        (STORAGE_ID, "storage_port", "storage_port")
    }
    assert {c.component2 for c in system.connections} == {
        c.id for c in constraints.values()
    }

    parameters = {
        id_: {p.id: p for p in c.parameters} for id_, c in constraints.items()
    }
    weights = {
        id_: (p["injection_weight"].value, p["withdrawal_weight"].value)
        for id_, p in parameters.items()
    }
    assert weights == {
        "netting_0": (0.8, -0.9),
        "netting_1": (0.8, -0.9),
        "injection_0": (1, 0),
        "withdrawal_0": (0, 1),
    }
    assert parameters["netting_0"]["hourly_bound"].scenario_dependent
    # One group per constraint, shared by its occurrences
    assert groups == {"st_storage_constraint_fr_battery_netting_group": {0: 2}}
    # No right-hand side file: 0, as in Antares
    assert parameters["injection_0"]["hourly_bound"].value == 0

    converter.process_all()
    assert not converter.study.get_areas()["fr"].get_st_storages()


def test_mccormick_storage_keeps_its_constraints(study_w_constraints: Study):
    # Same component id as st_storage: the constraint templates connect to it
    converter = _converter(
        study_w_constraints,
        "hybrid",
        ["st_storage_mccormick", "st_storage_constraint_*"],
    )
    system, _ = converter.system_and_scenario_groups(converter.check_templates())

    storage = next(c for c in system.components if c.id == STORAGE_ID)
    assert storage.model == "andromede-v1-models.short_term_storage_mccormick"
    parameters = {p.id: p.value for p in storage.parameters}
    # No legacy counterpart: the legacy behaviour
    for parameter in ("hurdle_cost", "is_mccormick_cut", "withdrawal_at_max_injection"):
        assert parameters[parameter] == 0
    assert len(system.connections) == 4
    assert {(c.component1, c.port1) for c in system.connections} == {
        (STORAGE_ID, "storage_port")
    }


@pytest.mark.parametrize(
    "mode, simulation_start, first_hour",
    # The weeks start on the first simulated day, in both modes
    [("hybrid", 1, 0), ("full", 10, 48)],
)
def test_hour_mask(
    study_w_constraints: Study, mode: str, simulation_start: int, first_hour: int
):
    study_w_constraints.update_settings(
        StudySettingsUpdate(
            general_parameters=GeneralParametersUpdate(
                simulation_start=simulation_start
            )
        )
    )
    converter = _converter(
        study_w_constraints, mode, ["area", "st_storage", "st_storage_constraint_*"]
    )
    converter.process_all()

    series = converter.output_folder / "input" / "data-series"
    # The hours of each occurrence of the constraint
    for index, hours in enumerate([[1, 2, 168], [24]]):
        file = f"is_hour_constrained_{STORAGE_ID}_constraint_netting_{index}.tsv"
        mask = pd.read_csv(series / file, sep="\t", header=None)[0].to_numpy()
        assert len(mask) == 8760
        week = mask[first_hour : first_hour + 168]
        assert list(np.flatnonzero(week) + 1) == hours
        assert (mask[168:] == mask[:-168]).all()


def test_exclude_matches_every_occurrence(study_w_constraints: Study):
    template = make_template(
        [
            {
                "type": "st_storage_constraint",
                "placeholders": {"storage_constraint": "${constraint}"},
                "exclude": [entry("st_storage_constraint", storage_constraint="net*")],
            }
        ]
    )
    objects = study_objects(
        template,
        study_w_constraints,
        study_w_constraints.get_areas(),
        logging.getLogger(__name__),
    )
    ids = {obj.storage_constraint for obj in objects}
    assert ids == {"injection_0", "withdrawal_0"}


def test_storage_converted_without_its_constraints(study_w_constraints: Study):
    # The check does not depend on the mode
    converter = _converter(
        study_w_constraints,
        "hybrid",
        ["st_storage", "st_storage_constraint_[!g]*"],  # not greater
    )
    with pytest.raises(ValueError, match=r"\['fr / battery / injection'\]"):
        converter.process_all()

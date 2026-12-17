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
import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import pytest
from antares.craft.model.area import AreaProperties
from antares.craft.model.hydro import HydroProperties
from antares.craft.model.renewable import (
    RenewableClusterProperties,
    TimeSeriesInterpretation,
)
from antares.craft.model.settings.general import GeneralParametersUpdate
from antares.craft.model.settings.study_settings import StudySettingsUpdate
from antares.craft.model.study import Study, create_study_local
from antares.craft.model.thermal import ThermalClusterProperties

from antares_gems_converter.input_converter.src.converter import AntaresStudyConverter
from antares_gems_converter.input_converter.src.logger import Logger
from antares_gems_converter.input_converter.src.parsing import ConversionTemplate
from tests.input_converter.conftest import (
    create_dataframe_from_constant,
    load_conversion_template,
)

LIB_PATHS = [
    "src/antares_gems_converter/libs/antares_historic/antares_legacy_models.yml",
    "src/antares_gems_converter/libs/reference_models/andromede_v1_models.yml",
]


def several_series(
    study: Study, areas: Sequence[str] = ("fr",), links: Sequence[str] = ()
) -> Study:
    """Give 4 series to the legacy objects of `areas` and to `links`, so that
    their scenario group comes from the legacy SB: with a single series, the
    parameters are scenario-independent whatever the entries."""
    n = 4
    hourly = pd.DataFrame(np.ones((8760, n)) * np.arange(1, n + 1))
    daily = pd.DataFrame(np.ones((365, n)) * np.arange(1, n + 1))
    for area_id in areas:
        area = study.get_areas()[area_id]
        area.set_wind(hourly)
        area.set_solar(hourly)
        area.set_load(hourly)
        area.hydro.set_ror_series(hourly)
        area.hydro.set_mod_series(daily)
        for thermal in area.get_thermals().values():
            thermal.set_series(hourly)
        for renewable in area.get_renewables().values():
            renewable.set_series(hourly)
        for storage in area.get_st_storages().values():
            storage.set_storage_inflows(hourly)
    for link_id in links:
        link = study.get_links()[link_id]
        link.set_capacity_direct(hourly)
        link.set_capacity_indirect(hourly)
    return study


class TestConverterScenarioBuilder:
    def _init_converter_from_study(
        self,
        local_study: Study,
        model_list: list,
        mode: str = "full",
    ) -> AntaresStudyConverter:
        logger = Logger(__name__, local_study.path)
        return AntaresStudyConverter(
            study_input=local_study,
            logger=logger,
            mode=mode,
            lib_paths=LIB_PATHS,
            models_to_convert=model_list,
            output_path=local_study.path.parent
            / "converter_output"
            / local_study.path.name,
        )

    # -------------------------------------------------------------------------
    # Case 2 — legacy SB full: scenario_group set on components, SB file generated
    # -------------------------------------------------------------------------

    def test_full_legacy_wind_and_thermal_sb(self, fr_wind: Study):
        several_series(fr_wind)
        sb = fr_wind.get_scenario_builder()
        sb.wind.get_area("fr").set_new_scenario([2])
        sb.thermal.get_cluster("fr", "gaz").set_new_scenario([3])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["area", "wind", "thermal"]
        )
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()

        wind_components = [c for c in system.components if "wind" in c.id]
        assert wind_components, "Expected at least one wind component"
        assert all(
            c.scenario_group == "wind_fr_group" for c in wind_components
        ), "Wind components must carry scenario_group='wind_fr_group'"

        thermal_components = [c for c in system.components if "gaz" in c.id]
        assert thermal_components, "Expected at least one thermal component"
        assert all(
            c.scenario_group == "thermal_fr_gaz_group" for c in thermal_components
        ), "Thermal components must carry scenario_group='thermal_fr_gaz_group'"

        sb_files = list(converter.output_folder.glob("**/modeler-scenariobuilder.dat"))
        assert sb_files, "modeler-scenariobuilder.dat must be generated"

        content = sb_files[0].read_text()
        assert (
            "wind_fr_group, 0 = 2" in content
        ), f"Expected 'wind_fr_group, 0 = 2' in generated SB file, got:\n{content}"
        assert (
            "thermal_fr_gaz_group, 0 = 3" in content
        ), f"Expected 'thermal_fr_gaz_group, 0 = 3' in generated SB file, got:\n{content}"

    # -------------------------------------------------------------------------
    # Case 2b — legacy SB with years drawn at random by Antares (partially
    # filled, or empty with several series): the conversion fails
    # -------------------------------------------------------------------------

    def test_random_legacy_sb_raises(self, fr_wind: Study):
        # The wiring only: test_year_ts_raises_on_random_draws covers the cases
        fr_wind.update_settings(
            StudySettingsUpdate(general_parameters=GeneralParametersUpdate(nb_years=3))
        )
        gaz = fr_wind.get_areas()["fr"].get_thermals()["gaz"]
        gaz.set_series(pd.DataFrame(np.ones((8760, 2))))
        sb = fr_wind.get_scenario_builder()
        sb.thermal.get_cluster("fr", "gaz").set_new_scenario([2, None, 3])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(fr_wind, model_list=["thermal"])
        with pytest.raises(ValueError, match=r"thermal fr / gaz.*MC years \[1\]"):
            converter.system_and_scenario_groups(converter.check_templates())

    @pytest.mark.parametrize("scenario", [[2, None, 3], [None] * 3, [1, 1, 1]])
    def test_single_series_is_scenario_independent(self, fr_wind: Study, scenario):
        # A single series: no draw, whatever the legacy SB entries
        fr_wind.update_settings(
            StudySettingsUpdate(general_parameters=GeneralParametersUpdate(nb_years=3))
        )
        # Not constant: a constant series would be a scalar anyway
        gaz = fr_wind.get_areas()["fr"].get_thermals()["gaz"]
        gaz.set_series(pd.DataFrame(np.arange(8760.0)))
        sb = fr_wind.get_scenario_builder()
        sb.thermal.get_cluster("fr", "gaz").set_new_scenario(scenario)
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(fr_wind, model_list=["thermal"])
        system, groups = converter.system_and_scenario_groups(
            converter.check_templates()
        )
        assert groups == {}
        gaz_components = [c for c in system.components if "gaz" in c.id]
        assert gaz_components
        assert all(c.scenario_group is None for c in gaz_components)
        parameters = {p.id: p for c in gaz_components for p in c.parameters}
        # Its series is written as a time series, scenario-independent
        assert parameters["cluster_max_generation"].time_dependent
        assert not any(p.scenario_dependent for p in parameters.values())

    def test_production_factor_with_several_series(self, fr_wind: Study):
        # Every series is scaled, and the group comes from the legacy SB
        fr_wind.update_settings(
            StudySettingsUpdate(general_parameters=GeneralParametersUpdate(nb_years=3))
        )
        pv = fr_wind.get_areas()["fr"].create_renewable_cluster(
            "pv",
            RenewableClusterProperties(
                unit_count=3,
                nominal_capacity=150.0,
                ts_interpretation=TimeSeriesInterpretation.PRODUCTION_FACTOR,
            ),
        )
        factors = np.linspace([0.0, 0.5], [1.0, 0.8], 8760)
        pv.set_series(pd.DataFrame(factors))
        sb = fr_wind.get_scenario_builder()
        sb.renewable.get_cluster("fr", "pv").set_new_scenario([2, 1, 2])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["renewable_production_factor"]
        )
        system, groups = converter.system_and_scenario_groups(
            converter.check_templates()
        )

        [component] = [c for c in system.components if c.id == "fr_renewable_pv"]
        assert component.scenario_group == "renewable_fr_pv_group"
        assert groups == {"renewable_fr_pv_group": {0: 2, 1: 1, 2: 2}}
        [power] = [p for p in component.parameters if p.id == "available_power"]
        assert power.time_dependent and power.scenario_dependent
        series_folder = converter.output_folder / "input" / "data-series"
        written = pd.read_csv(
            series_folder / f"{power.value}.tsv", sep="\t", header=None
        )
        assert written.to_numpy() == pytest.approx(450.0 * factors)

    # -------------------------------------------------------------------------
    # Case 3 — hybrid mode: legacy SB cleared for converted areas, modeler SB
    # still generated for the GEMS system
    # -------------------------------------------------------------------------

    def test_hybrid_legacy_sb_cleared_after_conversion(self, fr_wind: Study):
        sb = fr_wind.get_scenario_builder()
        sb.wind.get_area("fr").set_new_scenario([2])
        sb.thermal.get_cluster("fr", "gaz").set_new_scenario([3])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["wind", "thermal"], mode="hybrid"
        )
        converter.process_all()

        hybrid_sb = converter.study.get_scenario_builder()
        fr_scenario = hybrid_sb.wind.get_area("fr").get_scenario()
        assert all(
            ts is None for ts in fr_scenario
        ), "Legacy SB wind entries for 'fr' must be cleared after hybrid conversion"

        assert (
            "gaz" not in converter.study.get_areas()["fr"].get_thermals()
        ), "Thermal cluster 'gaz' must be deleted from the study after hybrid conversion"

    def test_hybrid__sb_file_generated(self, fr_wind: Study):
        several_series(fr_wind)
        sb = fr_wind.get_scenario_builder()
        sb.wind.get_area("fr").set_new_scenario([2])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["wind"], mode="hybrid"
        )
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()

        sb_files = list(converter.output_folder.glob("**/modeler-scenariobuilder.dat"))
        assert (
            sb_files
        ), "modeler-scenariobuilder.dat must still be generated in hybrid mode"
        content = sb_files[0].read_text()
        assert (
            "wind_fr_group, 0 = 2" in content
        ), f"Expected 'wind_fr_group, 0 = 2' in generated SB file, got:\n{content}"

        wind_components = [c for c in system.components if "wind" in c.id]
        assert wind_components, "Expected at least one wind component in hybrid mode"
        assert all(
            c.scenario_group == "wind_fr_group" for c in wind_components
        ), "Wind components must carry scenario_group in hybrid mode when legacy SB has entries"

    # -------------------------------------------------------------------------
    # Case 4 — partial hybrid conversion: non-converted SB entries are preserved
    # -------------------------------------------------------------------------

    def test_hybrid_non_converted_sb_entries_preserved(self, fr_wind: Study):
        """Converting only wind in hybrid mode must clear wind SB entries but leave
        thermal SB entries and the thermal cluster intact in the legacy study."""
        sb = fr_wind.get_scenario_builder()
        sb.wind.get_area("fr").set_new_scenario([2])
        sb.thermal.get_cluster("fr", "gaz").set_new_scenario([3])
        fr_wind.set_scenario_builder(sb)

        # Convert only wind — thermal is intentionally left in the legacy study
        converter = self._init_converter_from_study(
            fr_wind, model_list=["wind"], mode="hybrid"
        )
        converter.process_all()

        hybrid_sb = converter.study.get_scenario_builder()

        # Wind SB entries must be cleared (the wind component was converted to GEMS)
        fr_wind_scenario = hybrid_sb.wind.get_area("fr").get_scenario()
        assert all(
            ts is None for ts in fr_wind_scenario
        ), "Legacy SB wind entries for 'fr' must be cleared after hybrid conversion"

        # Thermal SB entries must be preserved (thermal was not converted)
        fr_thermal_scenario = hybrid_sb.thermal.get_cluster("fr", "gaz").get_scenario()
        assert (
            fr_thermal_scenario[0] == 3
        ), "Legacy SB thermal entries for 'gaz' must be preserved when thermal was not converted"

        # The thermal cluster itself must also remain in the legacy study
        assert (
            "gaz" in converter.study.get_areas()["fr"].get_thermals()
        ), "Thermal cluster 'gaz' must remain in the study when thermal was not converted"

    # -------------------------------------------------------------------------
    # Case 5 — link SB: NTC entries produce a scenario group per link
    # -------------------------------------------------------------------------

    def test_full_legacy_link_sb(self, fr_wind: Study):
        several_series(fr_wind, areas=(), links=["at / fr"])
        sb = fr_wind.get_scenario_builder()
        # Link IDs are sorted alphabetically: create_link(fr, at) → "at / fr"
        sb.link.get_link("at / fr").set_new_scenario([5])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["area", "link"]
        )
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()

        link_components = [c for c in system.components if "at_fr" in c.id]
        assert link_components, "Expected at least one at/fr link component"
        assert all(
            c.scenario_group == "at_fr_ntc_group" for c in link_components
        ), "Link components must carry scenario_group='at_fr_ntc_group'"

        other_link_components = [
            c for c in system.components if "at_it" in c.id or "fr_it" in c.id
        ]
        assert all(
            c.scenario_group is None for c in other_link_components
        ), "Links without SB entries must have scenario_group=None"

        sb_files = list(converter.output_folder.glob("**/modeler-scenariobuilder.dat"))
        assert sb_files, "modeler-scenariobuilder.dat must be generated"
        content = sb_files[0].read_text()
        assert (
            "at_fr_ntc_group, 0 = 5" in content
        ), f"Expected 'at_fr_ntc_group, 0 = 5' in generated SB file, got:\n{content}"

    # -------------------------------------------------------------------------
    # Case 5b â€” short-term storage inflows SB: scenario group per storage
    # -------------------------------------------------------------------------

    def test_full_legacy_st_storage_inflows_sb(self, fr_wind: Study):
        several_series(fr_wind)
        sb = fr_wind.get_scenario_builder()
        sb.storage_inflows.get_storage("fr", "storage_1").set_new_scenario([2])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["area", "st_storage"]
        )
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()

        sts_components = [c for c in system.components if "storage_1" in c.id]
        assert sts_components, "Expected the storage_1 component"
        assert all(
            c.scenario_group == "st_storage_fr_storage_1_group" for c in sts_components
        )

        sb_files = list(converter.output_folder.glob("**/modeler-scenariobuilder.dat"))
        assert sb_files, "modeler-scenariobuilder.dat must be generated"
        content = sb_files[0].read_text()
        assert "st_storage_fr_storage_1_group, 0 = 2" in content, content

    def test_hybrid_st_storage_inflows_sb(self, fr_wind: Study):
        several_series(fr_wind)
        sb = fr_wind.get_scenario_builder()
        sb.storage_inflows.get_storage("fr", "storage_1").set_new_scenario([2])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["st_storage"], mode="hybrid"
        )
        converter.process_all()

        assert "storage_1" not in converter.study.get_areas()["fr"].get_st_storages()
        content = next(
            converter.output_folder.glob("**/modeler-scenariobuilder.dat")
        ).read_text()
        assert "st_storage_fr_storage_1_group, 0 = 2" in content, content

    # -------------------------------------------------------------------------
    # Case 6 — hydro inflows SB: entries produce a scenario group for hydro
    # -------------------------------------------------------------------------

    def test_full_legacy_hydro_sb(self, fr_wind: Study):
        several_series(fr_wind)
        # The maximum powers vary over the year, but are a single series
        fr_wind.get_areas()["fr"].hydro.set_maxpower(
            pd.DataFrame(np.ones((365, 4)) * np.arange(1, 366)[:, np.newaxis])
        )
        sb = fr_wind.get_scenario_builder()
        sb.hydro.get_area("fr").set_new_scenario([7])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["area", "lt_storage"]
        )
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()

        fr_hydro = [c for c in system.components if c.id == "fr_hydro_storage"]
        assert fr_hydro, "Expected a fr_hydro_storage component"
        assert (
            fr_hydro[0].scenario_group == "hydro_inflows_fr_group"
        ), "fr_hydro_storage must carry scenario_group='hydro_inflows_fr_group'"
        parameters = {p.id: p for p in fr_hydro[0].parameters}
        assert parameters["inflows"].scenario_dependent
        # A series of one column, which has no column 7
        max_power = parameters["nominal_generation_capacity"]
        assert max_power.time_dependent and not max_power.scenario_dependent

        other_hydro = [
            c
            for c in system.components
            if "hydro_storage" in c.id and c.id != "fr_hydro_storage"
        ]
        assert all(
            c.scenario_group is None for c in other_hydro
        ), "Hydro components for areas without SB entries must have scenario_group=None"

        sb_files = list(converter.output_folder.glob("**/modeler-scenariobuilder.dat"))
        assert sb_files, "modeler-scenariobuilder.dat must be generated"
        content = sb_files[0].read_text()
        assert (
            "hydro_inflows_fr_group, 0 = 7" in content
        ), f"Expected 'hydro_inflows_fr_group, 0 = 7' in generated SB file, got:\n{content}"

    # -------------------------------------------------------------------------
    # Case 7 — ROR SB: hydro entries produce a separate group for run-of-river
    # -------------------------------------------------------------------------

    def test_full_legacy_ror_sb(self, fr_wind: Study):
        several_series(fr_wind)
        sb = fr_wind.get_scenario_builder()
        sb.hydro.get_area("fr").set_new_scenario([7])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(fr_wind, model_list=["area", "ror"])
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()

        fr_ror = [c for c in system.components if c.id == "fr_run_of_river"]
        assert fr_ror, "Expected a fr_run_of_river component"
        assert (
            fr_ror[0].scenario_group == "run_of_river_fr_group"
        ), "fr_run_of_river must carry scenario_group='run_of_river_fr_group'"

        other_ror = [
            c
            for c in system.components
            if "run_of_river" in c.id and c.id != "fr_run_of_river"
        ]
        assert all(
            c.scenario_group is None for c in other_ror
        ), "ROR components for areas without SB entries must have scenario_group=None"

        sb_files = list(converter.output_folder.glob("**/modeler-scenariobuilder.dat"))
        assert sb_files, "modeler-scenariobuilder.dat must be generated"
        content = sb_files[0].read_text()
        assert (
            "run_of_river_fr_group, 0 = 7" in content
        ), f"Expected 'run_of_river_fr_group, 0 = 7' in generated SB file, got:\n{content}"

    # -------------------------------------------------------------------------
    # Case 8 — hybrid mode: shared hydro/ror SB bucket must only clear when BOTH
    # sibling fields (mod_inflows, ror) were deleted for the area this run
    # -------------------------------------------------------------------------

    def test_hybrid_ror_only_preserves_hydro_sb_when_lt_storage_not_converted(
        self, fr_wind: Study
    ):
        """Converting only ror in hybrid mode must NOT clear the shared 'hydro' legacy SB
        bucket for the area, because lt_storage (mod_inflows) was never converted/deleted
        and may still depend on it in the legacy study."""
        fr_wind.get_areas()["fr"].hydro.set_ror_series(
            create_dataframe_from_constant(lines=8760)
        )
        sb = fr_wind.get_scenario_builder()
        sb.hydro.get_area("fr").set_new_scenario([7])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["ror"], mode="hybrid"
        )
        converter.process_all()

        hybrid_sb = converter.study.get_scenario_builder()
        fr_scenario = hybrid_sb.hydro.get_area("fr").get_scenario()
        assert (
            fr_scenario[0] == 7
        ), "Legacy SB hydro entries for 'fr' must be preserved when lt_storage was not converted"

    def test_hybrid_lt_storage_only_preserves_hydro_sb_when_ror_not_converted(
        self, fr_wind: Study
    ):
        """Symmetric counterpart of the test above: converting only lt_storage (hydro) in
        hybrid mode must NOT clear the shared 'hydro' legacy SB bucket for the area, because
        ror was never converted/deleted. This exercises the 'mod_inflows' branch of
        HYDRO_SB_SHARED_FIELDS in isolation, catching an implementation that only
        special-cased 'ror' (not 'mod_inflows') in the tracking dict."""
        fr_wind.get_areas()["fr"].hydro.set_ror_series(
            create_dataframe_from_constant(lines=8760)
        )
        sb = fr_wind.get_scenario_builder()
        sb.hydro.get_area("fr").set_new_scenario([7])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["lt_storage"], mode="hybrid"
        )
        converter.process_all()

        hybrid_sb = converter.study.get_scenario_builder()
        fr_scenario = hybrid_sb.hydro.get_area("fr").get_scenario()
        assert (
            fr_scenario[0] == 7
        ), "Legacy SB hydro entries for 'fr' must be preserved when ror was not converted"

    def test_hybrid_ror_and_lt_storage_both_converted_clears_hydro_sb(
        self, fr_wind: Study
    ):
        """Converting both ror and lt_storage (hydro) in hybrid mode must clear the shared
        'hydro' legacy SB bucket for the area, since nothing remains that depends on it.
        Confirms the fix does not regress the pre-existing 'both deleted -> clear' case.
        """
        fr_wind.get_areas()["fr"].hydro.set_ror_series(
            create_dataframe_from_constant(lines=8760)
        )
        sb = fr_wind.get_scenario_builder()
        sb.hydro.get_area("fr").set_new_scenario([7])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["ror", "lt_storage"], mode="hybrid"
        )
        converter.process_all()

        hybrid_sb = converter.study.get_scenario_builder()
        fr_scenario = hybrid_sb.hydro.get_area("fr").get_scenario()
        assert all(
            ts is None for ts in fr_scenario
        ), "Legacy SB hydro entries for 'fr' must be cleared once both ror and lt_storage are converted"


# =============================================================================
# Two-area scenario builder combinations (ba00 / hr00)
# =============================================================================


class TestScenarioBuilderTwoAreas:
    """Tests covering different combinations of legacy SB entries across 2 areas (ba00, hr00)
    and their link, to verify that each component receives the correct scenario_group and
    that modeler-scenariobuilder.dat is generated with the right content.
    """

    @pytest.fixture
    def two_area_study(self, tmp_path):
        """Study with 2 areas (ba00, hr00), hydro reservoir enabled, 1 link, nb_years=3."""
        study = create_study_local("test_two_areas", "930", tmp_path)
        for area_id in ["ba00", "hr00"]:
            study.create_area(
                area_id,
                properties=AreaProperties(
                    energy_cost_spilled="1", energy_cost_unsupplied="0.5"
                ),
            )
        hydro_props = HydroProperties(
            reservoir=True,
            reservoir_capacity=1000,
            pumping_efficiency=0.75,
            overflow_spilled_cost_difference=0,
        )
        for area_id in ["ba00", "hr00"]:
            study.get_areas()[area_id].hydro.update_properties(hydro_props)
        # Link ID sorted alphabetically: create_link(ba00, hr00) → "ba00 / hr00"
        study.create_link(area_from="ba00", area_to="hr00")
        # hr00 uses year indices 0, 1, 2 in some tests → nb_years must cover that
        study.update_settings(
            StudySettingsUpdate(general_parameters=GeneralParametersUpdate(nb_years=3))
        )
        return study

    def _init_converter(self, study: Study, models: list[str]) -> AntaresStudyConverter:
        logger = Logger(__name__, study.path)
        return AntaresStudyConverter(
            study_input=study,
            logger=logger,
            mode="full",
            lib_paths=LIB_PATHS,
            models_to_convert=models,
            output_path=study.path.parent / "converter_output" / study.path.name,
        )

    def _sb_content(self, converter: AntaresStudyConverter) -> str:
        sb_file = (
            converter.output_folder
            / "input"
            / "data-series"
            / "modeler-scenariobuilder.dat"
        )
        return sb_file.read_text() if sb_file.exists() else ""

    # -------------------------------------------------------------------------
    # Case A — several hydro series in ba00 only; hr00 reads a single series,
    # so it gets no group
    # -------------------------------------------------------------------------

    def test_hydro_sb_one_area_only(self, two_area_study):
        several_series(two_area_study, areas=["ba00"])
        sb = two_area_study.get_scenario_builder()
        sb.hydro.get_area("ba00").set_new_scenario([1, 2, 1])
        two_area_study.set_scenario_builder(sb)

        converter = self._init_converter(two_area_study, ["area", "lt_storage"])
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()
        comp = {c.id: c for c in system.components}

        assert comp["ba00_hydro_storage"].scenario_group == "hydro_inflows_ba00_group"
        assert comp["hr00_hydro_storage"].scenario_group is None

        content = self._sb_content(converter)
        assert "hydro_inflows_ba00_group, 0 = 1" in content
        assert "hydro_inflows_ba00_group, 1 = 2" in content
        assert "hr00" not in content

    # -------------------------------------------------------------------------
    # Case B — both areas have hydro SB entries with different year counts
    # -------------------------------------------------------------------------

    def test_hydro_sb_both_areas(self, two_area_study):
        several_series(two_area_study, areas=["ba00", "hr00"])
        sb = two_area_study.get_scenario_builder()
        sb.hydro.get_area("ba00").set_new_scenario([1, 2, 1])  # years 0→1, 1→2, 2→1
        sb.hydro.get_area("hr00").set_new_scenario([2, 1, 3])  # years 0→2, 1→1, 2→3
        two_area_study.set_scenario_builder(sb)

        converter = self._init_converter(two_area_study, ["area", "lt_storage"])
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()
        comp = {c.id: c for c in system.components}

        assert comp["ba00_hydro_storage"].scenario_group == "hydro_inflows_ba00_group"
        assert comp["hr00_hydro_storage"].scenario_group == "hydro_inflows_hr00_group"

        content = self._sb_content(converter)
        assert "hydro_inflows_ba00_group, 0 = 1" in content
        assert "hydro_inflows_ba00_group, 1 = 2" in content
        assert "hydro_inflows_hr00_group, 0 = 2" in content
        assert "hydro_inflows_hr00_group, 1 = 1" in content
        assert "hydro_inflows_hr00_group, 2 = 3" in content

    # -------------------------------------------------------------------------
    # Case C — NTC link SB: the link gets a scenario group
    # -------------------------------------------------------------------------

    def test_ntc_sb_only(self, two_area_study):
        several_series(two_area_study, areas=(), links=["ba00 / hr00"])
        sb = two_area_study.get_scenario_builder()
        sb.link.get_link("ba00 / hr00").set_new_scenario([1, 1, 1])
        two_area_study.set_scenario_builder(sb)

        converter = self._init_converter(two_area_study, ["area", "link"])
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()
        comp = {c.id: c for c in system.components}

        assert comp["ba00_hr00_link"].scenario_group == "ba00_hr00_ntc_group"

        content = self._sb_content(converter)
        assert "ba00_hr00_ntc_group, 0 = 1" in content

    # -------------------------------------------------------------------------
    # Case D — all combined: hydro for both areas + NTC (mirrors example script)
    # -------------------------------------------------------------------------

    def test_all_combined(self, two_area_study):
        several_series(two_area_study, areas=["ba00", "hr00"], links=["ba00 / hr00"])
        sb = two_area_study.get_scenario_builder()
        sb.hydro.get_area("ba00").set_new_scenario([1, 2, 1])
        sb.hydro.get_area("hr00").set_new_scenario([2, 1, 3])
        sb.link.get_link("ba00 / hr00").set_new_scenario([1, 1, 1])
        two_area_study.set_scenario_builder(sb)

        converter = self._init_converter(two_area_study, ["area", "lt_storage", "link"])
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()
        comp = {c.id: c for c in system.components}

        assert comp["ba00_hydro_storage"].scenario_group == "hydro_inflows_ba00_group"
        assert comp["hr00_hydro_storage"].scenario_group == "hydro_inflows_hr00_group"
        assert comp["ba00_hr00_link"].scenario_group == "ba00_hr00_ntc_group"

        content = self._sb_content(converter)
        for line in [
            "ba00_hr00_ntc_group, 0 = 1",
            "hydro_inflows_ba00_group, 0 = 1",
            "hydro_inflows_ba00_group, 1 = 2",
            "hydro_inflows_hr00_group, 0 = 2",
            "hydro_inflows_hr00_group, 1 = 1",
            "hydro_inflows_hr00_group, 2 = 3",
        ]:
            assert line in content, f"Missing: '{line}'\nActual:\n{content}"

    # -------------------------------------------------------------------------
    # Case E — a single series per object: no group, scenario-independent
    # parameters and no modeler-scenariobuilder.dat
    # -------------------------------------------------------------------------

    def test_single_series_writes_no_sb_file(self, two_area_study):
        converter = self._init_converter(two_area_study, ["area", "lt_storage", "link"])
        system, _ = converter.system_and_scenario_groups(converter.check_templates())
        converter.process_all()

        assert system.components, "Expected hydro and link components"
        assert all(
            c.scenario_group is None for c in system.components
        ), "A component reading a single series must get no scenario_group"
        assert not any(
            p.scenario_dependent for c in system.components for p in c.parameters
        ), "A single series must give scenario-independent parameters"
        sb_file = (
            converter.output_folder
            / "input"
            / "data-series"
            / "modeler-scenariobuilder.dat"
        )
        assert (
            not sb_file.exists()
        ), "No SB file must be generated when no component has a scenario_group"


class TestScenarioGroupRules:
    """The scenario group of a component, from the user's
    modeler-scenariobuilder.dat or from the legacy object it reads."""

    @staticmethod
    def _converter(
        study: Study, sb_file: Optional[Path | str] = None
    ) -> AntaresStudyConverter:
        return AntaresStudyConverter(
            study_input=study,
            logger=Logger(__name__, study.path),
            lib_paths=LIB_PATHS,
            models_to_convert=["area", "wind", "thermal"],
            output_path=study.path.parent / "converter_output" / study.path.name,
            modeler_scenario_builder_file=sb_file,
        )

    @staticmethod
    def _set_sb(study: Study, wind: Optional[list] = None, **thermal: list) -> None:
        sb = study.get_scenario_builder()
        if wind is not None:
            sb.wind.get_area("fr").set_new_scenario(wind)
        for cluster, years in thermal.items():
            sb.thermal.get_cluster("fr", cluster).set_new_scenario(years)
        study.set_scenario_builder(sb)

    @staticmethod
    def _template(model: str, group: Optional[str] = None) -> ConversionTemplate:
        """The reference template of `model`, its component in `group` if given."""
        template = load_conversion_template(model)
        if group is None:
            return template
        data = template.model_dump(exclude_unset=True)
        data["components"][0]["scenario_group"] = group
        return ConversionTemplate.model_validate(data)

    @staticmethod
    def _written(converter: AntaresStudyConverter) -> Path:
        return converter.output_folder / "input/data-series/modeler-scenariobuilder.dat"

    def test_user_file_groups_take_their_years_from_it(
        self, fr_wind: Study, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        several_series(fr_wind)
        self._set_sb(fr_wind, wind=[2], gaz=[3])
        sb_file = tmp_path / "user.dat"
        sb_file.write_text("# mine\nthermal_fr_gaz_group, 0 = 1")
        converter = self._converter(fr_wind, sb_file)
        with caplog.at_level(logging.INFO):
            converter.process_all()

        # The user file's lines, then the generated lines of the other groups:
        # the legacy entry of fr/gaz (3) is not read
        assert self._written(converter).read_text().splitlines() == [
            "# mine",
            "thermal_fr_gaz_group, 0 = 1",
            "wind_fr_group, 0 = 2",
        ]
        infos = [
            r for r in caplog.records if "legacy scenario builder not read" in r.message
        ]
        assert len(infos) == 1 and "'thermal'" in infos[0].message

    def test_user_group_with_a_single_series(self, fr_wind: Study, tmp_path: Path):
        # The group of the user file is kept, but a parameter reading a single
        # series does not depend on the scenario
        gaz = fr_wind.get_areas()["fr"].get_thermals()["gaz"]
        gaz.set_series(pd.DataFrame(np.arange(8760.0)))
        sb_file = tmp_path / "user.dat"
        sb_file.write_text("thermal_fr_gaz_group, 0 = 1")
        converter = self._converter(fr_wind, sb_file)
        system, groups = converter.system_and_scenario_groups(
            {"thermal": self._template("thermal")}
        )
        assert groups == {}
        [gaz_component] = system.components
        assert gaz_component.scenario_group == "thermal_fr_gaz_group"
        parameters = {p.id: p for p in gaz_component.parameters}
        max_generation = parameters["cluster_max_generation"]
        assert max_generation.time_dependent and not max_generation.scenario_dependent

    def test_legacy_sb_read_only_when_needed(
        self, fr_wind: Study, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        templates = {
            "wind": self._template("wind"),
            "thermal": self._template("thermal"),
        }

        def unreadable():
            raise OSError("unreadable legacy SB")

        # Unreadable before the converter is built: not read at construction
        monkeypatch.setattr(fr_wind, "get_scenario_builder", unreadable)
        sb_file = tmp_path / "user.dat"
        sb_file.write_text("wind_fr_group, 0 = 1\nthermal_fr_gaz_group, 0 = 1")
        converter = self._converter(fr_wind, sb_file)
        assert converter.study is fr_wind
        # The user file defines every group: the legacy SB is not read
        _, groups = converter.system_and_scenario_groups(templates)
        assert groups == {}
        # A group it does not define needs the legacy SB, which stops the conversion
        sb_file.write_text("wind_fr_group, 0 = 1")
        converter = self._converter(fr_wind, sb_file)
        with pytest.raises(OSError, match="unreadable legacy SB"):
            converter.system_and_scenario_groups(templates)

    def test_hybrid_with_user_file(self, fr_wind: Study, tmp_path: Path):
        several_series(fr_wind)
        self._set_sb(fr_wind, wind=[2], gaz=[3])
        sb_file = tmp_path / "user.dat"
        sb_file.write_text("wind_fr_group, 0 = 1")
        converter = AntaresStudyConverter(
            study_input=fr_wind,
            logger=Logger(__name__, fr_wind.path),
            mode="hybrid",
            lib_paths=LIB_PATHS,
            models_to_convert=["wind", "thermal"],
            output_path=fr_wind.path.parent / "converter_output" / fr_wind.path.name,
            modeler_scenario_builder_file=sb_file,
        )
        converter.process_all()

        # The user file's lines, then the generated lines of the other groups
        assert self._written(converter).read_text().splitlines() == [
            "wind_fr_group, 0 = 1",
            "thermal_fr_gaz_group, 0 = 3",
        ]

    def test_user_file_written_without_generated_groups(
        self, fr_wind: Study, tmp_path: Path
    ):
        sb_file = tmp_path / "user.dat"
        sb_file.write_text("my_group, 0 = 1")
        # The file may be given as a str
        converter = self._converter(fr_wind, str(sb_file))
        assert set(converter.user_scenario_groups) == {"my_group"}
        converter.process_all()
        assert self._written(converter).read_text() == "my_group, 0 = 1"

    @pytest.mark.parametrize(
        "content, message",
        [
            # Year 1 of 3 missing
            ("g, 0 = 1\ng, 2 = 1\nh, 0 = 1\nh, 1 = 1\nh, 2 = 1", r"\{'g': \[1\]\}"),
            # Trailing years missing
            ("g, 0 = 1", r"\{'g': \[1, 2\]\}"),
            ("g, 0 = 1\ng 1 = 1", "line 2: expected"),
            ("g, x = 1", "line 1: expected"),
            ("g, 0 = abc", "line 1: expected"),
            ("g, 0 = ", "line 1: expected"),
            (", 0 = 1", "line 1: expected"),
            # MC years out of the study's 3
            (
                "g, 0 = 1\ng, 1 = 1\ng, 2 = 1\ng, 3 = 1",
                r"line 4: MC year 3 .*\(0 to 2\)",
            ),
            ("g, -1 = 1", "line 1: MC year -1"),
            ("g, 0 = 0", "line 1: series 0 .*numbered from 1"),
            # An MC year set twice, even to the same series
            (
                "g, 0 = 1\ng, 1 = 1\ng, 2 = 1\ng, 1 = 2",
                "line 4: .*already set on line 2",
            ),
            ("g, 0 = 1\ng, 0 = 1", "line 2: .*already set on line 1"),
        ],
    )
    def test_user_file_must_cover_every_mc_year(
        self, fr_wind: Study, tmp_path: Path, content: str, message: str
    ):
        fr_wind.update_settings(
            StudySettingsUpdate(general_parameters=GeneralParametersUpdate(nb_years=3))
        )
        sb_file = tmp_path / "user.dat"
        sb_file.write_text(content)
        with pytest.raises(ValueError, match=message):
            self._converter(fr_wind, sb_file)

    @pytest.mark.parametrize(
        "name, content",
        [
            ("absent.dat", None),
            # Not UTF-8 (e.g. cp1252)
            ("cp1252.dat", "# énergie\nmy_group, 0 = 1".encode("cp1252")),
        ],
    )
    def test_unreadable_user_file(
        self,
        fr_wind: Study,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        name: str,
        content: Optional[bytes],
    ):
        # A warning naming the file, then as without a user file
        sb_file = tmp_path / name
        if content is not None:
            sb_file.write_bytes(content)
        with caplog.at_level(logging.WARNING):
            converter = self._converter(fr_wind, sb_file)
        assert name in caplog.text
        assert converter.user_sb_lines is None
        converter.process_all()
        assert not self._written(converter).exists()

    def test_component_that_fails_leaves_no_group(
        self, fr_wind: Study, monkeypatch: pytest.MonkeyPatch
    ):
        # The component fails after its group is read: the template error is
        # logged, and its group must not reach modeler-scenariobuilder.dat
        self._set_sb(fr_wind, gaz=[3])
        converter = self._converter(fr_wind)

        def fail(*args, **kwargs):
            raise FileNotFoundError("series")

        monkeypatch.setattr(converter, "_component_schema", fail)
        _, groups = converter.system_and_scenario_groups(
            {"thermal": self._template("thermal")}
        )
        assert groups == {}

    @staticmethod
    def _misc_gen_load(study: Study) -> ConversionTemplate:
        """The load template, its component in its group but reading the 8
        series of fr's misc gen, which have no legacy SB entry."""
        study.get_areas()["fr"].set_misc_gen(pd.DataFrame(np.ones((8760, 8))))
        data = load_conversion_template("load").model_dump(exclude_unset=True)
        data["components"][0]["parameters"][0]["value"]["object_properties"][
            "type"
        ] = "misc_gen"
        # Exclude the areas without misc gen, not those without load, as fr
        data["template_parameters"][0]["exclude"][0]["object_properties"][
            "type"
        ] = "misc_gen"
        return ConversionTemplate.model_validate(data)

    def test_group_without_source(self, fr_wind: Study, tmp_path: Path):
        fr_wind.get_areas()["fr"].create_thermal_cluster(
            "coal", ThermalClusterProperties()
        )
        templates = {
            # A single series, whatever the legacy SB: scenario-independent
            "area": self._template("area", "node_${area}_group"),
            "thermal": self._template("thermal"),
        }
        system, groups = self._converter(fr_wind).system_and_scenario_groups(templates)
        assert groups == {}
        assert all(c.scenario_group is None for c in system.components)
        assert not any(
            p.scenario_dependent for c in system.components for p in c.parameters
        )
        # Several series, but no legacy object with a legacy SB entry: only the
        # user file can give the group
        templates["load"] = self._misc_gen_load(fr_wind)
        with pytest.raises(ValueError, match="'fr_load'.*'load_fr_group'.*user file"):
            self._converter(fr_wind).system_and_scenario_groups(templates)
        sb_file = tmp_path / "user.dat"
        sb_file.write_text("load_fr_group, 0 = 3")
        system, _ = self._converter(fr_wind, sb_file).system_and_scenario_groups(
            templates
        )
        assert [c.scenario_group for c in system.components if c.id == "fr_load"] == [
            "load_fr_group"
        ]

    def test_skipped_component_gets_no_group(self, fr_wind: Study):
        # Several all-zero wind series, drawn at random: the template
        # excludes the area, so its group is not read: no random-draw error
        fr_wind.get_areas()["fr"].set_wind(pd.DataFrame(np.zeros((8760, 4))))
        self._set_sb(fr_wind, wind=[None])
        converter = self._converter(fr_wind)
        system, groups = converter.system_and_scenario_groups(
            {"wind": self._template("wind")}
        )
        assert system.components == [] and groups == {}

    def test_shared_group(self, fr_wind: Study):
        fr_wind.get_areas()["fr"].create_thermal_cluster(
            "coal", ThermalClusterProperties()
        )
        several_series(fr_wind)
        self._set_sb(fr_wind, gaz=[2], coal=[2])
        converter = self._converter(fr_wind)
        templates = {"thermal": self._template("thermal", "thermal_${area}_group")}
        system, groups = converter.system_and_scenario_groups(templates)
        assert [c.scenario_group for c in system.components] == ["thermal_fr_group"] * 2
        assert groups == {"thermal_fr_group": {0: 2}}

        self._set_sb(fr_wind, gaz=[2], coal=[3])
        with pytest.raises(ValueError, match="'thermal_fr_group'.*'fr_thermal_coal'"):
            converter.system_and_scenario_groups(templates)

    def test_several_legacy_objects(self, fr_wind: Study):
        # A thermal component reading the series of its cluster and fr's wind
        several_series(fr_wind)
        data = load_conversion_template("thermal").model_dump(exclude_unset=True)
        parameters = data["components"][0]["parameters"]
        max_generation = next(
            p for p in parameters if p["id"] == "cluster_max_generation"
        )
        max_generation["value"]["object_properties"] = {"type": "wind", "area": "fr"}
        min_generation = next(
            p for p in parameters if p["id"] == "cluster_min_gen_modulation"
        )
        min_generation["scenario_dependent"] = True
        min_generation["value"]["object_properties"]["field"] = "thermal_series"
        del min_generation["value"]["column"]
        templates = {"thermal": ConversionTemplate.model_validate(data)}
        # Same entries: the group is kept
        self._set_sb(fr_wind, wind=[2], gaz=[2])
        _, groups = self._converter(fr_wind).system_and_scenario_groups(templates)
        assert groups == {"thermal_fr_gaz_group": {0: 2}}
        # Different entries: ambiguous
        self._set_sb(fr_wind, wind=[2], gaz=[3])
        with pytest.raises(ValueError, match="'fr_thermal_gaz'.*ambiguous"):
            self._converter(fr_wind).system_and_scenario_groups(templates)
        # The entries of an object read with a single series do not count
        gaz = fr_wind.get_areas()["fr"].get_thermals()["gaz"]
        gaz.set_series(pd.DataFrame(np.arange(8760.0)))
        _, groups = self._converter(fr_wind).system_and_scenario_groups(templates)
        assert groups == {"thermal_fr_gaz_group": {0: 2}}

    def test_shared_group_across_templates(self, fr_wind: Study):
        several_series(fr_wind)
        self._set_sb(fr_wind, wind=[2], gaz=[3])
        templates = {
            "wind": self._template("wind", "shared_group"),
            "thermal": self._template("thermal", "shared_group"),
        }
        with pytest.raises(ValueError, match="'shared_group'"):
            self._converter(fr_wind).system_and_scenario_groups(templates)

    def test_st_storage_before_v93(self, tmp_path: Path):
        # Before v9.3 the study has no legacy SB for short-term storage
        # inflows: with several series, only the user file can give the group
        # (not a random draw)
        study = create_study_local("v92", "9.2", tmp_path.absolute())
        storage = study.create_area("fr").create_st_storage("storage_1")
        storage.set_storage_inflows(pd.DataFrame(np.ones((8760, 4)) * np.arange(1, 5)))
        templates = {"st_storage": self._template("st_storage")}
        with pytest.raises(
            ValueError,
            match="'st_storage_fr_storage_1_group' is not in the user.*user file",
        ):
            self._converter(study).system_and_scenario_groups(templates)

    def test_missing_legacy_object_raises(self, fr_wind: Study):
        # Only a misconfigured template reads a legacy object missing from the
        # study: the conversion stops
        data = load_conversion_template("thermal").model_dump(exclude_unset=True)
        for parameter in data["components"][0]["parameters"]:
            if parameter["value"].get("object_properties"):
                parameter["value"]["object_properties"]["cluster"] = "missing"
        templates = {"thermal": ConversionTemplate.model_validate(data)}
        with pytest.raises(ValueError, match="no thermal fr / missing.*missing from"):
            self._converter(fr_wind).system_and_scenario_groups(templates)

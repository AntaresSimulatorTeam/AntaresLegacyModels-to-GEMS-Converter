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
import numpy as np
import pandas as pd
import pytest
from antares.craft.model.area import AreaProperties
from antares.craft.model.hydro import HydroProperties
from antares.craft.model.settings.general import GeneralParametersUpdate
from antares.craft.model.settings.study_settings import StudySettingsUpdate
from antares.craft.model.study import Study, create_study_local

from antares_gems_converter.input_converter.src.converter import AntaresStudyConverter
from antares_gems_converter.input_converter.src.logger import Logger
from tests.input_converter.conftest import create_dataframe_from_constant

LIB_PATHS = [
    "src/antares_gems_converter/libs/antares_historic/antares_legacy_models.yml",
    "src/antares_gems_converter/libs/reference_models/andromede_v1_models.yml",
]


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
    # Case 1 — legacy SB empty: no scenario_group on components, no SB file
    # -------------------------------------------------------------------------

    def test_empty_legacy_sb_no_scenario_builder(self, fr_wind: Study):
        converter = self._init_converter_from_study(fr_wind, model_list=["wind"])
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
        converter.process_all()

        assert system.components, "Expected at least one component"
        assert all(
            c.scenario_group is None for c in system.components
        ), "No component must have a scenario_group when the legacy SB is empty"
        # A single series: no random draw, the parameters are scenario-independent
        assert not any(
            p.scenario_dependent for c in system.components for p in c.parameters
        )

        sb_files = list(converter.output_folder.glob("**/modeler-scenariobuilder.dat"))
        assert (
            not sb_files
        ), "No modeler-scenariobuilder.dat should be generated when the legacy SB is empty"

    # -------------------------------------------------------------------------
    # Case 2 — legacy SB full: scenario_group set on components, SB file generated
    # -------------------------------------------------------------------------

    def test_full_legacy_wind_and_thermal_sb(self, fr_wind: Study):
        sb = fr_wind.get_scenario_builder()
        sb.wind.get_area("fr").set_new_scenario([2])
        sb.thermal.get_cluster("fr", "gaz").set_new_scenario([3])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["wind", "thermal"]
        )
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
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

    @pytest.mark.parametrize(
        "scenario, message",
        [([2, None, 3], r"MC years \[1\]"), ([None] * 3, "2 time series")],
    )
    def test_random_legacy_sb_raises(self, fr_wind: Study, scenario, message):
        fr_wind.update_settings(
            StudySettingsUpdate(general_parameters=GeneralParametersUpdate(nb_years=3))
        )
        gaz = fr_wind.get_areas()["fr"].get_thermals()["gaz"]
        gaz.set_series(pd.DataFrame(np.ones((8760, 2))))
        sb = fr_wind.get_scenario_builder()
        sb.thermal.get_cluster("fr", "gaz").set_new_scenario(scenario)
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(fr_wind, model_list=["thermal"])
        with pytest.raises(ValueError, match=message):
            converter.system_and_scenario_groups(converter.load_and_check_templates())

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
        sb = fr_wind.get_scenario_builder()
        sb.wind.get_area("fr").set_new_scenario([2])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["wind"], mode="hybrid"
        )
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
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
        sb = fr_wind.get_scenario_builder()
        # Link IDs are sorted alphabetically: create_link(fr, at) → "at / fr"
        sb.link.get_link("at / fr").set_new_scenario([5])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(fr_wind, model_list=["link"])
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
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
        sb = fr_wind.get_scenario_builder()
        sb.storage_inflows.get_storage("fr", "storage_1").set_new_scenario([2])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["short-term-storage"]
        )
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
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

    def test_st_storage_without_inflows_sb_has_no_scenario_group(self, fr_wind: Study):
        converter = self._init_converter_from_study(
            fr_wind, model_list=["short-term-storage"]
        )
        system, scenario_groups = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )

        sts_components = [c for c in system.components if "storage_1" in c.id]
        assert sts_components, "Expected the storage_1 component"
        assert all(c.scenario_group is None for c in sts_components)
        assert not scenario_groups

    def test_hybrid_st_storage_inflows_sb(self, fr_wind: Study):
        sb = fr_wind.get_scenario_builder()
        sb.storage_inflows.get_storage("fr", "storage_1").set_new_scenario([2])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(
            fr_wind, model_list=["short-term-storage"], mode="hybrid"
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
        sb = fr_wind.get_scenario_builder()
        sb.hydro.get_area("fr").set_new_scenario([7])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(fr_wind, model_list=["hydro"])
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
        converter.process_all()

        fr_hydro = [c for c in system.components if c.id == "fr_hydro_storage"]
        assert fr_hydro, "Expected a fr_hydro_storage component"
        assert (
            fr_hydro[0].scenario_group == "hydro_inflows_fr_group"
        ), "fr_hydro_storage must carry scenario_group='hydro_inflows_fr_group'"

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
        fr_wind.get_areas()["fr"].hydro.set_ror_series(
            create_dataframe_from_constant(lines=8760)
        )
        sb = fr_wind.get_scenario_builder()
        sb.hydro.get_area("fr").set_new_scenario([7])
        fr_wind.set_scenario_builder(sb)

        converter = self._init_converter_from_study(fr_wind, model_list=["ror"])
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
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
            fr_wind, model_list=["hydro"], mode="hybrid"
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
            fr_wind, model_list=["ror", "hydro"], mode="hybrid"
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
    # Case A — only ba00 has a hydro SB entry; hr00 must get scenario_group=None
    # -------------------------------------------------------------------------

    def test_hydro_sb_one_area_only(self, two_area_study):
        sb = two_area_study.get_scenario_builder()
        sb.hydro.get_area("ba00").set_new_scenario([1, 2, 1])
        two_area_study.set_scenario_builder(sb)

        converter = self._init_converter(two_area_study, ["hydro"])
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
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
        sb = two_area_study.get_scenario_builder()
        sb.hydro.get_area("ba00").set_new_scenario([1, 2, 1])  # years 0→1, 1→2, 2→1
        sb.hydro.get_area("hr00").set_new_scenario([2, 1, 3])  # years 0→2, 1→1, 2→3
        two_area_study.set_scenario_builder(sb)

        converter = self._init_converter(two_area_study, ["hydro"])
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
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
    # Case C — only the NTC link has a SB entry; hydro components get None
    # -------------------------------------------------------------------------

    def test_ntc_sb_only(self, two_area_study):
        sb = two_area_study.get_scenario_builder()
        sb.link.get_link("ba00 / hr00").set_new_scenario([1, 1, 1])
        two_area_study.set_scenario_builder(sb)

        converter = self._init_converter(two_area_study, ["link"])
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
        converter.process_all()
        comp = {c.id: c for c in system.components}

        assert comp["ba00_hr00_link"].scenario_group == "ba00_hr00_ntc_group"

        content = self._sb_content(converter)
        assert "ba00_hr00_ntc_group, 0 = 1" in content

    # -------------------------------------------------------------------------
    # Case D — all combined: hydro for both areas + NTC (mirrors example script)
    # -------------------------------------------------------------------------

    def test_all_combined(self, two_area_study):
        sb = two_area_study.get_scenario_builder()
        sb.hydro.get_area("ba00").set_new_scenario([1, 2, 1])
        sb.hydro.get_area("hr00").set_new_scenario([2, 1, 3])
        sb.link.get_link("ba00 / hr00").set_new_scenario([1, 1, 1])
        two_area_study.set_scenario_builder(sb)

        converter = self._init_converter(two_area_study, ["hydro", "link"])
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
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
    # Case E — no SB at all: all scenario_groups must be None, no file generated
    # -------------------------------------------------------------------------

    def test_no_sb(self, two_area_study):
        converter = self._init_converter(two_area_study, ["hydro", "link"])
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
        converter.process_all()

        assert all(
            c.scenario_group is None for c in system.components
        ), "All components must have scenario_group=None when the legacy SB is empty"
        sb_file = (
            converter.output_folder
            / "input"
            / "data-series"
            / "modeler-scenariobuilder.dat"
        )
        assert (
            not sb_file.exists()
        ), "No SB file must be generated when the legacy SB is empty"

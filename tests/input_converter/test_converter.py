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
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from antares.craft.model.binding_constraint import (
    BindingConstraintProperties,
    ClusterData,
    ConstraintTerm,
)
from antares.craft.model.renewable import (
    RenewableClusterProperties,
    TimeSeriesInterpretation,
)
from antares.craft.model.st_storage import STStorageProperties
from antares.craft.model.study import Study
from antares.craft.model.thermal import ThermalClusterProperties

from antares_gems_converter.input_converter.src.checks import (
    check_converted_models_are_in_libs,
)
from antares_gems_converter.input_converter.src.config import MODEL_NAME_TO_FILE_NAME
from antares_gems_converter.input_converter.src.converter import (
    AntaresStudyConverter,
    _minimal_study_ignore,
)
from antares_gems_converter.input_converter.src.data_preprocessing.data_classes import (
    ConversionMode,
)
from antares_gems_converter.input_converter.src.data_preprocessing.preprocessing import (
    ModelConversionPreprocessor,
)
from antares_gems_converter.input_converter.src.logger import Logger
from antares_gems_converter.input_converter.src.data_preprocessing.data_classes import (
    ConversionMode,
)
from antares_gems_converter.input_converter.src.data_preprocessing.preprocessing import (
    ModelConversionPreprocessor,
)
from antares_gems_converter.input_converter.src.parsing import (
    ConversionValue,
    ObjectProperties,
    Operation,
    parse_conversion_template,
)
from antares_gems_converter.input_converter.src.templates import (
    load_conversion_templates,
)
from antares_gems_converter.input_converter.src.utils import (
    dump_to_yaml,
)
from gems_craft.study.parsing import (
    ComponentParameterSchema,
    ComponentSchema,
    ComponentPropertySchema,
    PortConnectionsSchema,
    SystemSchema,
    parse_yaml_system,
)
from gems_craft_hybrid.study.parsing import HybridSystemSchema
from tests.input_converter.conftest import (
    create_dataframe_from_constant,
    exclude_battery_artefacts,
)
import numpy as np

RESOURCES_FOLDER = (
    Path(__file__).parents[2]
    / "src"
    / "antares_gems_converter"
    / "input_converter"
    / "data"
    / "model_configuration"
)
LOCAL_PATH = "mini_test_batterie_BP23"
DATAFRAME_PREPRO_SERIES = (create_dataframe_from_constant(lines=8760),)  # series

DATAFRAME_PREPRO_THERMAL_CONFIG = (
    create_dataframe_from_constant(lines=8760, columns=4),  # modulation
    create_dataframe_from_constant(lines=8760),  # series
)

DATAFRAME_PREPRO_BC_CONFIG = (
    create_dataframe_from_constant(lines=8760, columns=6),  # modulation
    create_dataframe_from_constant(lines=8760, columns=4),  # series
)
LIB_PATHS = [
    "src/antares_gems_converter/libs/antares_historic/antares_legacy_models.yml",
    "src/antares_gems_converter/libs/reference_models/andromede_v1_models.yml",
]
MODEL_LIST_WITH_BASE = [str(Path(os.getcwd()) / suffix) for suffix in LIB_PATHS]
DATAFRAME_MISC_GEN_CONFIG = pd.DataFrame(np.zeros((3, 8), dtype=int))
DATAFRAME_MISC_GEN_CONFIG.iloc[:, 1] = 1


class TestConverter:
    def _init_converter_from_study(
        self,
        local_study,
        model_list: list[str] = list(MODEL_NAME_TO_FILE_NAME.keys()),
        mode: str = "full",
    ):
        logger = Logger(__name__, local_study.path)
        converter: AntaresStudyConverter = AntaresStudyConverter(
            study_input=local_study,
            logger=logger,
            mode=mode,
            lib_paths=LIB_PATHS,
            models_to_convert=model_list,
            output_path=local_study.path.parent
            / "converter_output"
            / local_study.path.name,
        )
        return converter

    def _init_converter_from_path(
        self,
        input_path: Path,
        output_path: Path,
        mode: str = "full",
        lib_paths: list = None,
        model_list: list = list(MODEL_NAME_TO_FILE_NAME.keys()),
    ):
        logger = Logger(__name__, str(input_path))
        converter: AntaresStudyConverter = AntaresStudyConverter(
            study_input=input_path,
            logger=logger,
            mode=mode,
            output_path=output_path,
            lib_paths=lib_paths,
            models_to_convert=model_list,
        )
        return converter

    def test_convert_study_to_input_study(self, local_study_w_areas: Study):
        converter = self._init_converter_from_study(local_study_w_areas, model_list=[])
        input_study, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )

        expected_input_study = SystemSchema(
            id="studyTest",
            components=[
                ComponentSchema(
                    id="fr_node",
                    model="antares_legacy_models.area",
                    scenario_group=None,
                    parameters=[
                        ComponentParameterSchema(
                            id="unsupplied_energy_cost",
                            time_dependent=False,
                            scenario_dependent=False,
                            scenario_group=None,
                            value=0.5,
                        ),
                        ComponentParameterSchema(
                            id="spillage_cost",
                            time_dependent=False,
                            scenario_dependent=False,
                            scenario_group=None,
                            value=1.0,
                        ),
                    ],
                    properties=[
                        ComponentPropertySchema(id="carrier", value="electricity")
                    ],
                ),
                ComponentSchema(
                    id="it_node",
                    model="antares_legacy_models.area",
                    scenario_group=None,
                    parameters=[
                        ComponentParameterSchema(
                            id="unsupplied_energy_cost",
                            time_dependent=False,
                            scenario_dependent=False,
                            scenario_group=None,
                            value=0.5,
                        ),
                        ComponentParameterSchema(
                            id="spillage_cost",
                            time_dependent=False,
                            scenario_dependent=False,
                            scenario_group=None,
                            value=1.0,
                        ),
                    ],
                    properties=[
                        ComponentPropertySchema(id="carrier", value="electricity")
                    ],
                ),
            ],
        )
        assert input_study == expected_input_study

    def test_convert_area_to_component(self, local_study_w_areas: Study):
        converter = self._init_converter_from_study(local_study_w_areas, model_list=[])
        path_area = RESOURCES_FOLDER / "area.yaml"
        with path_area.open() as template:
            resource_content = parse_conversion_template(template)
        result = converter.apply_conversion_template(resource_content)
        area_components = result.components

        expected_area_components = [
            ComponentSchema(
                id="fr_node",
                model="antares_legacy_models.area",
                parameters=[
                    ComponentParameterSchema(
                        id="unsupplied_energy_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.5,
                    ),
                    ComponentParameterSchema(
                        id="spillage_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1.0,
                    ),
                ],
                properties=[ComponentPropertySchema(id="carrier", value="electricity")],
            ),
            ComponentSchema(
                id="it_node",
                model="antares_legacy_models.area",
                parameters=[
                    ComponentParameterSchema(
                        id="unsupplied_energy_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.5,
                    ),
                    ComponentParameterSchema(
                        id="spillage_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1.0,
                    ),
                ],
                properties=[ComponentPropertySchema(id="carrier", value="electricity")],
            ),
        ]

        assert area_components == expected_area_components

    def test_convert_area_to_yaml(self, local_study_w_areas: Study):
        converter = self._init_converter_from_study(local_study_w_areas, model_list=[])
        path_area = RESOURCES_FOLDER / "area.yaml"
        with path_area.open() as template:
            resource_content = parse_conversion_template(template)
        result = converter.apply_conversion_template(resource_content)
        area_components = result.components
        input_study = SystemSchema(id=converter.study.name, components=area_components)

        # Dump model into yaml file
        yaml_path = converter.output_folder / "study_path.yaml"
        dump_to_yaml(model=input_study, output_path=yaml_path)
        # Open yaml file to validate
        with open(yaml_path, "r", encoding="utf-8") as yaml_file:
            validated_data = parse_yaml_system(yaml_file)

        expected_validated_data = SystemSchema(
            id="studyTest",
            components=[
                ComponentSchema(
                    id="fr_node",
                    model="antares_legacy_models.area",
                    scenario_group=None,
                    parameters=[
                        ComponentParameterSchema(
                            id="unsupplied_energy_cost",
                            time_dependent=False,
                            scenario_dependent=False,
                            scenario_group=None,
                            value=0.5,
                        ),
                        ComponentParameterSchema(
                            id="spillage_cost",
                            time_dependent=False,
                            scenario_dependent=False,
                            scenario_group=None,
                            value=1.0,
                        ),
                    ],
                    properties=[
                        ComponentPropertySchema(id="carrier", value="electricity")
                    ],
                ),
                ComponentSchema(
                    id="it_node",
                    model="antares_legacy_models.area",
                    scenario_group=None,
                    parameters=[
                        ComponentParameterSchema(
                            id="unsupplied_energy_cost",
                            time_dependent=False,
                            scenario_dependent=False,
                            scenario_group=None,
                            value=0.5,
                        ),
                        ComponentParameterSchema(
                            id="spillage_cost",
                            time_dependent=False,
                            scenario_dependent=False,
                            scenario_group=None,
                            value=1.0,
                        ),
                    ],
                    properties=[
                        ComponentPropertySchema(id="carrier", value="electricity")
                    ],
                ),
            ],
        )

        assert validated_data == expected_validated_data

    def test_convert_st_storages_to_component(
        self, local_study_with_st_storage: Study, lib_id: str
    ):
        # This test is on apply_conversion_template, no need to pass a model_list to the converter constructor
        converter = self._init_converter_from_study(
            local_study_with_st_storage, model_list=[]
        )
        path_load = RESOURCES_FOLDER / "st-storage.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        storage_components = result.components
        storage_connections = result.connections

        expected_storage_connections = [
            PortConnectionsSchema(
                component1="fr_short_term_storage_storage_1",
                port1="balance_port",
                component2="fr_node",
                port2="balance_port",
            )
        ]
        expected_storage_component = [
            ComponentSchema(
                id="fr_short_term_storage_storage_1",
                model=f"{lib_id}.short_term_storage",
                scenario_group=None,
                parameters=[
                    ComponentParameterSchema(
                        id="reservoir_capacity",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="nominal_injection_capacity",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=10.0,
                    ),
                    ComponentParameterSchema(
                        id="nominal_withdrawal_capacity",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=10.0,
                    ),
                    ComponentParameterSchema(
                        id="injection_efficiency",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1,
                    ),
                    ComponentParameterSchema(
                        id="withdrawal_efficiency",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1,
                    ),
                    ComponentParameterSchema(
                        id="lower_rule_curve",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="upper_rule_curve",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1.0,
                    ),
                    ComponentParameterSchema(
                        id="max_injection_modulation",
                        time_dependent=True,
                        scenario_dependent=False,
                        scenario_group=None,
                        value="max_injection_modulation_fr_short_term_storage_storage_1",
                    ),
                    ComponentParameterSchema(
                        id="max_withdrawal_modulation",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1.0,
                    ),
                    ComponentParameterSchema(
                        id="inflows",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="initial_level",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.5,
                    ),
                    ComponentParameterSchema(
                        id="injection_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="withdrawal_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="level_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="is_overflow_allowed",
                        value=0,
                    ),
                    ComponentParameterSchema(
                        id="is_injection_variation_penalized",
                        value=0,
                    ),
                    ComponentParameterSchema(
                        id="is_withdrawal_variation_penalized",
                        value=0,
                    ),
                    ComponentParameterSchema(
                        id="injection_variation_penalty",
                        time_dependent=False,
                        scenario_dependent=False,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="withdrawal_variation_penalty",
                        time_dependent=False,
                        scenario_dependent=False,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="overflow_cost",
                        value=2,
                    ),
                    ComponentParameterSchema(
                        id="is_initial_level_optimized",
                        value=0,
                    ),
                ],
                properties=[
                    ComponentPropertySchema(id="carrier", value="electricity"),
                    ComponentPropertySchema(id="technology", value="other1"),
                    ComponentPropertySchema(id="name", value="storage_1"),
                ],
            )
        ]

        assert storage_components == expected_storage_component
        assert storage_connections == expected_storage_connections

    # This parametrize allows to pass the parameter "DATAFRAME_PREPRO_THERMAL_CONFIG" inside the fixture
    # To specify the modulation and series dataframes
    @pytest.mark.parametrize(
        "local_study_w_thermal",
        [DATAFRAME_PREPRO_THERMAL_CONFIG],
        indirect=True,
    )
    def test_convert_thermals_to_component(
        self,
        local_study_w_thermal: Study,
    ):
        converter = self._init_converter_from_study(
            local_study_w_thermal, model_list=[]
        )
        path_load = RESOURCES_FOLDER / "thermal.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        thermals_components = result.components
        thermals_connections = result.connections
        # study_path = converter.output_folder
        # series_path = study_path / "input" / "thermal" / "series" / "fr" / "gaz"
        print(thermals_components)
        expected_thermals_connections = [
            PortConnectionsSchema(
                component1="fr_thermal_gaz",
                port1="balance_port",
                component2="fr_node",
                port2="balance_port",
            )
        ]
        expected_thermals_components = [
            ComponentSchema(
                id="fr_thermal_gaz",
                model="antares_legacy_models.thermal",
                scenario_group=None,
                parameters=[
                    ComponentParameterSchema(
                        id="cluster_min_gen_modulation",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1.0,
                    ),
                    ComponentParameterSchema(
                        id="cluster_max_generation",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1.0,
                    ),
                    ComponentParameterSchema(
                        id="min_power_per_unit",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="max_power_per_unit",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=2.0,
                    ),
                    ComponentParameterSchema(
                        id="generation_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="market_bid_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="startup_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="fixed_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="min_up_duration",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1.0,
                    ),
                    ComponentParameterSchema(
                        id="min_down_duration",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1.0,
                    ),
                    ComponentParameterSchema(
                        id="num_units",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1.0,
                    ),
                    ComponentParameterSchema(
                        id="spinning",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0,
                    ),
                ]
                + [
                    ComponentParameterSchema(
                        id=pollutant,
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0,
                    )
                    for pollutant in [
                        "co2_emissions_rate",
                        "nh3_emissions_rate",
                        "so2_emissions_rate",
                        "nox_emissions_rate",
                        "pm2_5_emissions_rate",
                        "pm5_emissions_rate",
                        "pm10_emissions_rate",
                        "nmvoc_emissions_rate",
                        "op1_emissions_rate",
                        "op2_emissions_rate",
                        "op3_emissions_rate",
                        "op4_emissions_rate",
                        "op5_emissions_rate",
                    ]
                ],
                properties=[
                    ComponentPropertySchema(id="carrier", value="electricity"),
                    ComponentPropertySchema(id="technology", value="other 1"),
                    ComponentPropertySchema(id="name", value="gaz"),
                ],
            )
        ]
        # TODO preprocessing + nouveaux parametres liées a la nouvelle version antarescraft
        assert thermals_components == expected_thermals_components
        assert thermals_connections == expected_thermals_connections

    def test_convert_renewables_to_component(
        self, local_study_with_renewable: Study, lib_id: str
    ):
        # This test is on apply_conversion_template, no need to pass a model_list to the converter constructor
        converter = self._init_converter_from_study(
            local_study_with_renewable, model_list=[]
        )
        path_load = RESOURCES_FOLDER / "renewable.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        renewables_components = result.components
        renewables_connections = result.connections

        expected_renewables_connections = [
            PortConnectionsSchema(
                component1="fr_renewable_generation",
                port1="balance_port",
                component2="fr_node",
                port2="balance_port",
            )
        ]
        expected_renewables_component = [
            ComponentSchema(
                id="fr_renewable_generation",
                model=f"{lib_id}.renewable",
                scenario_group=None,
                parameters=[
                    ComponentParameterSchema(
                        id="nominal_capacity",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="num_units",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1,
                    ),
                    ComponentParameterSchema(
                        id="available_power",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=1.0,
                    ),
                ],
                properties=[
                    ComponentPropertySchema(id="carrier", value="electricity"),
                    ComponentPropertySchema(id="technology", value="other res 1"),
                    ComponentPropertySchema(id="name", value="generation"),
                ],
            )
        ]

        assert renewables_components == expected_renewables_component
        assert renewables_connections == expected_renewables_connections

    def test_convert_renewables_to_component_production_factor(
        self, local_study_w_thermal: Study
    ):
        # A "production-factor" cluster's series is a [0, 1] availability factor,
        # not a power value: the converter must scale it by nominal_capacity * unit_count.
        local_study_w_thermal.get_areas()["fr"].create_renewable_cluster(
            "wind_pf",
            RenewableClusterProperties(
                unit_count=3,
                nominal_capacity=150.0,
                ts_interpretation=TimeSeriesInterpretation.PRODUCTION_FACTOR,
            ),
        )
        factor = np.linspace(0, 1, 8760)
        local_study_w_thermal.get_areas()["fr"].get_renewables()["wind_pf"].set_series(
            pd.DataFrame(factor)
        )

        converter = self._init_converter_from_study(
            local_study_w_thermal, model_list=[]
        )
        path_load = RESOURCES_FOLDER / "renewable.yaml"
        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        renewables_components = result.components

        available_power_param = next(
            param
            for component in renewables_components
            for param in component.parameters
            if param.id == "available_power"
        )
        series_path = (
            converter.output_folder
            / "input"
            / "data-series"
            / f"{available_power_param.value}.tsv"
        )
        written_series = pd.read_csv(series_path, sep="\t", header=None)
        # factor * nominal_capacity 150 * unit_count 3
        assert written_series[0].to_numpy() == pytest.approx(450.0 * factor)

    def test_convert_disabled_renewable_is_skipped(
        self, local_study_w_thermal: Study, caplog: pytest.LogCaptureFixture
    ):
        local_study_w_thermal.get_areas()["fr"].create_renewable_cluster(
            "disabled_wind",
            RenewableClusterProperties(
                enabled=False, unit_count=1, nominal_capacity=100.0
            ),
        )
        local_study_w_thermal.get_areas()["fr"].get_renewables()[
            "disabled_wind"
        ].set_series(create_dataframe_from_constant(lines=8760))

        converter = self._init_converter_from_study(
            local_study_w_thermal, model_list=[]
        )
        path_load = RESOURCES_FOLDER / "renewable.yaml"
        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        with caplog.at_level("WARNING"):
            result = converter.apply_conversion_template(resource_content)
            renewables_components = result.components

        assert all(
            component.id != "fr_renewable_disabled_wind"
            for component in renewables_components
        )
        assert any(
            "disabled_wind" in record.message and "disabled" in record.message
            for record in caplog.records
        )

    def test_convert_disabled_thermal_is_skipped(
        self, local_study_w_thermal: Study, caplog: pytest.LogCaptureFixture
    ):
        local_study_w_thermal.get_areas()["fr"].create_thermal_cluster(
            "gaz_2",
            ThermalClusterProperties(enabled=False, unit_count=1, nominal_capacity=2.0),
        )

        converter = self._init_converter_from_study(
            local_study_w_thermal, model_list=[]
        )
        path_load = RESOURCES_FOLDER / "thermal.yaml"
        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        with caplog.at_level("WARNING"):
            result = converter.apply_conversion_template(resource_content)

        # Only the enabled cluster is converted
        assert [component.id for component in result.components] == ["fr_thermal_gaz"]
        assert [connection.component1 for connection in result.connections] == [
            "fr_thermal_gaz"
        ]
        assert any(
            "'gaz_2'" in record.message and "is disabled" in record.message
            for record in caplog.records
        )

    def test_convert_disabled_st_storage_is_skipped(
        self,
        local_study_with_st_storage: Study,
        default_storage_cluster_properties: STStorageProperties,
        caplog: pytest.LogCaptureFixture,
    ):
        local_study_with_st_storage.get_areas()["fr"].create_st_storage(
            "storage_2", replace(default_storage_cluster_properties, enabled=False)
        )

        converter = self._init_converter_from_study(
            local_study_with_st_storage, model_list=[]
        )
        path_load = RESOURCES_FOLDER / "st-storage.yaml"
        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        with caplog.at_level("WARNING"):
            result = converter.apply_conversion_template(resource_content)

        # Only the enabled storage is converted
        assert [component.id for component in result.components] == [
            "fr_short_term_storage_storage_1"
        ]
        assert [connection.component1 for connection in result.connections] == [
            "fr_short_term_storage_storage_1"
        ]
        assert any(
            "'storage_2'" in record.message and "is disabled" in record.message
            for record in caplog.records
        )

    def test_hybrid_disabled_clusters_are_kept(
        self,
        local_study_with_st_storage: Study,
        default_storage_cluster_properties: STStorageProperties,
    ):
        # A disabled cluster is not converted, so it is not deleted either:
        # it stays, still disabled, in the hybrid study
        area_fr = local_study_with_st_storage.get_areas()["fr"]
        area_fr.create_thermal_cluster("gaz_2", ThermalClusterProperties(enabled=False))
        area_fr.create_st_storage(
            "storage_2", replace(default_storage_cluster_properties, enabled=False)
        )
        converter = self._init_converter_from_study(
            local_study_with_st_storage,
            model_list=["thermal", "short-term-storage"],
            mode="hybrid",
        )
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )

        converted_ids = ["fr_short_term_storage_storage_1", "fr_thermal_gaz"]
        assert sorted(c.id for c in system.components) == converted_ids
        assert sorted(c.component for c in system.area_connections) == converted_ids
        assert sorted(o.cluster for o in converter.legacy_objects) == [
            "gaz",
            "storage_1",
        ]

        converter.process_all()
        assert list(converter.areas["fr"].get_thermals()) == ["gaz_2"]
        assert list(converter.areas["fr"].get_st_storages()) == ["storage_2"]

    def test_convert_hydro_to_component(
        self,
        local_study_with_hydro: Study,
    ):
        converter = self._init_converter_from_study(
            local_study_with_hydro, model_list=[]
        )
        path_load = RESOURCES_FOLDER / "hydro.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        hydro_components = result.components
        hydro_connections = result.connections

        hydro_fr_component = next(
            (comp for comp in hydro_components if comp.id == "fr_hydro_storage"), None
        )
        hydro_fr_connection = next(
            (
                conn
                for conn in hydro_connections
                if conn.component1 == "fr_hydro_storage"
            ),
            None,
        )

        expected_hydro_connection = PortConnectionsSchema(
            component1="fr_hydro_storage",
            port1="balance_port",
            component2="fr_node",
            port2="balance_port",
        )
        expected_hydro_component = ComponentSchema(
            id="fr_hydro_storage",
            model="antares_legacy_models.long_term_storage",
            scenario_group=None,
            parameters=[
                ComponentParameterSchema(
                    id="reservoir_capacity",
                    time_dependent=False,
                    scenario_dependent=False,
                    scenario_group=None,
                    value=1000,
                ),
                ComponentParameterSchema(
                    id="nominal_pumping_capacity",
                    time_dependent=False,
                    scenario_dependent=False,
                    scenario_group=None,
                    value=0.0,
                ),
                ComponentParameterSchema(
                    id="nominal_generation_capacity",
                    time_dependent=False,
                    scenario_dependent=False,
                    scenario_group=None,
                    value=0.0,
                ),
                ComponentParameterSchema(
                    id="minimum_generation",
                    time_dependent=False,
                    scenario_dependent=False,
                    scenario_group=None,
                    value=0.0,
                ),
                ComponentParameterSchema(
                    id="pumping_efficiency",
                    time_dependent=False,
                    scenario_dependent=False,
                    scenario_group=None,
                    value=0.75,
                ),
                ComponentParameterSchema(
                    id="lower_rule_curve",
                    time_dependent=False,
                    scenario_dependent=False,
                    scenario_group=None,
                    value=0.0,
                ),
                ComponentParameterSchema(
                    id="upper_rule_curve",
                    time_dependent=False,
                    scenario_dependent=False,
                    scenario_group=None,
                    value=1.0,
                ),
                ComponentParameterSchema(
                    id="inflows",
                    time_dependent=False,
                    scenario_dependent=False,
                    scenario_group=None,
                    value=0.0,
                ),
                ComponentParameterSchema(
                    id="initial_and_final_level",
                    time_dependent=False,
                    scenario_dependent=False,
                    scenario_group=None,
                    value=0.0,
                ),
                ComponentParameterSchema(
                    id="overflow_cost",
                    time_dependent=False,
                    scenario_dependent=False,
                    scenario_group=None,
                    value=1,
                ),
            ],
            properties=[
                ComponentPropertySchema(id="carrier", value="electricity"),
            ],
        )
        assert hydro_fr_connection == expected_hydro_connection
        assert hydro_fr_component == expected_hydro_component

    def test_convert_load_to_component_from_path(self, tmp_path: Path):
        local_path = Path(__file__).parent / "resources" / LOCAL_PATH

        output_path = local_path / "reference.yaml"
        with open(output_path) as system_file:
            expected_data = parse_yaml_system(system_file)

        input_path = tmp_path / "input" / LOCAL_PATH
        output_path = tmp_path / "output" / LOCAL_PATH
        shutil.copytree(local_path, input_path)

        # This test is on apply_conversion_template, no need to pass a model_list to the converter constructor
        converter = self._init_converter_from_path(
            input_path, output_path, "full", model_list=[]
        )
        path_load = RESOURCES_FOLDER / "load.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        load_components = result.components
        load_connections = result.connections

        assert load_connections == [
            c for c in expected_data.connections if c.component1 == "fr_load"
        ]
        assert load_components == [
            c for c in expected_data.components if c.id == "fr_load"
        ]
        # TODO enrich

    @pytest.mark.parametrize(
        "fr_solar",
        [DATAFRAME_PREPRO_SERIES],
        indirect=True,
    )
    def test_convert_solar_to_component_from_study(self, fr_solar: None):
        # This test is on apply_conversion_template, no need to pass a model_list to the converter constructor
        converter = self._init_converter_from_study(fr_solar, model_list=[])

        path_load = RESOURCES_FOLDER / "solar.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        solar_components = result.components
        solar_connections = result.connections
        solar_fr_component = next(
            (comp for comp in solar_components if comp.id == "fr_solar"), None
        )
        solar_fr_connection = next(
            (conn for conn in solar_connections if conn.component1 == "fr_solar"), None
        )
        expected_solar_connection = PortConnectionsSchema(
            component1="fr_solar",
            port1="balance_port",
            component2="fr_node",
            port2="balance_port",
        )

        expected_solar_components = ComponentSchema(
            id="fr_solar",
            model="antares_legacy_models.renewable",
            scenario_group=None,
            parameters=[
                ComponentParameterSchema(
                    id="nominal_capacity",
                    time_dependent=False,
                    scenario_dependent=False,
                    value=1.0,
                    scenario_group=None,
                ),
                ComponentParameterSchema(
                    id="num_units",
                    time_dependent=False,
                    scenario_dependent=False,
                    value=1.0,
                    scenario_group=None,
                ),
                ComponentParameterSchema(
                    id="available_power",
                    time_dependent=False,
                    scenario_dependent=False,
                    value=1.0,
                    scenario_group=None,
                ),
            ],
            properties=[
                ComponentPropertySchema(id="carrier", value="electricity"),
                ComponentPropertySchema(id="technology", value="solar"),
                ComponentPropertySchema(id="name", value="solar"),
            ],
        )
        assert solar_fr_connection == expected_solar_connection
        assert solar_fr_component == expected_solar_components

    def test_convert_load_to_component_from_study(self, fr_load: None):
        converter = self._init_converter_from_study(fr_load)
        path_load = RESOURCES_FOLDER / "load.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        load_components = result.components
        load_connections = result.connections
        load_fr_component = next(
            (comp for comp in load_components if comp.id == "fr_load"), None
        )
        load_fr_connection = next(
            (conn for conn in load_connections if conn.component1 == "fr_load"), None
        )

        expected_load_connection = PortConnectionsSchema(
            component1="fr_load",
            port1="balance_port",
            component2="fr_node",
            port2="balance_port",
        )
        expected_load_components = ComponentSchema(
            id="fr_load",
            model="antares_legacy_models.load",
            scenario_group=None,
            parameters=[
                ComponentParameterSchema(
                    id="load",
                    time_dependent=False,
                    scenario_dependent=False,
                    value=1.0,
                    scenario_group=None,
                ),
            ],
            properties=[ComponentPropertySchema(id="carrier", value="electricity")],
        )
        assert load_fr_connection == expected_load_connection
        assert load_fr_component == expected_load_components

    @pytest.mark.parametrize(
        "fr_wind",
        [DATAFRAME_PREPRO_SERIES],
        indirect=True,
    )
    def test_convert_wind_to_component_from_study(self, fr_wind: Study):
        converter = self._init_converter_from_study(fr_wind, model_list=[])

        path_load = RESOURCES_FOLDER / "wind.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        wind_components = result.components
        wind_connections = result.connections
        wind_fr_component = next(
            (comp for comp in wind_components if comp.id == "fr_wind"), None
        )
        wind_fr_connection = next(
            (conn for conn in wind_connections if conn.component1 == "fr_wind"), None
        )

        expected_wind_connection = PortConnectionsSchema(
            component1="fr_wind",
            port1="balance_port",
            component2="fr_node",
            port2="balance_port",
        )
        expected_wind_components = ComponentSchema(
            id="fr_wind",
            model="antares_legacy_models.renewable",
            scenario_group=None,
            parameters=[
                ComponentParameterSchema(
                    id="nominal_capacity",
                    time_dependent=False,
                    scenario_dependent=False,
                    value=1.0,
                ),
                ComponentParameterSchema(
                    id="num_units",
                    time_dependent=False,
                    scenario_dependent=False,
                    value=1.0,
                ),
                ComponentParameterSchema(
                    id="available_power",
                    time_dependent=False,
                    scenario_dependent=False,
                    value=1.0,
                ),
            ],
            properties=[
                ComponentPropertySchema(id="carrier", value="electricity"),
                ComponentPropertySchema(id="technology", value="wind"),
                ComponentPropertySchema(id="name", value="wind"),
            ],
        )
        assert wind_fr_connection == expected_wind_connection
        assert wind_fr_component == expected_wind_components

    @pytest.mark.parametrize(
        "fr_wind",
        [
            pd.DataFrame(),  # DataFrame empty
        ],
        indirect=True,
    )
    def test_convert_wind_to_component_empty_file(
        self,
        fr_wind: object,
    ):
        converter = self._init_converter_from_study(fr_wind, model_list=[])

        path_load = RESOURCES_FOLDER / "wind.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        wind_components = result.components
        assert wind_components == []

    @pytest.mark.parametrize(
        "fr_wind",
        [
            pd.DataFrame([0, 0, 0]),  # DataFrame full of 0
        ],
        indirect=True,
    )
    def test_convert_wind_to_component_zero_values(self, fr_wind: int):
        converter = self._init_converter_from_study(fr_wind, model_list=[])

        path_load = RESOURCES_FOLDER / "wind.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        wind_components = result.components
        assert wind_components == []

    @pytest.mark.parametrize(
        "fr_misc_gen",
        [create_dataframe_from_constant(lines=8760, columns=8)],
        indirect=True,
    )
    def test_convert_misc_gen_to_components_from_study(self, fr_misc_gen: Study):
        converter = self._init_converter_from_study(fr_misc_gen, model_list=[])

        path_load = RESOURCES_FOLDER / "misc_gen.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        misc_gen_components = result.components
        misc_gen_connections = result.connections

        expected_misc_gen_connections = [
            PortConnectionsSchema(
                component1=f"fr_{generation_type}",
                port1="balance_port",
                component2="fr_node",
                port2="balance_port",
            )
            for generation_type in [
                "combined_heat_power",
                "biomass",
                "biogas",
                "waste",
                "geothermal",
                "other",
                "pumped_storage_power",
                "rest_world",
            ]
        ]
        expected_misc_gen_components = [
            ComponentSchema(
                id=f"fr_{generation_type}",
                model="antares_legacy_models.miscellaneous_generation",
                parameters=[
                    ComponentParameterSchema(
                        id="available_power",
                        time_dependent=False,
                        scenario_dependent=False,
                        value=1.0,
                    )
                ],
                properties=[
                    ComponentPropertySchema(id="carrier", value="electricity"),
                    ComponentPropertySchema(id="technology", value=generation_type),
                    ComponentPropertySchema(
                        id="miscellaneous_type",
                        value="misc_ndg"
                        if generation_type not in ["pumped_storage_power", "rest_world"]
                        else generation_type,
                    ),
                ],
            )
            for generation_type in [
                "combined_heat_power",
                "biomass",
                "biogas",
                "waste",
                "geothermal",
                "other",
                "pumped_storage_power",
                "rest_world",
            ]
        ]
        assert misc_gen_connections == expected_misc_gen_connections
        assert misc_gen_components == expected_misc_gen_components

    @pytest.mark.parametrize(
        "fr_misc_gen",
        [
            pd.DataFrame(),  # DataFrame empty
        ],
        indirect=True,
    )
    def test_convert_misc_gen_to_components_empty_file(
        self,
        fr_misc_gen: object,
    ):
        converter = self._init_converter_from_study(fr_misc_gen, model_list=[])

        path_load = RESOURCES_FOLDER / "misc_gen.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        misc_gen_components = result.components
        misc_gen_connections = result.connections
        assert misc_gen_components == []
        assert misc_gen_connections == []

    @pytest.mark.parametrize(
        "fr_misc_gen",
        [DATAFRAME_MISC_GEN_CONFIG],
        indirect=True,
    )
    def test_convert_misc_gen_to_components_zero_values(self, fr_misc_gen: int):
        converter = self._init_converter_from_study(fr_misc_gen, model_list=[])

        path_load = RESOURCES_FOLDER / "misc_gen.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        misc_gen_components = result.components
        misc_gen_connections = result.connections

        expected_misc_gen_connections = [
            PortConnectionsSchema(
                component1=f"fr_biomass",
                port1="balance_port",
                component2="fr_node",
                port2="balance_port",
            )
        ]
        expected_misc_gen_components = [
            ComponentSchema(
                id=f"fr_biomass",
                model="antares_legacy_models.miscellaneous_generation",
                parameters=[
                    ComponentParameterSchema(
                        id="available_power",
                        time_dependent=False,
                        scenario_dependent=False,
                        value=1.0,
                    )
                ],
                properties=[
                    ComponentPropertySchema(id="carrier", value="electricity"),
                    ComponentPropertySchema(id="technology", value="biomass"),
                    ComponentPropertySchema(id="miscellaneous_type", value="misc_ndg"),
                ],
            )
        ]
        assert misc_gen_connections == expected_misc_gen_connections
        assert misc_gen_components == expected_misc_gen_components

    @pytest.mark.parametrize(
        "fr_ror",
        [DATAFRAME_PREPRO_SERIES],
        indirect=True,
    )
    def test_convert_ror_to_component_from_study(self, fr_ror: Study):
        converter = self._init_converter_from_study(fr_ror, model_list=[])

        path_load = RESOURCES_FOLDER / "ror.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        ror_components = result.components
        ror_connections = result.connections
        ror_fr_component = next(
            (comp for comp in ror_components if comp.id == "fr_run_of_river"), None
        )
        ror_fr_connection = next(
            (conn for conn in ror_connections if conn.component1 == "fr_run_of_river"),
            None,
        )

        expected_ror_connection = PortConnectionsSchema(
            component1="fr_run_of_river",
            port1="balance_port",
            component2="fr_node",
            port2="balance_port",
        )
        expected_ror_component = ComponentSchema(
            id="fr_run_of_river",
            model="antares_legacy_models.renewable",
            scenario_group=None,
            parameters=[
                ComponentParameterSchema(
                    id="nominal_capacity",
                    time_dependent=False,
                    scenario_dependent=False,
                    value=1.0,
                ),
                ComponentParameterSchema(
                    id="num_units",
                    time_dependent=False,
                    scenario_dependent=False,
                    value=1.0,
                ),
                ComponentParameterSchema(
                    id="available_power",
                    time_dependent=False,
                    scenario_dependent=False,
                    value=1.0,
                ),
            ],
            properties=[
                ComponentPropertySchema(id="carrier", value="electricity"),
                ComponentPropertySchema(id="technology", value="run_of_river"),
                ComponentPropertySchema(id="name", value="run_of_river"),
            ],
        )
        assert ror_fr_connection == expected_ror_connection
        assert ror_fr_component == expected_ror_component

    @pytest.mark.parametrize(
        "fr_ror",
        [
            pd.DataFrame(),  # DataFrame empty
        ],
        indirect=True,
    )
    def test_convert_ror_to_component_empty_file(self, fr_ror: object):
        converter = self._init_converter_from_study(fr_ror, model_list=[])

        path_load = RESOURCES_FOLDER / "ror.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        ror_components = result.components
        assert ror_components == []

    @pytest.mark.parametrize(
        "fr_ror",
        [
            pd.DataFrame([0, 0, 0]),  # DataFrame full of 0
        ],
        indirect=True,
    )
    def test_convert_ror_to_component_zero_values(self, fr_ror: object):
        converter = self._init_converter_from_study(fr_ror, model_list=[])

        path_load = RESOURCES_FOLDER / "ror.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        result = converter.apply_conversion_template(resource_content)
        ror_components = result.components
        assert ror_components == []

    def test_convert_links_to_component(self, local_study_w_links: Study, lib_id: str):
        # This test is on apply_conversion_template, no need to pass a model_list to the converter constructor
        converter = self._init_converter_from_study(local_study_w_links, model_list=[])
        path_load = RESOURCES_FOLDER / "link.yaml"

        with path_load.open() as template:
            resource_content = parse_conversion_template(template)

        # Empty legacy SB, a single series: the capacities are
        # scenario-independent
        result = converter.apply_conversion_template(resource_content)
        links_components = result.components
        links_connections = result.connections

        expected_link_component = [
            ComponentSchema(
                id="fr_it_link",
                model="antares_legacy_models.link",
                scenario_group=None,
                parameters=[
                    ComponentParameterSchema(
                        id="direct_capacity",
                        time_dependent=True,
                        scenario_dependent=False,
                        scenario_group=None,
                        value="direct_capacity_fr_it_link",
                    ),
                    ComponentParameterSchema(
                        id="indirect_capacity",
                        time_dependent=True,
                        scenario_dependent=False,
                        scenario_group=None,
                        value="indirect_capacity_fr_it_link",
                    ),
                    ComponentParameterSchema(
                        id="direct_hurdle_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="indirect_hurdle_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="loop_flow",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                ],
                properties=[
                    ComponentPropertySchema(id="carrier", value="electricity"),
                ],
            ),
            ComponentSchema(
                id="at_fr_link",
                model="antares_legacy_models.link",
                scenario_group=None,
                parameters=[
                    ComponentParameterSchema(
                        id="direct_capacity",
                        time_dependent=True,
                        scenario_dependent=False,
                        scenario_group=None,
                        value="direct_capacity_at_fr_link",
                    ),
                    ComponentParameterSchema(
                        id="indirect_capacity",
                        time_dependent=True,
                        scenario_dependent=False,
                        scenario_group=None,
                        value="indirect_capacity_at_fr_link",
                    ),
                    ComponentParameterSchema(
                        id="direct_hurdle_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="indirect_hurdle_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="loop_flow",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                ],
                properties=[
                    ComponentPropertySchema(id="carrier", value="electricity"),
                ],
            ),
            ComponentSchema(
                id="at_it_link",
                model="antares_legacy_models.link",
                scenario_group=None,
                parameters=[
                    ComponentParameterSchema(
                        id="direct_capacity",
                        time_dependent=True,
                        scenario_dependent=False,
                        scenario_group=None,
                        value="direct_capacity_at_it_link",
                    ),
                    ComponentParameterSchema(
                        id="indirect_capacity",
                        time_dependent=True,
                        scenario_dependent=False,
                        scenario_group=None,
                        value="indirect_capacity_at_it_link",
                    ),
                    ComponentParameterSchema(
                        id="direct_hurdle_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="indirect_hurdle_cost",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                    ComponentParameterSchema(
                        id="loop_flow",
                        time_dependent=False,
                        scenario_dependent=False,
                        scenario_group=None,
                        value=0.0,
                    ),
                ],
                properties=[
                    ComponentPropertySchema(id="carrier", value="electricity"),
                ],
            ),
        ]

        expected_link_connections = [
            PortConnectionsSchema(
                component1="at_fr_link",
                port1="in_port",
                component2="at_node",
                port2="balance_port",
            ),
            PortConnectionsSchema(
                component1="at_fr_link",
                port1="out_port",
                component2="fr_node",
                port2="balance_port",
            ),
            PortConnectionsSchema(
                component1="at_it_link",
                port1="in_port",
                component2="at_node",
                port2="balance_port",
            ),
            PortConnectionsSchema(
                component1="at_it_link",
                port1="out_port",
                component2="it_node",
                port2="balance_port",
            ),
            PortConnectionsSchema(
                component1="fr_it_link",
                port1="in_port",
                component2="fr_node",
                port2="balance_port",
            ),
            PortConnectionsSchema(
                component1="fr_it_link",
                port1="out_port",
                component2="it_node",
                port2="balance_port",
            ),
        ]
        assert sorted(links_components, key=lambda x: x.id) == sorted(
            expected_link_component, key=lambda x: x.id
        )
        assert links_connections == expected_link_connections

    @staticmethod
    def _match_area_pattern(object, param_values: dict[str, str], pattern: str) -> any:
        if isinstance(object, dict):
            return {
                TestConverter._match_area_pattern(
                    k, param_values, pattern
                ): TestConverter._match_area_pattern(v, param_values, pattern)
                for k, v in object.items()
            }
        elif isinstance(object, list):
            return [
                TestConverter._match_area_pattern(elem, param_values, pattern)
                for elem in object
            ]
        elif isinstance(object, str):
            return object.replace(pattern, param_values)
        else:
            return object

    def test_convert_binding_constraints_to_component(self, tmp_path: Path):
        local_path = Path(__file__).parent / "resources" / LOCAL_PATH

        output_path = local_path / "reference.yaml"
        with open(output_path) as system_file:
            expected_data = parse_yaml_system(system_file)

        input_path = tmp_path / "input" / LOCAL_PATH
        output_path = tmp_path / "output" / LOCAL_PATH
        shutil.copytree(local_path, input_path)

        # This test is on apply_conversion_template, no need to pass a model_list to the converter constructor
        converter = self._init_converter_from_path(
            input_path, output_path, "full", model_list=[]
        )
        path_cc = RESOURCES_FOLDER / "battery.yaml"

        with path_cc.open() as template:
            bc_data = parse_conversion_template(template)
        result = converter.apply_conversion_template(bc_data)
        binding_components = result.components
        binding_connections = result.connections
        area_connections = result.area_connections

        assert area_connections == []
        assert binding_connections == [
            c for c in expected_data.connections if c.component1 == "fr_battery"
        ]
        assert binding_components == [
            c for c in expected_data.components if c.id == "fr_battery"
        ]
        # TODO enrich

    def test_hybrid_convert_study_path_to_input_study(self, tmp_path: Path):
        local_path = Path(__file__).parent / "resources" / LOCAL_PATH

        output_path = local_path / "reference_hybrid.yaml"
        with open(output_path) as system_file:
            expected_data = parse_yaml_system(system_file, HybridSystemSchema)

        model_list: list = ["battery"]

        input_path = tmp_path / "input" / LOCAL_PATH
        output_path = tmp_path / "output" / LOCAL_PATH
        shutil.copytree(local_path, input_path)

        converter = self._init_converter_from_path(
            input_path, output_path, "hybrid", MODEL_LIST_WITH_BASE, model_list
        )
        thermal_cluster_filepath = (
            converter.output_folder
            / "input"
            / "thermal"
            / "clusters"
            / "z_batteries"
            / "list.ini"
        )
        bc_filepath = (
            converter.output_folder
            / "input"
            / "bindingconstraints"
            / "bindingconstraints.ini"
        )
        links_filepath = (
            converter.output_folder / "input" / "links" / "fr" / "properties.ini"
        )
        assert thermal_cluster_filepath.stat().st_size > 0
        assert bc_filepath.stat().st_size > 0
        assert links_filepath.stat().st_size > 0
        obtained_data, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )
        # The legacy objects are deleted by process_all()
        converter.process_all()

        # Check files have been correctly deleted
        thermal_cluster_filepath = (
            converter.output_folder
            / "input"
            / "thermal"
            / "clusters"
            / "z_batteries"
            / "list.ini"
        )
        bc_filepath = (
            converter.output_folder
            / "input"
            / "bindingconstraints"
            / "bindingconstraints.ini"
        )
        links_filepath = (
            converter.output_folder / "input" / "links" / "fr" / "properties.ini"
        )
        assert thermal_cluster_filepath.stat().st_size == 0
        assert bc_filepath.stat().st_size == 0
        assert links_filepath.stat().st_size == 0
        # TODO check folder data-models is present

        assert obtained_data.components == expected_data.components
        assert obtained_data.area_connections == expected_data.area_connections

    def test_hybrid_component_ids(self, fr_load: Study):
        # The legacy load is blanked, not deleted: it keeps its id in the study,
        # so the GEMS load gets the suffix. The legacy thermal cluster is
        # deleted: the GEMS thermal cluster keeps the legacy id.
        converter = self._init_converter_from_study(
            fr_load, model_list=["load", "thermal"], mode="hybrid"
        )
        system, _ = converter.system_and_scenario_groups(
            converter.load_and_check_templates()
        )

        assert sorted(c.id for c in system.components) == [
            "fr_load_gems",
            "fr_thermal_gaz",
        ]
        assert sorted(c.component for c in system.area_connections) == [
            "fr_load_gems",
            "fr_thermal_gaz",
        ]

    @pytest.mark.parametrize("mode", ["full", "hybrid"])
    @pytest.mark.parametrize("model_name", sorted(MODEL_NAME_TO_FILE_NAME))
    def test_component_id_suffix(
        self, local_study_w_areas: Study, mode: str, model_name: str
    ):
        # Only the area-level legacy objects are blanked, not deleted
        blanked_models = {"load", "solar", "wind", "misc_gen", "ror", "hydro"}
        converter = self._init_converter_from_study(
            local_study_w_areas, model_list=[], mode=mode
        )
        template_path = RESOURCES_FOLDER / MODEL_NAME_TO_FILE_NAME[model_name]
        with template_path.open() as template:
            conversion_template = parse_conversion_template(template)

        expected = "_gems" if mode == "hybrid" and model_name in blanked_models else ""
        assert converter._component_id_suffix(conversion_template) == expected

    def test_hybrid_cluster_in_binding_constraint(self, local_study_w_thermal: Study):
        # The legacy cluster cannot be deleted: it would be counted twice, and
        # Antares would reject the GEMS component that reuses its id.
        local_study_w_thermal.create_binding_constraint(
            name="bc_gaz",
            properties=BindingConstraintProperties(),
            terms=[
                ConstraintTerm(data=ClusterData(area="fr", cluster="gaz"), weight=1)
            ],
        )
        converter = self._init_converter_from_study(
            local_study_w_thermal, model_list=["thermal"], mode="hybrid"
        )

        with pytest.raises(ValueError, match="'gaz'.*\n.*'bc_gaz'"):
            converter.process_all()

    def test_templates_match_library_models(self, local_study_w_areas: Study):
        converter = self._init_converter_from_study(local_study_w_areas)
        check_converted_models_are_in_libs(
            load_conversion_templates(converter.models_to_convert), converter.lib_paths
        )

    def test_template_with_unknown_parameter(self, local_study_w_areas: Study):
        converter = self._init_converter_from_study(
            local_study_w_areas, model_list=["link"]
        )
        templates = load_conversion_templates(converter.models_to_convert)
        link_component = templates["link"].components[0]
        parameters = [
            param.model_copy(update={"id": "direct_capasity"})
            if param.id == "direct_capacity"
            else param
            for param in link_component.parameters
        ]
        templates["link"] = templates["link"].model_copy(
            update={
                "components": [
                    link_component.model_copy(update={"parameters": parameters})
                ]
            }
        )

        prefix = (
            "- template 'link', component '${link}_link',"
            " model 'antares_legacy_models.link': "
        )
        with pytest.raises(ValueError) as error:
            check_converted_models_are_in_libs(templates, converter.lib_paths)
        assert prefix + "unknown parameter(s) ['direct_capasity']" in str(error.value)
        assert prefix + "missing parameter(s) ['direct_capacity']" in str(error.value)

    def test_template_with_missing_property(self, local_study_w_areas: Study):
        converter = self._init_converter_from_study(
            local_study_w_areas, model_list=["thermal"]
        )
        templates = load_conversion_templates(converter.models_to_convert)
        thermal_component = templates["thermal"].components[0]
        properties = [
            prop for prop in thermal_component.properties if prop.id != "carrier"
        ]
        templates["thermal"] = templates["thermal"].model_copy(
            update={
                "components": [
                    thermal_component.model_copy(update={"properties": properties})
                ]
            }
        )

        with pytest.raises(ValueError) as error:
            check_converted_models_are_in_libs(templates, converter.lib_paths)
        assert str(error.value).endswith(
            "- template 'thermal', component '${area}_thermal_${thermal}',"
            " model 'antares_legacy_models.thermal': missing property(s) ['carrier']"
        )

    @pytest.mark.parametrize("mode", ["full", "hybrid"])
    def test_optim_config_generated(self, tmp_path: Path, mode: str):
        local_path = Path(__file__).parent / "resources" / LOCAL_PATH
        input_path = tmp_path / "input" / LOCAL_PATH
        shutil.copytree(local_path, input_path)

        converter = self._init_converter_from_path(
            input_path,
            tmp_path / "output" / LOCAL_PATH,
            mode,
            MODEL_LIST_WITH_BASE,
            ["battery"],
        )
        converter.process_all()

        assert converter.output_optim_config_path.read_text() == "models: []\n"

    def test_hybrid_existing_optim_config_kept(self, tmp_path: Path):
        local_path = Path(__file__).parent / "resources" / LOCAL_PATH
        input_path = tmp_path / "input" / LOCAL_PATH
        shutil.copytree(local_path, input_path)
        optim_config = "models: [] # user settings\n"
        (input_path / "input" / "optim-config.yml").write_text(optim_config)

        converter = self._init_converter_from_path(
            input_path,
            tmp_path / "output" / LOCAL_PATH,
            "hybrid",
            MODEL_LIST_WITH_BASE,
            ["battery"],
        )
        converter.process_all()

        assert converter.output_optim_config_path.read_text() == optim_config

    @pytest.mark.parametrize(
        "mode, schema", [("full", SystemSchema), ("hybrid", HybridSystemSchema)]
    )
    def test_dumped_system_yaml_has_no_python_tags(
        self, tmp_path: Path, mode: str, schema: type[SystemSchema]
    ):
        local_path = Path(__file__).parent / "resources" / LOCAL_PATH
        input_path = tmp_path / "input" / LOCAL_PATH
        shutil.copytree(local_path, input_path)

        converter = self._init_converter_from_path(
            input_path,
            tmp_path / "output" / LOCAL_PATH,
            mode,
            MODEL_LIST_WITH_BASE,
            ["battery"],
        )
        converter.process_all()

        raw_yaml = converter.output_system_path.read_text(encoding="utf-8")
        assert "!!python" not in raw_yaml
        # The converter never sets an integer strategy, so the default must not be written
        assert "integer-strategy" not in raw_yaml
        # GemsPy reads the system with yaml.safe_load
        with converter.output_system_path.open(encoding="utf-8") as system_file:
            parse_yaml_system(system_file, schema)

    def test_convert_study_path_to_input_study(self, tmp_path: Path):
        local_path = Path(__file__).parent / "resources" / LOCAL_PATH
        ref_path = local_path / "reference.yaml"
        input_path = tmp_path / "input"
        output_path = tmp_path / "output"
        shutil.copytree(local_path, input_path)
        converter = self._init_converter_from_path(
            input_path,
            output_path,
            "full",
            MODEL_LIST_WITH_BASE,
            model_list=[
                model for model in MODEL_NAME_TO_FILE_NAME.keys() if model != "hydro"
            ],
        )
        obtained_sys, _ = converter.system_and_scenario_groups(
            exclude_battery_artefacts(converter.load_and_check_templates())
        )
        with open(ref_path) as system_file:
            expected_sys = parse_yaml_system(system_file)
        assert obtained_sys.components == expected_sys.components

    def test_multiply_operation(self):
        operation = Operation(multiply_by=2)
        assert operation.execute(10) == 20

        operation = Operation(multiply_by="factor")
        preprocessed_values = {"factor": 5}
        assert operation.execute(10, preprocessed_values) == 50

        operation = Operation(multiply_by=2)
        df = pd.Series([1, 2, 3, 4, 5, 6])
        assert operation.execute(df).all() == pd.Series([2, 4, 6, 8, 10, 12]).all()

    def test_divide_operation(self):
        operation = Operation(divide_by=2)
        assert operation.execute(10) == 5

        operation = Operation(divide_by="divisor")
        preprocessed_values = {"divisor": 2}
        assert operation.execute(10, preprocessed_values) == 5

        operation = Operation(divide_by=2)
        df = pd.Series([1, 2, 3, 4, 5, 6])
        assert operation.execute(df).all() == pd.Series([0.5, 1, 1.5, 2, 2.5, 3]).all()

    def test_max_operation(self):
        operation = Operation(type="max")
        assert operation.execute([1, 2, 3, 4, 5]) == 5.0

        df = pd.Series([1, 2, 3, 4, 5, 6])
        assert operation.execute(df) == 6.0

        # The maximum over all the columns of a matrix
        assert operation.execute(pd.DataFrame([[1, 7], [3, 4]])) == 7.0

    def test_calculate_value_series_with_nan_is_not_constant(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # NaN counts as a value: [nan, 5, 5] is written as a series, not a scalar
        series = [np.nan, 5.0, 5.0]
        preprocessor = ModelConversionPreprocessor(
            study=None, mode=ConversionMode.FULL, output_folder=tmp_path  # type: ignore[arg-type]
        )
        preprocessor.param_id = "load"
        monkeypatch.setattr(
            preprocessor, "_raw_value", lambda obj: pd.DataFrame(series)
        )
        value = ConversionValue(
            object_properties=ObjectProperties(type="load", area="fr")
        )

        assert preprocessor.calculate_value(value, "fr_load") == "load_fr_load"
        written = pd.read_csv(
            tmp_path / "input" / "data-series" / "load_fr_load.tsv",
            sep="\t",
            header=None,
        )
        assert written[0].to_numpy() == pytest.approx(series, nan_ok=True)

    def test_missing_preprocessed_value(self):
        operation = Operation(multiply_by="missing_key")
        with pytest.raises(ValueError):
            operation.execute(10, {})

    def test_missing_operation(self):
        operation = Operation()
        with pytest.raises(ValueError):
            operation.execute(10)

    def test_series_operand_rejected(
        self, local_study_w_thermal: Study, tmp_path: Path
    ):
        # An operand read from the study must be a scalar, not a time series
        cluster = {"type": "thermal", "area": "fr", "cluster": "gaz"}
        value = ConversionValue(
            object_properties=ObjectProperties(
                **cluster, field="prepro_modulation_matrix"
            ),
            column=0,
            operation=Operation(
                multiply_by=ObjectProperties(**cluster, field="thermal_series")
            ),
        )
        mp = ModelConversionPreprocessor(
            local_study_w_thermal, ConversionMode.FULL, tmp_path
        )
        with pytest.raises(ValueError, match="must be a scalar"):
            mp.convert_param_value("generation_cost", value, "c")


def _battery_converter(
    study_path: Path, output_path: Path, mode: str = "hybrid", **kwargs
) -> AntaresStudyConverter:
    return AntaresStudyConverter(
        study_input=study_path,
        logger=Logger(__name__, str(study_path)),
        mode=mode,
        output_path=output_path,
        lib_paths=MODEL_LIST_WITH_BASE,
        models_to_convert=["battery"],
        **kwargs,
    )


def test_hybrid_copy_minimal(tmp_path: Path):
    source = tmp_path / "input" / LOCAL_PATH
    shutil.copytree(Path(__file__).parent / "resources" / LOCAL_PATH, source)
    for folder in ["output/run", "logs", "user/foo"]:
        (source / folder).mkdir(parents=True, exist_ok=True)
    (source / "parameters.yml").touch()

    copy = tmp_path / "output" / "x_hybrid"
    converter = _battery_converter(source, copy, copy_all=False)
    converter.process_all()

    assert converter.output_folder == copy
    assert (copy / "input" / "system.yml").is_file()
    assert (copy / "parameters.yml").is_file()
    for skipped in ["output", "logs", "user/foo"]:
        assert not (copy / skipped).exists()
    # user/expansion (Xpansion configuration) is kept
    assert _minimal_study_ignore(
        source, str(source / "user"), ["foo", "expansion"]
    ) == {"foo"}


def _files(folder: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("output", [".", "input", ".."])
@pytest.mark.parametrize("mode", ["full", "hybrid"])
def test_source_study_never_overwritten(
    tmp_path: Path, mode: str, output: str, overwrite: bool
):
    # The output is the source study, a folder of it, or its parent
    source = tmp_path / "studies" / LOCAL_PATH
    shutil.copytree(Path(__file__).parent / "resources" / LOCAL_PATH, source)
    before = _files(tmp_path)
    message = "cannot be overwritten" if overwrite else "is not empty"
    with pytest.raises(ValueError, match=message):
        _battery_converter(source, source / output, mode, overwrite=overwrite)
    assert _files(tmp_path) == before


def test_hybrid_copy_inside_source_raises(tmp_path: Path):
    source = tmp_path / LOCAL_PATH
    shutil.copytree(Path(__file__).parent / "resources" / LOCAL_PATH, source)
    with pytest.raises(ValueError, match="inside the source study"):
        _battery_converter(source, source / "hybrid")


@pytest.mark.parametrize("mode", ["full", "hybrid"])
def test_convert_again_needs_overwrite(tmp_path: Path, mode: str):
    source = tmp_path / "input" / LOCAL_PATH
    shutil.copytree(Path(__file__).parent / "resources" / LOCAL_PATH, source)
    output = tmp_path / "output"
    _battery_converter(source, output, mode).process_all()
    stale = output / "input" / "data-series" / "modeler-scenariobuilder.dat"
    stale.write_text("my_group, 0 = 1")

    with pytest.raises(ValueError, match="is not empty"):
        _battery_converter(source, output, mode)
    # An input of the conversion is not deleted
    with pytest.raises(ValueError, match="cannot be overwritten"):
        _battery_converter(
            source, output, mode, overwrite=True, modeler_scenario_builder_file=stale
        )
    assert stale.read_text() == "my_group, 0 = 1"

    _battery_converter(source, output, mode, overwrite=True).process_all()
    assert (output / "input" / "system.yml").is_file()
    assert not stale.exists() or "my_group" not in stale.read_text()

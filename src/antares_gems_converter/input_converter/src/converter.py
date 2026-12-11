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
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from antares.craft.model.scenario_builder import ScenarioBuilder
from antares.craft.model.study import Study, read_study_local

from antares_gems_converter.input_converter.src.checks import (
    check_converted_models_are_in_libs,
)
from antares_gems_converter.input_converter.src.config import (
    BLANKED_LEGACY_OBJECT_TYPES,
    MATRIX_TYPES,
    MODEL_NAME_TO_FILE_NAME,
)
from antares_gems_converter.input_converter.src.data_preprocessing.data_classes import (
    ConversionMode,
)
from antares_gems_converter.input_converter.src.data_preprocessing.preprocessing import (
    ModelConversionPreprocessor,
)
from antares_gems_converter.input_converter.src.deletion import delete_legacy_objects
from antares_gems_converter.input_converter.src.optim_config import (
    OPTIM_CONFIG_FILE,
    write_optim_config,
)
from antares_gems_converter.input_converter.src.parsing import (
    ComponentConversionConfig,
    ConversionTemplate,
    ObjectProperties,
    TemplateInstance,
)
from antares_gems_converter.input_converter.src.scenario_builder import (
    copy_scenario_builder_file,
    read_year_ts,
    write_scenario_builder_file,
)
from antares_gems_converter.input_converter.src.templates import (
    check_include_matches_study,
    load_conversion_templates,
    study_objects,
)
from antares_gems_converter.input_converter.src.utils import (
    dump_to_yaml,
    resolve_path,
)
from gems_craft.study.parsing import (
    ComponentParameterSchema,
    ComponentPropertySchema,
    ComponentSchema,
    PortConnectionsSchema,
    SystemSchema,
)
from gems_craft_hybrid.study.parsing import AreaConnectionsSchema, HybridSystemSchema

LIBS_FOLDER = "model-libraries"
SERIES_FOLDER = "data-series"
# Antares >= 10.2 gives legacy objects the same ids as the templates (e.g.
# <area>_thermal_<cluster>, <area>_load) and rejects GEMS components that reuse
# the id of a legacy object still in the study. Hybrid mode deletes the replaced
# clusters and links, so their GEMS components keep the legacy id, but it only
# blanks area-level objects: the GEMS components replacing them get this suffix.
HYBRID_COMPONENT_ID_SUFFIX = "_gems"

# TODO: Move all global variables in a config class, that is used in AntaresStudyConverter constructor


@dataclass
class SystemFragment:
    """Part of the output system: what one or more converted templates add to it."""

    components: list[ComponentSchema] = field(default_factory=list)
    connections: list[PortConnectionsSchema] = field(default_factory=list)
    area_connections: list[AreaConnectionsSchema] = field(default_factory=list)
    # {scenario group: {year: ts index}}, written to modeler-scenariobuilder.dat
    group_data: dict[str, dict[int, int]] = field(default_factory=dict)
    # Hybrid mode: legacy objects replaced by the components, to delete
    legacy_objects: list[ObjectProperties] = field(default_factory=list)

    def merge(self, other: "SystemFragment") -> None:
        self.components.extend(other.components)
        self.connections.extend(other.connections)
        self.area_connections.extend(other.area_connections)
        self.group_data.update(other.group_data)
        self.legacy_objects.extend(other.legacy_objects)


class AntaresStudyConverter:
    def __init__(
        self,
        study_input: Union[Path, Study],
        logger: logging.Logger,
        mode: str = "full",
        output_folder: Path = Path("/tmp/"),
        period: Optional[int] = None,
        lib_paths: Optional[list[str]] = None,
        models_to_convert: Optional[list[str]] = None,
        modeler_scenario_builder_file: Optional[Path] = None,
        external_data_folder: Optional[Union[Path, str]] = None,
    ):
        """
        Initialize processor
        """
        self.logger = logger
        # Where templates read external-data files
        self.external_data_folder = (
            Path(external_data_folder) if external_data_folder is not None else None
        )
        self.period: int = period if period else 168
        self.lib_paths: list[str] = lib_paths if lib_paths else []
        self.modeler_scenario_builder_file = modeler_scenario_builder_file
        try:
            self.mode = ConversionMode(mode)
        except ValueError:
            raise ValueError(
                f"Invalid conversion mode: {mode}, possible values are {[conv_mode.value for conv_mode in ConversionMode]}"
            )

        self.models_to_convert = list(
            models_to_convert
            if models_to_convert is not None
            else [m for m in MODEL_NAME_TO_FILE_NAME.keys() if m != "area"]
        )
        if self.mode == ConversionMode.FULL and "area" not in self.models_to_convert:
            self.logger.warning(
                "'area' is not in models_to_convert but conversion mode is 'full': adding it automatically."
            )
            self.models_to_convert.append("area")
        if self.mode == ConversionMode.HYBRID and "area" in self.models_to_convert:
            self.logger.warning(
                "'area' is in models_to_convert but conversion mode is 'hybrid': removing it automatically."
            )
            self.models_to_convert.remove("area")

        # TODO: The logic is still too complicated, needs more refacto / to understand why thermal preprocessing sometimes needs different paths
        study_input_path = (
            study_input.path.stem
            if isinstance(study_input, Study)
            else study_input.stem
        )
        self.output_folder = output_folder / study_input_path

        if self.mode == ConversionMode.HYBRID:
            # In hybrid mode, the output is the input study from which we replace converted components by Gems ones, hence we copy the original study
            shutil.copytree(
                study_input.path if isinstance(study_input, Study) else study_input,
                self.output_folder,
                dirs_exist_ok=True,
            )
            if isinstance(study_input, Path):
                study_input = self.output_folder
        else:
            # In full mode, the output is a full Gems study so no need to copy the original study, we start "from scratch"
            self.output_folder.mkdir(parents=True, exist_ok=True)

        if isinstance(study_input, Study):
            # We have a different way of managing thermal preprocessing files, because in this case we want to modify the study_path.
            # But in the same moment we dont want the preprocessing files in the modified study_path
            study_input.path = self.output_folder
            self.study = study_input
        else:
            self.study = read_study_local(resolve_path(study_input))
        self.output_system_path = self.output_folder / "input" / "system.yml"
        self.output_optim_config_path = self.output_folder / "input" / OPTIM_CONFIG_FILE
        self.areas = self.study.get_areas()
        self.legacy_objects: list[ObjectProperties] = []

    def _convert_instance(
        self,
        instance: TemplateInstance,
        year_ts: dict[int, int] | None,
        id_suffix: str,
        mp: ModelConversionPreprocessor,
        fragment: SystemFragment,
    ) -> None:
        """Add to `fragment` what `instance` converts its study object to.

        Components get their scenario group only when the legacy SB has
        entries for the object (`year_ts`: {year: ts index}, None when there
        is no SB information). When it has none, Antares draws the series at
        random: a ValueError is raised if the object has several series, else
        its parameters are made scenario-independent. Components of a matrix
        type whose time series are empty or all zeros are skipped, with their
        connections.
        """
        skipped_components: set[str] = set()
        for comp in instance.components:
            scenario_group = None
            scenario_independent = False
            if comp.scenario_group is not None and year_ts:
                # " / " in group names comes from link IDs (e.g. "at / fr")
                scenario_group = comp.scenario_group.replace(" / ", "_")
                fragment.group_data[scenario_group] = year_ts
            elif comp.scenario_group is not None and year_ts is not None:
                num_series = max(
                    (
                        mp.num_series(param.value)
                        for param in comp.parameters
                        if param.scenario_dependent
                    ),
                    default=1,
                )
                if num_series > 1:
                    raise ValueError(
                        f"Legacy scenario builder of {comp.id} has no entry while "
                        f"it has {num_series} time series: Antares draws them at "
                        "random, which GEMS cannot reproduce. Set all MC years."
                    )
                scenario_independent = True
            if instance.name in MATRIX_TYPES and not all(
                mp.check_timeseries_validity(param.value) for param in comp.parameters
            ):
                skipped_components.add(comp.id)
                continue
            fragment.components.append(
                self._component_schema(
                    comp,
                    instance.model,
                    scenario_group,
                    id_suffix,
                    mp,
                    scenario_independent,
                    year_ts,
                )
            )

        if self.mode == ConversionMode.HYBRID:
            for area_connection in instance.area_connections:
                if area_connection.component in skipped_components:
                    continue
                fragment.area_connections.append(
                    AreaConnectionsSchema(
                        component=self._output_component_id(
                            area_connection.component, id_suffix
                        ),
                        port=area_connection.port,
                        area=area_connection.area,
                    )
                )
            fragment.legacy_objects.extend(
                item.object_properties for item in instance.legacy_objects_to_delete
            )
        else:
            for connection in instance.connections:
                if skipped_components & {connection.component1, connection.component2}:
                    continue
                fragment.connections.append(
                    PortConnectionsSchema(
                        component1=self._output_component_id(
                            connection.component1, id_suffix
                        ),
                        port1=connection.port1,
                        component2=self._output_component_id(
                            connection.component2, id_suffix
                        ),
                        port2=connection.port2,
                    )
                )

    def _component_schema(
        self,
        comp: ComponentConversionConfig,
        model: str,
        scenario_group: Optional[str],
        id_suffix: str,
        mp: ModelConversionPreprocessor,
        scenario_independent: bool = False,
        year_ts: dict[int, int] | None = None,
    ) -> ComponentSchema:
        """The GEMS component, its parameter and property values read from
        the study (time series are written to the data series folder).
        A parameter whose value is a number (e.g. a constant series written as
        a scalar) depends on neither time nor scenario.
        `scenario_independent` makes all its parameters scenario-independent.
        `year_ts` gives the series numbers of `scenario_group`."""
        parameters = []
        for param in comp.parameters:
            value = mp.convert_param_value(
                param.id,
                param.value,
                comp.id,
                param.time_dependent,
                param.scenario_dependent,
            )
            is_series = isinstance(value, str)
            if (
                is_series
                and param.scenario_dependent
                and not scenario_independent
                and param.value.external_data is not None
            ):
                self._check_external_columns(
                    comp.id,
                    param.value.external_data.file,
                    mp.num_series(param.value),
                    year_ts if scenario_group is not None else None,
                )
            parameters.append(
                ComponentParameterSchema(
                    id=param.id,
                    time_dependent=param.time_dependent and is_series,
                    scenario_dependent=param.scenario_dependent
                    and is_series
                    and not scenario_independent,
                    value=value,
                )
            )
        return ComponentSchema(
            id=self._output_component_id(comp.id, id_suffix),
            model=model,
            scenario_group=scenario_group,
            parameters=parameters,
            properties=[
                ComponentPropertySchema(
                    id=prop.id,
                    value=str(mp.convert_param_value(prop.id, prop.value, comp.id)),
                )
                for prop in comp.properties
            ]
            or None,
        )

    def _check_external_columns(
        self,
        component_id: str,
        file: str,
        columns: int,
        year_ts: dict[int, int] | None,
    ) -> None:
        """Raise a ValueError if the external series `file` has fewer columns
        than GEMS reads: the largest series number of the group's legacy SB
        entries (`year_ts`, numbered from 1), else one per MC year."""
        if year_ts:
            required = max(year_ts.values())
            reason = "the largest series number of its legacy scenario builder"
        else:
            required = self.study.get_settings().general_parameters.nb_years
            reason = "one per MC year, as it has no scenario group"
        if columns < required:
            raise ValueError(
                f"Component {component_id}: external-data '{file}' has {columns} "
                f"columns, {required} needed ({reason})"
            )

    def _component_id_suffix(self, conversion_template: ConversionTemplate) -> str:
        # In hybrid mode, a blanked (not deleted) legacy object stays in the study
        # under the id that the GEMS components replacing it would have.
        if self.mode == ConversionMode.HYBRID and any(
            item.object_properties.type in BLANKED_LEGACY_OBJECT_TYPES
            for item in conversion_template.legacy_objects_to_delete
        ):
            return HYBRID_COMPONENT_ID_SUFFIX
        return ""

    @staticmethod
    def _output_component_id(component_id: str, suffix: str) -> str:
        # " / " in component ids comes from link IDs (e.g. "at / fr") — normalize to "_".
        return component_id.replace(" / ", "_") + suffix

    def apply_conversion_template(
        self,
        conversion_template: ConversionTemplate,
        legacy_sb: ScenarioBuilder | None = None,
    ) -> SystemFragment:
        """Convert the study objects that `conversion_template` is
        instantiated for (see `study_objects`); `legacy_sb` gives the scenario
        groups.

        In hybrid mode, the fragment also lists the legacy objects to delete.
        """
        fragment = SystemFragment()
        model_preprocessor = ModelConversionPreprocessor(
            self.study, self.mode, self.output_folder, self.external_data_folder
        )
        id_suffix = self._component_id_suffix(conversion_template)
        try:
            for study_object in study_objects(
                conversion_template, self.study, self.areas, self.logger
            ):
                instance = conversion_template.instantiate(study_object.substitutions())
                year_ts = read_year_ts(
                    legacy_sb, conversion_template.name, study_object
                )
                self._convert_instance(
                    instance, year_ts, id_suffix, model_preprocessor, fragment
                )
        except (KeyError, FileNotFoundError) as e:
            # Not raised: a template is applied to every area, so the battery
            # template fails on any area without the battery artefact (e.g. a
            # study with no battery, while battery is converted by default).
            # This also stops the model's conversion at the first such area.
            self.logger.error(
                f"Error while converting model '{conversion_template.name}' to "
                f"component list: {e!r}. Please check the model configuration file."
            )
        return fragment

    def _copy_libs_to_model_librairies(self) -> None:
        # Retrieve library files and put it in the output study (as fro now libs must be contained in modeler studies)
        dest_dir = self.output_folder / "input" / LIBS_FOLDER
        dest_dir.mkdir(parents=True, exist_ok=True)
        for path in self.lib_paths:
            shutil.copy2(path, dest_dir)

    def _create_dataseries_dir(self) -> None:
        dest_dir = self.output_folder / "input" / SERIES_FOLDER
        dest_dir.mkdir(parents=True, exist_ok=True)

    def load_and_check_templates(self) -> dict[str, ConversionTemplate]:
        """Load the templates of `models_to_convert` and check them against
        the libraries and the study: an entry of `include` that matches nothing
        fails before anything is converted."""
        model_conversion_templates = load_conversion_templates(self.models_to_convert)
        check_converted_models_are_in_libs(model_conversion_templates, self.lib_paths)
        for conversion_template in model_conversion_templates.values():
            check_include_matches_study(conversion_template, self.study, self.areas)
        return model_conversion_templates

    def system_and_scenario_groups(
        self,
        model_conversion_templates: dict[str, ConversionTemplate],
    ) -> tuple[SystemSchema | HybridSystemSchema, dict[str, dict[int, int]]]:
        """Convert the study to a GEMS system, and return it with the scenario
        groups of its components: {scenario group: {year: ts index}}.

        In hybrid mode, also record the legacy objects to delete in
        `self.legacy_objects`.
        """
        # Read the legacy SB once and pass it to every model conversion
        legacy_sb = self.study.get_scenario_builder()
        converted = SystemFragment()
        for conversion_template in model_conversion_templates.values():
            self.logger.info(
                f"Converting components of model {conversion_template.name}..."
            )
            converted.merge(
                self.apply_conversion_template(conversion_template, legacy_sb)
            )
        self.legacy_objects = converted.legacy_objects
        # Two templates, or two ids equal once " / " is replaced (links a / b_c
        # and a_b / c), would give one component id twice
        component_ids = Counter(component.id for component in converted.components)
        if duplicates := sorted(id_ for id_, n in component_ids.items() if n > 1):
            raise ValueError(
                f"Duplicate component ids in the converted system: {duplicates}"
            )

        if self.mode == ConversionMode.HYBRID:
            system = HybridSystemSchema(
                id=self.study.name,
                components=converted.components,
                connections=converted.connections or None,
                area_connections=converted.area_connections or None,
            )
            # exclude_unset keeps defaults (e.g. integer_strategy) unset, so they are not dumped
            data = system.model_dump(exclude_none=True, exclude_unset=True)
            return HybridSystemSchema(**data), converted.group_data
        system = SystemSchema(
            id=self.study.name,
            components=converted.components,
            connections=converted.connections or None,
        )
        data = system.model_dump(exclude_none=True, exclude_unset=True)
        return SystemSchema(**data), converted.group_data

    def process_all(self) -> None:
        self._copy_libs_to_model_librairies()
        series_folder = self.output_folder / "input" / SERIES_FOLDER
        # Copy a pre-existing modeler SB file if one was provided (skips auto-generation below)
        if self.modeler_scenario_builder_file:
            copy_scenario_builder_file(
                self.modeler_scenario_builder_file, series_folder, self.logger
            )
        self._create_dataseries_dir()

        system, scenario_groups = self.system_and_scenario_groups(
            self.load_and_check_templates()
        )

        # Auto-generate modeler-scenariobuilder.dat only when no file was provided and there is SB data
        if not self.modeler_scenario_builder_file and scenario_groups:
            write_scenario_builder_file(scenario_groups, series_folder, self.logger)

        if self.mode == ConversionMode.HYBRID:
            delete_legacy_objects(
                self.study, self.areas, self.legacy_objects, self.logger
            )

        self.logger.info("Dumping input system into yaml file...")
        dump_to_yaml(model=system, output_path=self.output_system_path)
        write_optim_config(self.output_optim_config_path, self.logger)

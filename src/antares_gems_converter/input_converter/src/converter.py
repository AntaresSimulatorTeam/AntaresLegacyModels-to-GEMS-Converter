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
from functools import partial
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
    check_user_groups_cover,
    legacy_sb_label,
    legacy_sb_sources,
    read_legacy_sb_entries,
    read_user_scenario_builder,
    user_group_years,
    write_scenario_builder_file,
    year_ts,
)
from antares_gems_converter.input_converter.src.templates import (
    DEFAULT_TEMPLATE_FOLDER,
    available_templates,
    check_include_matches_study,
    discover_templates,
    select_templates,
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
# Study root entries a hybrid copy needs (antares-craft and Antares), besides root-level GEMS .yml files
MINIMAL_STUDY_ENTRIES = {"study.antares", "settings", "input", "user"}


def _minimal_study_ignore(source: Path, directory: str, names: list[str]) -> set[str]:
    """`shutil.copytree` ignore, with `source` bound by `functools.partial`: skips
    output/, logs/, UI files... and user/ but its Xpansion configuration."""
    path = Path(directory)
    if path == source:
        return {
            name
            for name in names
            if name not in MINIMAL_STUDY_ENTRIES
            and Path(name).suffix not in (".yml", ".yaml")
        }
    if path == source / "user":
        return {name for name in names if name != "expansion"}
    return set()


def _prepare_output_folder(
    destination: Path, source: Path, other_inputs: list[Path], overwrite: bool
) -> None:
    """Check that `destination` is absent or empty; with `overwrite`, delete it,
    unless an input of the conversion (source study or file) would be lost."""
    if not destination.exists() or (
        destination.is_dir() and not any(destination.iterdir())
    ):
        return
    if not overwrite:
        raise ValueError(
            f"output_path {destination} is not empty: set the folder of the converted "
            f"study itself, not its parent, or overwrite = true to delete it first"
        )
    destination, source = destination.resolve(), source.resolve()
    inputs = [source, *(path.resolve() for path in other_inputs)]
    lost = [path for path in inputs if path.is_relative_to(destination)]
    if destination.is_relative_to(source):
        lost = [source]
    if lost:
        raise ValueError(
            f"output_path {destination} cannot be overwritten: this would delete "
            f"{', '.join(map(str, lost))}, read by the conversion"
        )
    shutil.rmtree(destination)


# TODO: Move all global variables in a config class, that is used in AntaresStudyConverter constructor


@dataclass
class SystemFragment:
    """Part of the output system: what one or more converted templates add to it."""

    components: list[ComponentSchema] = field(default_factory=list)
    connections: list[PortConnectionsSchema] = field(default_factory=list)
    area_connections: list[AreaConnectionsSchema] = field(default_factory=list)
    # {scenario group: {year: ts index}}, written to modeler-scenariobuilder.dat
    group_data: dict[str, dict[int, int]] = field(default_factory=dict)
    # {scenario group: its components}, to name them when their years differ
    group_components: dict[str, list[str]] = field(default_factory=dict)
    # Hybrid mode: legacy objects replaced by the components, to delete
    legacy_objects: list[ObjectProperties] = field(default_factory=list)

    def merge(self, other: "SystemFragment") -> None:
        self.components.extend(other.components)
        self.connections.extend(other.connections)
        self.area_connections.extend(other.area_connections)
        for group, year_ts in other.group_data.items():
            for component_id in other.group_components[group]:
                self.add_group(group, year_ts, component_id)
        self.legacy_objects.extend(other.legacy_objects)

    def add_group(self, group: str, year_ts: dict[int, int], component_id: str) -> None:
        """Put the component `component_id` in the scenario group `group`,
        with the entries `year_ts`, {year: ts index}: those of the components
        already in it, or a ValueError."""
        components = self.group_components.setdefault(group, [])
        if (group_year_ts := self.group_data.setdefault(group, year_ts)) != year_ts:
            raise ValueError(
                f"Scenario group '{group}': components {components} and "
                f"'{component_id}' have different legacy scenario builder entries "
                f"({group_year_ts} and {year_ts}, {{year: ts index}}). If they are "
                f"different objects whose ids give the same group name (ids are "
                f"joined with '_', and ' / ' becomes '_'), give one of them "
                f"another scenario-group in the template"
            )
        components.append(component_id)


class AntaresStudyConverter:
    def __init__(
        self,
        study_input: Union[Path, Study],
        logger: logging.Logger,
        mode: str = "full",
        output_path: Optional[Path] = None,
        period: Optional[int] = None,
        lib_paths: Optional[list[str]] = None,
        models_to_convert: Optional[list[str]] = None,
        copy_all: bool = True,
        modeler_scenario_builder_file: Optional[Path | str] = None,
        external_data_folder: Optional[Union[Path, str]] = None,
        template_folder: Optional[Path] = None,
        overwrite: bool = False,
    ):
        """
        Initialize processor

        models_to_convert: the templates to convert, by `name` or fnmatch
        pattern, and nothing else (default: see `_select_templates`)
        template_folder: folder of user conversion templates, added to the
        built-in ones; `models_to_convert` is then required
        output_path: folder of the converted study, /tmp/<source study name> by default;
        must be absent or empty, unless `overwrite`
        copy_all: hybrid mode, copy the whole study; if False, only what the
        conversion and the simulation need (see `_minimal_study_ignore`)
        overwrite: delete output_path first if it is not empty, whatever it holds;
        refused if an input of the conversion would be deleted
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

        # Read now: an invalid template or unknown model name fails before
        # anything is copied
        self.selected_templates = self._select_templates(
            models_to_convert, template_folder
        )

        # TODO: The logic is still too complicated, needs more refacto / to understand why thermal preprocessing sometimes needs different paths
        source = Path(
            study_input.path if isinstance(study_input, Study) else study_input
        )
        self.output_folder = output_path or Path("/tmp") / source.stem

        other_inputs = [Path(path) for path in self.lib_paths]
        if modeler_scenario_builder_file:
            other_inputs.append(Path(modeler_scenario_builder_file))
        if self.external_data_folder is not None:
            other_inputs.append(self.external_data_folder)
        _prepare_output_folder(self.output_folder, source, other_inputs, overwrite)

        if self.mode == ConversionMode.HYBRID:
            # In hybrid mode, the output is the input study from which we replace converted components by Gems ones, hence we copy the original study
            source = source.resolve()
            destination = self.output_folder.resolve()
            if source in destination.parents:
                raise ValueError(
                    f"The hybrid study would be copied to {destination}, inside "
                    f"the source study {source}: set another output_path"
                )
            shutil.copytree(
                source,
                self.output_folder,
                dirs_exist_ok=True,
                ignore=None if copy_all else partial(_minimal_study_ignore, source),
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
        self._read_legacy_sb: ScenarioBuilder | None = None
        # The groups the user's file defines take their years from it, and
        # must cover every MC year
        self.user_sb_lines = read_user_scenario_builder(
            modeler_scenario_builder_file, logger
        )
        nb_years = self.study.get_settings().general_parameters.nb_years
        self.user_scenario_groups = user_group_years(
            self.user_sb_lines or [], nb_years, str(modeler_scenario_builder_file)
        )
        check_user_groups_cover(
            self.user_scenario_groups, nb_years, str(modeler_scenario_builder_file)
        )

    def _select_templates(
        self, models: Optional[list[str]], template_folder: Optional[Path]
    ) -> dict[str, ConversionTemplate]:
        """The templates to convert, by name: those of `models`, and nothing
        else. By default, the equivalents of the Antares objects, except
        `area` in hybrid mode."""
        if models is None:
            if template_folder is not None:
                raise ValueError(
                    f"List the models to convert: with a template folder "
                    f"({template_folder}), there is no default"
                )
            templates = discover_templates(DEFAULT_TEMPLATE_FOLDER, self.logger)
            if self.mode == ConversionMode.HYBRID:
                # The legacy areas stay in the study
                del templates["area"]
            return templates
        templates = available_templates(
            self.logger, resolve_path(template_folder) if template_folder else None
        )
        selected = select_templates(templates, models)
        if self.mode == ConversionMode.HYBRID and "area" in selected:
            self.logger.warning(
                "'area' is converted in hybrid mode, where the legacy areas stay "
                "in the study: its nodes are connected to nothing"
            )
        return selected

    def _convert_instance(
        self,
        instance: TemplateInstance,
        id_suffix: str,
        mp: ModelConversionPreprocessor,
        fragment: SystemFragment,
    ) -> None:
        """Add to `fragment` what `instance` converts its study object to.

        Components of a matrix type whose time series are empty or all zeros
        are skipped, with their connections.
        """
        skipped_components: set[str] = set()
        for comp in instance.components:
            if instance.name in MATRIX_TYPES and not all(
                mp.check_timeseries_validity(param.value) for param in comp.parameters
            ):
                skipped_components.add(comp.id)
                continue
            scenario_group: Optional[str] = None
            year_ts: dict[int, int] = {}
            drawn: set[str] = set()
            if comp.scenario_group is not None:
                # " / " in group names comes from link IDs (e.g. "at / fr")
                group = comp.scenario_group.replace(" / ", "_")
                scenario_group, year_ts, drawn = self._scenario_group(
                    instance.name, comp, group, mp
                )
            fragment.components.append(
                self._component_schema(
                    comp,
                    instance.model,
                    scenario_group,
                    id_suffix,
                    mp,
                    drawn,
                    year_ts,
                )
            )
            # Recorded once the component exists: a component that fails to
            # convert leaves no group in modeler-scenariobuilder.dat. A group of
            # the user file is already written there
            if (
                scenario_group is not None
                and scenario_group not in self.user_scenario_groups
            ):
                fragment.add_group(scenario_group, year_ts, comp.id)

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

    def _legacy_sb(self) -> ScenarioBuilder:
        """The legacy SB, read when a group first needs it, so that a user
        file defining every group needs no readable legacy SB. An unreadable
        legacy SB stops the conversion."""
        if self._read_legacy_sb is None:
            self._read_legacy_sb = self.study.get_scenario_builder()
        return self._read_legacy_sb

    def _scenario_group(
        self,
        template_name: str,
        comp: ComponentConversionConfig,
        group: str,
        mp: ModelConversionPreprocessor,
    ) -> tuple[Optional[str], dict[int, int], set[str]]:
        """Return `group`, the scenario group `comp` declares, or None, its
        years, {year: ts index}, and the ids of the parameters drawn: the
        scenario-dependent ones that read several series. The others do not
        depend on the scenario.

        1. A group the user's modeler-scenariobuilder.dat defines takes its
           years from it.
        2. Otherwise the legacy SB entries of the legacy objects `comp` reads
           are read: a legacy object missing from the study raises. Then, if
           no parameter is drawn, there is no group, whatever these entries.
        3. Otherwise the years are the entries of the objects that the drawn
           parameters read, which must be the same for all these objects and
           cover every MC year (see `year_ts`). A drawn parameter without
           legacy SB (e.g. external data) needs a group of the user file: a
           ValueError.
        """
        if group in self.user_scenario_groups:
            return group, self.user_scenario_groups[group], self._drawn(comp, mp)
        # Read first: a legacy object missing from the study raises here.
        # A source without legacy SB (inflows before v9.3) gives no entry.
        sources = legacy_sb_sources(comp)
        read = {
            param_id: entries
            for param_id, source in sources.items()
            if (entries := read_legacy_sb_entries(self._legacy_sb(), source))
            is not None
        }
        drawn = self._drawn(comp, mp)
        if not drawn:
            return None, {}, drawn
        if without_entry := sorted(drawn - read.keys()):
            raise ValueError(
                f"Template '{template_name}', component '{comp.id}': scenario "
                f"group '{group}' is not in the user modeler-scenariobuilder.dat, "
                f"and the legacy scenario builder does not give the series of "
                f"{without_entry}: define it in the user file"
            )
        by_object = {
            legacy_sb_label(sources[param_id]): entries
            for param_id, entries in read.items()
            if param_id in drawn
        }
        if len({tuple(entries) for entries in by_object.values()}) > 1:
            raise ValueError(
                f"Template '{template_name}', component '{comp.id}': its "
                f"scenario-dependent parameters read legacy objects with different "
                f"legacy scenario builder entries, so its scenario group is "
                f"ambiguous: {by_object}"
            )
        label = " and ".join(by_object)
        return group, year_ts(next(iter(by_object.values())), label), drawn

    @staticmethod
    def _drawn(
        comp: ComponentConversionConfig, mp: ModelConversionPreprocessor
    ) -> set[str]:
        """The ids of the scenario-dependent parameters that read several series."""
        return {
            param.id
            for param in comp.parameters
            if param.scenario_dependent and mp.num_series(param.value) > 1
        }

    def _component_schema(
        self,
        comp: ComponentConversionConfig,
        model: str,
        scenario_group: Optional[str],
        id_suffix: str,
        mp: ModelConversionPreprocessor,
        drawn: set[str],
        year_ts: dict[int, int],
    ) -> ComponentSchema:
        """The GEMS component, its parameter and property values read from
        the study (time series are written to the data series folder).
        A parameter whose value is a number (e.g. a constant series written as
        a scalar) depends on neither time nor scenario.
        Only the parameters `drawn` (see `_scenario_group`) are scenario-dependent.
        `year_ts` gives the series numbers of `scenario_group`, if any."""
        # The id of an operand is that of a parameter of the same component
        mp.preprocessed_values.clear()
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
            if param.id in drawn and param.value.external_data is not None:
                self._check_external_columns(
                    comp.id,
                    param.value.external_data.file,
                    mp.num_series(param.value),
                    year_ts,
                )
            parameters.append(
                ComponentParameterSchema(
                    id=param.id,
                    time_dependent=param.time_dependent and is_series,
                    scenario_dependent=param.id in drawn,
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

    @staticmethod
    def _check_external_columns(
        component_id: str,
        file: str,
        columns: int,
        year_ts: dict[int, int],
    ) -> None:
        """Raise a ValueError if the external series `file` has fewer columns
        than GEMS reads: the largest series number of the scenario group
        (`year_ts`, numbered from 1)."""
        required = max(year_ts.values())
        if columns < required:
            raise ValueError(
                f"Component {component_id}: external-data '{file}' has {columns} "
                f"columns, {required} needed (the largest series number of its "
                f"scenario group)"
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
    ) -> SystemFragment:
        """Convert the study objects that `conversion_template` is
        instantiated for (see `study_objects`), with their scenario groups
        (see `_scenario_group`).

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
                self._convert_instance(
                    instance, id_suffix, model_preprocessor, fragment
                )
        except (KeyError, FileNotFoundError) as e:
            # Not raised: a template is applied to every area, so the battery
            # template fails on any area without the battery artefact.
            # This also stops the model's conversion at the first such area.
            self.logger.error(
                f"Error while converting model '{conversion_template.name}' to "
                f"component list: {e!r}. Please check the model configuration file."
            )
        if from_user := [
            c.id
            for c in fragment.components
            if c.scenario_group in self.user_scenario_groups
        ]:
            self.logger.info(
                f"Template '{conversion_template.name}': scenario groups of "
                f"components {from_user} from {self.modeler_scenario_builder_file}, "
                f"legacy scenario builder not read"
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

    def check_templates(self) -> dict[str, ConversionTemplate]:
        """Check the selected templates against the libraries and the study, and
        return them: an entry of `include` that matches nothing fails before
        anything is converted."""
        check_converted_models_are_in_libs(self.selected_templates, self.lib_paths)
        for conversion_template in self.selected_templates.values():
            check_include_matches_study(conversion_template, self.study, self.areas)
        return self.selected_templates

    def system_and_scenario_groups(
        self,
        model_conversion_templates: dict[str, ConversionTemplate],
    ) -> tuple[SystemSchema | HybridSystemSchema, dict[str, dict[int, int]]]:
        """Convert the study to a GEMS system, and return it with the scenario
        groups of its components: {scenario group: {year: ts index}}.

        In hybrid mode, also record the legacy objects to delete in
        `self.legacy_objects`.
        """
        # Read again, when a group first needs it: the study may have changed
        self._read_legacy_sb = None
        converted = SystemFragment()
        for conversion_template in model_conversion_templates.values():
            self.logger.info(
                f"Converting components of model {conversion_template.name}..."
            )
            converted.merge(self.apply_conversion_template(conversion_template))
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

    @staticmethod
    def _check_connections(system: SystemSchema | HybridSystemSchema) -> None:
        """Raise a ValueError if a connection, or an area connection (hybrid
        mode), refers to a component that is not in `system`."""
        connected = {
            id_
            for connection in system.connections or []
            for id_ in (connection.component1, connection.component2)
        }
        if isinstance(system, HybridSystemSchema):
            connected |= {c.component for c in system.area_connections or []}
        if missing := sorted(connected - {c.id for c in system.components}):
            raise ValueError(
                f"Connections to components not in the converted system: {missing}"
            )

    def process_all(self) -> None:
        self._copy_libs_to_model_librairies()
        series_folder = self.output_folder / "input" / SERIES_FOLDER
        self._create_dataseries_dir()

        system, scenario_groups = self.system_and_scenario_groups(
            self.check_templates()
        )
        self._check_connections(system)

        if self.user_sb_lines is not None or scenario_groups:
            write_scenario_builder_file(
                scenario_groups, series_folder, self.logger, self.user_sb_lines or []
            )

        if self.mode == ConversionMode.HYBRID:
            delete_legacy_objects(
                self.study, self.areas, self.legacy_objects, self.logger
            )

        self.logger.info("Dumping input system into yaml file...")
        dump_to_yaml(model=system, output_path=self.output_system_path)
        write_optim_config(self.output_optim_config_path, self.logger)

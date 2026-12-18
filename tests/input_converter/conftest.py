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
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
import pytest
from antares.craft.model.area import Area, AreaProperties
from antares.craft.model.hydro import HydroProperties
from antares.craft.model.link import Link
from antares.craft.model.renewable import RenewableClusterProperties
from antares.craft.model.st_storage import STStorageProperties
from antares.craft.model.settings.advanced_parameters import (
    AdvancedParametersUpdate,
    UnitCommitmentMode,
)
from antares.craft.model.settings.study_settings import StudySettingsUpdate
from antares.craft.model.study import Study, create_study_local
from antares.craft.model.thermal import ThermalClusterProperties

from antares_gems_converter.input_converter.src.parsing import ConversionTemplate
from antares_gems_converter.input_converter.src.templates import (
    DEFAULT_TEMPLATE_FOLDER,
    available_templates,
    discover_templates,
)


@pytest.fixture
def lib_id() -> str:
    return "antares_legacy_models"


@pytest.fixture
def tmp_path(tmp_path) -> Path:
    return tmp_path


@pytest.fixture
def local_study(tmp_path) -> Study:
    """
    Create an empty study, in the accurate unit-commitment mode of the thermal
    template (antares-craft defaults to fast)
    """
    study_name = "studyTest"
    study_version = "930"
    study = create_study_local(study_name, study_version, tmp_path.absolute())
    study.update_settings(
        StudySettingsUpdate(
            advanced_parameters=AdvancedParametersUpdate(
                unit_commitment_mode=UnitCommitmentMode.ACCURATE
            )
        )
    )
    return study


LIB_PATHS = [
    str(Path(__file__).parents[2] / "src/antares_gems_converter/libs" / lib)
    for lib in [
        "antares_historic/antares_legacy_models.yml",
        "reference_models/andromede_v1_models.yml",
    ]
]

BUILT_IN_TEMPLATES = available_templates(logging.getLogger(__name__))
# Those converted by default (the equivalents of the Antares objects)
DEFAULT_TEMPLATES = discover_templates(
    DEFAULT_TEMPLATE_FOLDER, logging.getLogger(__name__)
)

# The templates of the thermal clusters: one per unit-commitment mode, and must-run
THERMAL_MODELS = (
    "thermal_accurate",
    "thermal_milp",
    "thermal_fast",
    "thermal_must_run",
)

# One template per column of the misc_gen matrix, in their order
MISC_GEN_MODELS = [
    "misc_gen_combined_heat_power",
    "misc_gen_biomass",
    "misc_gen_biogas",
    "misc_gen_waste",
    "misc_gen_geothermal",
    "misc_gen_other",
    "misc_gen_pumped_storage_power",
    "misc_gen_rest_world",
]


def load_conversion_template(name: str) -> ConversionTemplate:
    """The built-in template named `name`."""
    return BUILT_IN_TEMPLATES[name]


# The `exclude` entries a user declares in their templates so that only the
# battery template converts the battery legacy artefacts: the z_batteries areas
# (with their clusters and the links they are an end of) and the injection
# clusters
BATTERY_AREAS_EXCLUDE = [
    {"type": "area", "area": "z_batteries"},
    {"type": "area", "area": "z_batteries_pcomp"},
]
INJECTION_CLUSTERS_EXCLUDE = [{"type": "thermal", "cluster": "${area}_batteries_inj"}]


def entry(type_: str, **fields: Any) -> dict:
    """An entry of `include` or `exclude`."""
    return {"type": type_, **fields}


def make_template(template_parameters: list[dict], **body: Any) -> ConversionTemplate:
    """A minimal template with `template_parameters`, its body fields
    overridden by `body`."""
    return ConversionTemplate.model_validate(
        {
            "name": "test",
            "model": "lib.model",
            "template-parameters": template_parameters,
            "components": [{"id": "c", "parameters": []}],
            **body,
        }
    )


def with_entries(
    template: ConversionTemplate,
    include: Optional[list[dict]] = None,
    exclude: Sequence[dict] = (),
) -> ConversionTemplate:
    """A copy of `template` with `include`, if given, and `exclude` added to
    its own exclusions."""
    # exclude_unset: a dumped `include: None` would read as `include:` left empty
    data = template.model_dump(exclude_unset=True)
    parameter = data["template_parameters"][0]
    if include is not None:
        parameter["include"] = include
    parameter["exclude"] = (parameter.get("exclude") or []) + list(exclude)
    return ConversionTemplate.model_validate(data)


def exclude_battery_artefacts(
    templates: dict[str, ConversionTemplate],
) -> dict[str, ConversionTemplate]:
    """Return a copy of `templates` in which every template but battery
    excludes the battery artefacts."""
    return {
        model: (
            template
            if model == "battery"
            else with_entries(
                template,
                exclude=BATTERY_AREAS_EXCLUDE
                + (INJECTION_CLUSTERS_EXCLUDE if model in THERMAL_MODELS else []),
            )
        )
        for model, template in templates.items()
    }


def create_dataframe_from_constant(
    lines: int,
    columns: int = 1,
    value: int = 1,
) -> pd.DataFrame:
    """
    Creates a DataFrame filled with a constant value for testing.

    Args:
        lines (int): Number of rows in the DataFrame.
        columns (int, optional): Number of columns. Defaults to 1.
        value (int, optional): Constant value to fill the DataFrame. Defaults to 1.
    Returns:
        pd.DataFrame: A DataFrame with the specified dimensions, filled with the constant value.
    """
    data = {f"col_{i+1}": [value] * lines for i in range(columns)}
    return pd.DataFrame(data)


def create_varying_dataframe(lines: int = 8760) -> pd.DataFrame:
    """A single non-constant series (1 to 2), written to a .tsv file, not as a scalar."""
    return pd.DataFrame(np.linspace(1, 2, lines))


@pytest.fixture
def local_study_w_areas(local_study) -> Study:
    """
    Create an empty study
    Create 2 areas with custom area properties
    """
    areas_to_create = ["fr", "it"]
    for area in areas_to_create:
        area_properties = AreaProperties(
            energy_cost_spilled="1", energy_cost_unsupplied="0.5"
        )
        local_study.create_area(area, properties=area_properties)
    return local_study


@pytest.fixture
def local_study_w_links(local_study_w_areas) -> Study:
    """
    Create an empty study
    Create 2 areas with custom area properties
    Create another area and 3 links, with varying capacities
    """
    local_study_w_areas.create_area("at")
    links_to_create = ["fr_at", "at_it", "fr_it"]
    for link in links_to_create:
        area_from, area_to = link.split("_")
        created_link = local_study_w_areas.create_link(
            area_from=area_from, area_to=area_to
        )
        created_link.set_capacity_direct(create_varying_dataframe())
        created_link.set_capacity_indirect(create_varying_dataframe())

    return local_study_w_areas


@pytest.fixture
def local_study_w_thermal(
    local_study_w_links: Study, request: pytest.FixtureRequest
) -> Study:
    """
    Create an empty study
    Create 2 areas with custom area properties
    Create another area and 3 links
    Create a thermal cluster
    """
    thermal_name = "gaz"
    if hasattr(request, "param"):
        modulation_df, series_df = request.param
        local_study_w_links.get_areas()["fr"].create_thermal_cluster(
            thermal_name, ThermalClusterProperties(unit_count=1, nominal_capacity=2.0)
        )
        local_study_w_links.get_areas()["fr"].get_thermals()[
            thermal_name
        ].set_prepro_modulation(modulation_df)
        local_study_w_links.get_areas()["fr"].get_thermals()[thermal_name].set_series(
            series_df
        )

    else:
        local_study_w_links.get_areas()["fr"].create_thermal_cluster(
            thermal_name, ThermalClusterProperties(unit_count=1, nominal_capacity=2.0)
        )
    return local_study_w_links


DEFAULT_SERIES_CONFIG = (create_dataframe_from_constant(lines=8760),)


@pytest.fixture
def local_study_with_renewable(
    local_study_w_thermal, request: pytest.FixtureRequest
) -> Study:
    """
    Create an empty study
    Create 2 areas with custom area properties
    Create another area and 3 links
    Create a thermal cluster
    Create a renewable cluster
    """
    renewable_cluster_name = "generation"
    command = request.param if hasattr(request, "param") else DEFAULT_SERIES_CONFIG
    series_df = command[0] if isinstance(command, tuple) else command
    local_study_w_thermal.get_areas()["fr"].create_renewable_cluster(
        renewable_cluster_name, RenewableClusterProperties()
    )
    local_study_w_thermal.get_areas()["fr"].get_renewables()[
        renewable_cluster_name
    ].set_series(series_df)

    return local_study_w_thermal


@pytest.fixture
def default_storage_cluster_properties() -> STStorageProperties:
    return STStorageProperties(
        injection_nominal_capacity=10,
        withdrawal_nominal_capacity=10,
        reservoir_capacity=0,
        efficiency=1,
        initial_level=0.5,
        initial_level_optim=False,
        enabled=True,
        efficiency_withdrawal=1.0,
        allow_overflow=False,
    )


@pytest.fixture
def local_study_with_st_storage(
    local_study_with_renewable, default_storage_cluster_properties
) -> Study:
    """
    Create an empty study
    Create 2 areas with custom area properties
    Create another area and 3 links
    Create a thermal cluster
    Create a renewable cluster
    Create a short term storage, with a varying injection modulation
    """
    storage_name = "storage_1"
    storage = local_study_with_renewable.get_areas()["fr"].create_st_storage(
        storage_name, properties=default_storage_cluster_properties
    )
    storage.set_pmax_injection(create_varying_dataframe() / 2)
    return local_study_with_renewable


@pytest.fixture
def local_study_with_hydro(local_study_with_st_storage) -> Study:
    """
    Create an empty study
    Create 2 areas with custom area properties
    Create another area and 3 links
    Create a thermal cluster
    Create a renewable cluster
    Create a short term storage
    Create an hydro cluster
    """
    hydro_properties = HydroProperties(
        reservoir=True,
        reservoir_capacity=1000,
        pumping_efficiency=0.75,
        overflow_spilled_cost_difference=0,
    )
    local_study_with_st_storage.get_areas()["fr"].hydro.update_properties(
        hydro_properties
    )
    return local_study_with_st_storage


@pytest.fixture
def area_fr(local_study_with_hydro) -> Union[Area, Study]:
    """
    return area object from the fixture local_study_with_hydro
    """
    return local_study_with_hydro.get_areas()["fr"], local_study_with_hydro


@pytest.fixture
def fr_solar(local_study_with_hydro, request: pytest.FixtureRequest) -> Study:
    command = request.param if hasattr(request, "param") else DEFAULT_SERIES_CONFIG
    series_df = command[0] if isinstance(command, tuple) else command
    local_study_with_hydro.get_areas()["fr"].set_solar(series_df)
    return local_study_with_hydro


@pytest.fixture
def fr_wind(local_study_with_hydro, request) -> Study:
    """
    return study object with a wind object that has custom parameters
    """
    command = request.param if hasattr(request, "param") else DEFAULT_SERIES_CONFIG
    series_df = command[0] if isinstance(command, tuple) else command
    if series_df.empty:
        return local_study_with_hydro
    local_study_with_hydro.get_areas()["fr"].set_wind(series_df)
    return local_study_with_hydro


@pytest.fixture
def fr_load(local_study_with_hydro, request: pytest.FixtureRequest) -> Study:
    """
    return a study object with a load object that has custom parameters
    """
    command = request.param if hasattr(request, "param") else DEFAULT_SERIES_CONFIG
    series_df = command[0] if isinstance(command, tuple) else command
    local_study_with_hydro.get_areas()["fr"].set_load(series_df)
    return local_study_with_hydro


@pytest.fixture
def fr_misc_gen(local_study_with_hydro, request: pytest.FixtureRequest) -> Study:
    """
    return a study object with a misc gen object that has custom parameters
    """
    command = request.param if hasattr(request, "param") else DEFAULT_SERIES_CONFIG
    series_df = command[0] if isinstance(command, tuple) else command
    local_study_with_hydro.get_areas()["fr"].set_misc_gen(series_df)
    return local_study_with_hydro


@pytest.fixture
def fr_ror(local_study_with_hydro, request: pytest.FixtureRequest) -> Study:
    """
    return a study object with a ror (run-of-river) object that has custom parameters
    """
    command = request.param if hasattr(request, "param") else DEFAULT_SERIES_CONFIG
    series_df = command[0] if isinstance(command, tuple) else command
    local_study_with_hydro.get_areas()["fr"].hydro.set_ror_series(series_df)
    return local_study_with_hydro


@pytest.fixture
def local_study_w_areas_for_battery(local_study) -> Study:
    """
    Create an empty study
    Create 2 areas with custom area properties
    """
    areas_to_create = ["fr", "it"]
    for area in areas_to_create:
        area_properties = AreaProperties(
            energy_cost_spilled="1", energy_cost_unsupplied="0.5"
        )
        local_study.create_area(area, properties=area_properties)
    return local_study


@pytest.fixture
def local_study_with_constraint(
    local_study_w_areas_for_battery, request: pytest.FixtureRequest
) -> Study:
    param = getattr(request, "param", None)
    parameters_df, capacities_df = param if param else (None, None)

    # Add area and links
    local_study_w_areas_for_battery.create_area("z_batteries")
    links_to_create = ["fr|z_batteries", "it|z_batteries", "fr|it"]
    for link in links_to_create:
        area_from, area_to = link.split("|")
        object_link: Link = local_study_w_areas_for_battery.create_link(
            area_from=area_from, area_to=area_to
        )
        if parameters_df is not None:
            object_link.set_parameters(parameters_df)

        if capacities_df is not None:
            object_link.set_capacity_direct(capacities_df)
            object_link.set_capacity_indirect(capacities_df)
    # Add thermal clusters
    for area_id in ["fr", "z_batteries"]:
        local_study_w_areas_for_battery.get_areas()[area_id].create_thermal_cluster(
            f"{area_id}_batteries_inj",
            ThermalClusterProperties(unit_count=1, nominal_capacity=2.0),
        )
        local_study_w_areas_for_battery.get_areas()[area_id].create_thermal_cluster(
            f"z_batteries_batteries_{area_id}_1",
            ThermalClusterProperties(unit_count=1, nominal_capacity=3.0),
        )
        local_study_w_areas_for_battery.get_areas()[area_id].create_thermal_cluster(
            f"z_batteries_batteries_{area_id}_2",
            ThermalClusterProperties(unit_count=1, nominal_capacity=6.0),
        )
    local_study_w_areas_for_battery.get_areas()["z_batteries"].create_thermal_cluster(
        "z_batteries_batteries_fr_1",
        ThermalClusterProperties(unit_count=1, nominal_capacity=6.0),
    )
    local_study_w_areas_for_battery.get_areas()["z_batteries"].create_thermal_cluster(
        "z_batteries_batteries_it_1",
        ThermalClusterProperties(unit_count=1, nominal_capacity=6.0),
    )
    local_study_w_areas_for_battery.get_areas()["it"].create_thermal_cluster(
        "it_batteries_inj", ThermalClusterProperties(unit_count=1, nominal_capacity=6.0)
    )

    # Add binding constraint
    local_study_w_areas_for_battery.create_binding_constraint(name="batteries_fr")

    return local_study_w_areas_for_battery

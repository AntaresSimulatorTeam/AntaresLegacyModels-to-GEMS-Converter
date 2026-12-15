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

from dataclasses import fields

from antares.craft.model.area import AreaProperties
from antares.craft.model.hydro import Hydro, HydroProperties
from antares.craft.model.link import Link, LinkProperties
from antares.craft.model.renewable import (
    RenewableCluster,
    RenewableClusterProperties,
)
from antares.craft.model.st_storage import STStorage, STStorageProperties
from antares.craft.model.thermal import ThermalCluster, ThermalClusterProperties

TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD = {
    "thermal": "get_thermals",
    "renewable": "get_renewables",
    "st_storage": "get_st_storages",
}
TEMPLATE_CLUSTER_TYPE_TO_DELETE_METHOD = {
    "thermal": "delete_thermal_cluster",
    "renewable": "delete_renewable_cluster",
    "st_storage": "delete_st_storage",
}
STUDY_LEVEL_DELETION = {
    "area": "delete_area",
    "link": "delete_link",
    "binding_constraint": "delete_binding_constraints",
}
STUDY_LEVEL_GET = {
    "area": "get_areas",
    "link": "get_links",
    "binding_constraint": "get_binding_constraints",
}
MATRIX_TYPES_TO_SET_METHOD = {
    "load": "set_load",
    "solar": "set_solar",
    "wind": "set_wind",
    "misc_gen": "set_misc_gen",
}
# The blanked matrix types whose legacy SB entries hybrid mode clears, each
# named as its legacy SB attribute. Misc gen has no entry, and antares-craft
# clears the entries of the clusters and links it deletes.
BLANKED_SB_TYPES: set[str] = {"load", "solar", "wind"}

HYDRO_TYPE_TO_SET_METHOD = {
    "ror": "set_ror_series",
    "maxpower": "set_maxpower",
    "mod_inflows": "set_mod_series",
    "mingen": "set_mingen",
}
HYDRO_SB_SHARED_FIELDS: set[str] = {"mod_inflows", "ror"}
# Legacy object types that hybrid mode blanks instead of deleting: area-level
# objects cannot be deleted, so they stay in the study under their legacy id.
BLANKED_LEGACY_OBJECT_TYPES: set[str] = {*MATRIX_TYPES_TO_SET_METHOD, "hydro"}


MATRIX_TYPES_TO_GET_METHOD = {
    "load": "get_load_matrix",
    "solar": "get_solar_matrix",
    "wind": "get_wind_matrix",
    "misc_gen": "get_misc_gen_matrix",
}

# The object-properties types with a legacy SB entry, mapped to their legacy SB
# attribute: by cluster (thermal, renewable, st_storage), by link, else by area
LEGACY_SB_ATTRS: dict[str, str] = {
    "thermal": "thermal",
    "renewable": "renewable",
    "st_storage": "storage_inflows",
    "load": "load",
    "solar": "solar",
    "wind": "wind",
    "hydro": "hydro",
    "link": "link",
}
# The types whose legacy SB entry only covers one field: short-term storage has
# one for its inflows only (Antares 9.3+)
LEGACY_SB_FIELDS: dict[str, str] = {"st_storage": "storage_inflows"}
TIMESERIES_NAME_TO_METHOD = {
    "capacity_direct": "get_capacity_direct",
    "capacity_indirect": "get_capacity_indirect",
    "links_parameters": "get_parameters",
    "thermal_series": "get_series_matrix",
    "thermal_co2": "get_co2_cost_matrix",
    "thermal_fuel": "get_fuel_cost_matrix",
    "prepro_modulation_matrix": "get_prepro_modulation_matrix",
    "renewable_series": "get_timeseries",
    "pmax_injection": "get_pmax_injection",
    "pmax_withdrawal": "get_pmax_withdrawal",
    "lower_rule_curve": "get_lower_rule_curve",
    "upper_rule_curve": "get_upper_rule_curve",
    "storage_inflows": "get_storage_inflows",
    "cost_injection": "get_cost_injection",
    "cost_withdrawal": "get_cost_withdrawal",
    "cost_level": "get_cost_level",
    "cost_variation_injection": "get_cost_variation_injection",
    "cost_variation_withdrawal": "get_cost_variation_withdrawal",
    "maxpower": "get_maxpower",
    "mingen": "get_mingen",
    "reservoir_levels": "get_reservoir",
    "mod_inflows": "get_mod_series",
    "ror": "get_ror_series",
}
TEMPLATE_CLUSTER_TYPE_TO_CLUSTER_PATH = {
    "thermal": "thermal",
    "renewable": "renewables",
    "st_storage": "st-storage",
}
TEMPLATE_LINK_TO_TIMESERIES_FILE_TYPE = {
    "links_parameters": "LINKS_PARAMETERS",
    "capacity_direct": "LINKS_CAPACITIES_DIRECT",
    "capacity_indirect": "LINKS_CAPACITIES_INDIRECT",
}
TEMPLATE_TO_TIMESERIES_FILE_TYPE = {
    "pmax_injection": "ST_STORAGE_PMAX_INJECTION",
    "pmax_withdrawal": "ST_STORAGE_PMAX_WITHDRAWAL",
    "lower_rule_curve": "ST_STORAGE_LOWER_RULE_CURVE",
    "upper_rule_curve": "ST_STORAGE_UPPER_RULE_CURVE",
    "storage_inflows": "ST_STORAGE_INFLOWS",
    "cost_injection": "ST_STORAGE_COST_INJECTION",
    "cost_withdrawal": "ST_STORAGE_COST_WITHDRAWAL",
    "cost_level": "ST_STORAGE_COST_LEVEL",
    "cost_variation_injection": "ST_STORAGE_COST_VARIATION_INJECTION",
    "cost_variation_withdrawal": "ST_STORAGE_COST_VARIATION_WITHDRAWAL",
    "thermal_series": "THERMAL_SERIES",
    "series_co2_cost": "THERMAL_CO2",
    "series_fuel_cost": "THERMAL_FUEL",
    "renewable_series": "RENEWABLE_SERIES",
}

# One misc_gen template per technology, in the order of the misc_gen matrix columns
MISC_GEN_TECHNOLOGIES = (
    "combined_heat_power",
    "biomass",
    "biogas",
    "waste",
    "geothermal",
    "other",
    "pumped_storage_power",
    "rest_world",
)

MODEL_NAME_TO_FILE_NAME = {
    "area": "area.yaml",
    "battery": "battery.yaml",
    "link": "link.yaml",
    "load": "load.yaml",
    "solar": "solar.yaml",
    "short-term-storage": "st-storage.yaml",
    "thermal": "thermal.yaml",
    "thermal_must_run": "thermal_must_run.yaml",
    "renewable_power_generation": "renewable_power_generation.yaml",
    "renewable_production_factor": "renewable_production_factor.yaml",
    "wind": "wind.yaml",
    **{f"misc_gen_{t}": f"misc_gen_{t}.yaml" for t in MISC_GEN_TECHNOLOGIES},
    "hydro": "hydro.yaml",
    "ror": "ror.yaml",
}


def _filter_keys(properties: type, data: type | None = None) -> set[str]:
    """The antares-craft property names, and the series names of
    TIMESERIES_NAME_TO_METHOD that the `data` class can read."""
    keys = {field.name for field in fields(properties)}
    if data is not None:
        keys |= {
            name
            for name, method in TIMESERIES_NAME_TO_METHOD.items()
            if hasattr(data, method)
        }
    return keys


# The keys the `filter` of an include or exclude entry can set, by entry type:
# the properties and series of an object, or "value" for an area matrix (the
# series itself, or its `column`)
ENTRY_FILTER_KEYS: dict[str, set[str]] = {
    "area": _filter_keys(AreaProperties),
    "link": _filter_keys(LinkProperties, Link),
    "thermal": _filter_keys(ThermalClusterProperties, ThermalCluster),
    "renewable": _filter_keys(RenewableClusterProperties, RenewableCluster),
    "st_storage": _filter_keys(STStorageProperties, STStorage),
    "hydro": _filter_keys(HydroProperties, Hydro),
    **{matrix_type: {"value"} for matrix_type in MATRIX_TYPES_TO_GET_METHOD},
}


# The data of an area an include or exclude entry can filter it on
AREA_DATA_TYPES = ("hydro", *MATRIX_TYPES_TO_GET_METHOD)


def is_area_datum(entry_type: str) -> bool:
    """Whether an entry of type `entry_type` names a datum of an area (load,
    hydro...), not an object."""
    return entry_type in AREA_DATA_TYPES


def is_series_key(key: str) -> bool:
    """Whether the `filter` key `key` names a series, not a property."""
    return key == "value" or key in TIMESERIES_NAME_TO_METHOD

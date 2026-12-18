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
from enum import Enum
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from antares.craft.model.area import AreaProperties
from antares.craft.model.binding_constraint import BindingConstraintProperties
from antares.craft.model.hydro import Hydro, HydroProperties
from antares.craft.model.link import Link, LinkProperties
from antares.craft.model.renewable import (
    RenewableCluster,
    RenewableClusterProperties,
)
from antares.craft.model.st_storage import (
    STStorage,
    STStorageAdditionalConstraint,
    STStorageProperties,
)
from antares.craft.model.settings.advanced_parameters import AdvancedParameters
from antares.craft.model.settings.optimization import OptimizationParameters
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
# attribute: by cluster (thermal, renewable, st_storage), by link, by group of
# binding constraints, by constraint of a short-term storage, else by area
LEGACY_SB_ATTRS: dict[str, str] = {
    "thermal": "thermal",
    "renewable": "renewable",
    "st_storage": "storage_inflows",
    "st_storage_constraint": "storage_constraints",
    "load": "load",
    "solar": "solar",
    "wind": "wind",
    "hydro": "hydro",
    "link": "link",
    "binding_constraint": "binding_constraint",
}
# The types whose legacy SB entry only covers one field: short-term storage has
# one for its inflows only, its constraints for their bound only (Antares 9.3+)
LEGACY_SB_FIELDS: dict[str, str] = {
    "st_storage": "storage_inflows",
    "st_storage_constraint": "hourly_bound",
}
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
# The object-properties fields read as series besides TIMESERIES_NAME_TO_METHOD:
# the right-hand sides of a binding constraint (RHS_FIELDS of preprocessing) and
# two fields of a short-term storage constraint
OTHER_SERIES_FIELDS: set[str] = {
    "rhs",
    "rhs_less",
    "rhs_greater",
    "hourly_bound",
    "is_hour_constrained",
}
# The series with one column per scenario (the other series are single), besides
# the load, solar and wind matrices
SCENARIO_SERIES_FIELDS: set[str] = {
    "thermal_series",
    "thermal_co2",
    "thermal_fuel",
    "renewable_series",
    "capacity_direct",
    "capacity_indirect",
    "storage_inflows",
    "mod_inflows",
    "ror",
    "mingen",
    "rhs",
    "rhs_less",
    "rhs_greater",
    "hourly_bound",
}
# The matrices whose columns are distinct quantities, not series: a value reads
# one `column`. Also the misc_gen matrix (one column per technology).
COLUMN_REQUIRED_FIELDS: set[str] = {
    "links_parameters",
    "prepro_modulation_matrix",
    "reservoir_levels",
    "maxpower",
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


# The type of an exclude entry on the study settings: when it matches, the
# template applies to no object
STUDY_ENTRY_TYPE = "study"


def _setting_types(settings: type) -> dict[str, type]:
    """{field: its type, without `| None`} of the scalar fields of `settings`
    (a set, e.g. accuracy_on_correlation, can never equal a filter value)."""
    types = {}
    for key, hint in get_type_hints(settings).items():
        if get_origin(hint) in (Union, UnionType):
            hint = next(a for a in get_args(hint) if a is not type(None))
        if isinstance(hint, type) and issubclass(hint, (bool, int, float, str, Enum)):
            types[key] = hint
    return types


_SETTING_TYPES = {
    "optimization_parameters": _setting_types(OptimizationParameters),
    "advanced_parameters": _setting_types(AdvancedParameters),
}
# The study settings a `{type: study}` entry of an exclude can filter on:
# {setting: attribute of the antares-craft StudySettings holding it}
STUDY_SETTING_KEYS: dict[str, str] = {
    key: attribute for attribute, types in _SETTING_TYPES.items() for key in types
}
# The settings of STUDY_SETTING_KEYS that are enums, and their enum
STUDY_SETTING_ENUMS: dict[str, type[Enum]] = {
    key: hint
    for types in _SETTING_TYPES.values()
    for key, hint in types.items()
    if issubclass(hint, Enum)
}


def equals_value(actual: Any, value: Union[bool, float, str, None]) -> bool:
    """Whether the scalar `actual` is the filter `value`: enums compared by
    value, strings case-insensitively (as Antares does groups)."""
    if isinstance(actual, Enum):
        actual = actual.value
    if isinstance(actual, str) and isinstance(value, str):
        actual, value = actual.casefold(), value.casefold()
    return bool(actual == value)


# The keys the `filter` of an include or exclude entry can set, by entry type:
# the properties and series of an object, or "value" for an area matrix (the
# series itself, or its `column`), or the study settings for "study"
ENTRY_FILTER_KEYS: dict[str, set[str]] = {
    "area": _filter_keys(AreaProperties),
    "link": _filter_keys(LinkProperties, Link),
    "thermal": _filter_keys(ThermalClusterProperties, ThermalCluster),
    "renewable": _filter_keys(RenewableClusterProperties, RenewableCluster),
    "st_storage": _filter_keys(STStorageProperties, STStorage),
    "hydro": _filter_keys(HydroProperties, Hydro),
    "binding_constraint": _filter_keys(BindingConstraintProperties),
    "st_storage_constraint": _filter_keys(STStorageAdditionalConstraint),
    **{matrix_type: {"value"} for matrix_type in MATRIX_TYPES_TO_GET_METHOD},
    STUDY_ENTRY_TYPE: set(STUDY_SETTING_KEYS),
}


# The data of an area an include or exclude entry can filter it on
AREA_DATA_TYPES = ("hydro", *MATRIX_TYPES_TO_GET_METHOD)


def is_series_key(key: str) -> bool:
    """Whether the `filter` key `key` names a series, not a property."""
    return key == "value" or key in TIMESERIES_NAME_TO_METHOD

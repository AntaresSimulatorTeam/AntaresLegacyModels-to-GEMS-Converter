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
"""Template loop: what a template is instantiated for, and how."""
import logging
import shutil
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import pytest
from antares.craft.model.area import AdequacyPatchMode, AreaPropertiesUpdate
from antares.craft.model.hydro import HydroPropertiesUpdate
from antares.craft.model.link import AssetType, LinkPropertiesUpdate
from antares.craft.model.renewable import (
    RenewableClusterProperties,
    TimeSeriesInterpretation,
)
from antares.craft.model.study import Study, read_study_local
from antares.craft.model.thermal import ThermalClusterProperties

from antares_gems_converter.input_converter.src.converter import AntaresStudyConverter
from antares_gems_converter.input_converter.src.deletion import delete_legacy_objects
from antares_gems_converter.input_converter.src.logger import Logger
from antares_gems_converter.input_converter.src.parsing import (
    ConversionTemplate,
    ObjectKind,
    SelectionEntry,
)
from antares_gems_converter.input_converter.src.templates import (
    ARTEFACT_TEMPLATE_FOLDER,
    DEFAULT_TEMPLATE_FOLDER,
    StudyObject,
    available_templates,
    check_include_matches_study,
    discover_templates,
    matches,
    select_templates,
    study_objects,
)
from tests.input_converter.conftest import (
    BUILT_IN_TEMPLATES,
    LIB_PATHS,
    MISC_GEN_MODELS,
    create_dataframe_from_constant,
    entry,
    exclude_battery_artefacts,
    load_conversion_template,
    make_template,
    with_entries,
)

BATTERY_STUDY = Path(__file__).parent / "resources" / "mini_test_batterie_BP23"
LOGGER = logging.getLogger(__name__)

FR = StudyObject(ObjectKind.AREA, area="fr")
FR_GAZ = StudyObject(ObjectKind.THERMAL, area="fr", cluster="gaz")
Z_BATTERIES = StudyObject(ObjectKind.AREA, area="z_batteries")
FR_Z_LINK = StudyObject(
    ObjectKind.LINK, link="fr / z_batteries", area_from="fr", area_to="z_batteries"
)
FR_INJ = StudyObject(ObjectKind.THERMAL, area="fr", cluster="fr_batteries_inj")
Z_CLUSTER = StudyObject(
    ObjectKind.THERMAL, area="z_batteries", cluster="z_batteries_batteries_fr_1"
)
AT_FR = StudyObject(ObjectKind.LINK, link="at / fr", area_from="at", area_to="fr")

EXPECTED_FOR_EACH = {
    "area": ObjectKind.AREA,
    "battery": ObjectKind.AREA,
    "link": ObjectKind.LINK,
    "load": ObjectKind.AREA,
    "solar": ObjectKind.AREA,
    "st_storage": ObjectKind.ST_STORAGE,
    "thermal": ObjectKind.THERMAL,
    "thermal_must_run": ObjectKind.THERMAL,
    "renewable_power_generation": ObjectKind.RENEWABLE,
    "renewable_production_factor": ObjectKind.RENEWABLE,
    "wind": ObjectKind.AREA,
    **{model: ObjectKind.AREA for model in MISC_GEN_MODELS},
    "lt_storage": ObjectKind.AREA,
    "ror": ObjectKind.AREA,
}


def test_template_files_are_named_after_their_template():
    for folder in (DEFAULT_TEMPLATE_FOLDER, ARTEFACT_TEMPLATE_FOLDER):
        names = set(discover_templates(folder, LOGGER))
        assert names == {path.stem for path in folder.glob("*.yml")}


def test_for_each_covers_every_template():
    assert set(EXPECTED_FOR_EACH) == set(BUILT_IN_TEMPLATES)


@pytest.mark.parametrize("model, kind", EXPECTED_FOR_EACH.items())
def test_for_each(model: str, kind: ObjectKind):
    assert load_conversion_template(model).for_each == kind


@pytest.mark.parametrize(
    "template_parameters, error",
    [
        ([], "exactly one template parameter, got 0"),
        ([{"name": "area"}, {"name": "link"}], "exactly one template parameter, got 2"),
        ([{"name": "zone"}], "named 'area', 'link' or 'binding_constraint'"),
        ([{"name": "area", "cluster-type": "hydro"}], "cluster-type must be one of"),
        ([{"name": "link", "cluster-type": "thermal"}], "cluster-type must be one of"),
    ],
)
def test_invalid_template_parameters(template_parameters: list[dict], error: str):
    with pytest.raises(ValueError, match=error):
        make_template(template_parameters)


@pytest.mark.parametrize(
    "key, object_properties",
    [
        ("exclude", {"type": "areas", "area": "z_batteries"}),
        ("exclude", {"type": "link", "area": "z_batteries"}),
        ("exclude", {"type": "area"}),
        ("exclude", {"type": "area", "area": "fr", "cluster": "fr_batteries_inj"}),
        # include is checked the same way
        ("include", {"type": "area", "area": "fr", "cluster": "fr_batteries_inj"}),
        # Misspelt property
        ("exclude", {"type": "thermal", "filter": {"mustrun": True}}),
        ("exclude", {"type": "hydro", "filter": {"typo": None}}),
        # An area datum entry must set filter
        ("exclude", {"type": "load", "area": "fr"}),
        # A series is only filtered on null (empty or all zeros)
        ("exclude", {"type": "load", "filter": {"value": 0}}),
        # A property is never null: it would match nothing
        ("exclude", {"type": "thermal", "filter": {"group": None}}),
        # Empty filter: it would match every cluster
        ("exclude", {"type": "thermal", "filter": {}}),
    ],
)
def test_invalid_entry(key: str, object_properties: dict):
    entries = [{"id": "e", "object-properties": object_properties}]
    with pytest.raises(ValueError, match=f"invalid {key} entry 'e'"):
        make_template([{"name": "area", key: entries}])


INJECTION_CLUSTER = {"type": "thermal", "area": "${area}", "cluster": "${area}_inj"}
FR_Z_LINK_EXCLUSION = {"type": "link", "link": "fr / z_batteries"}


@pytest.mark.parametrize(
    "key, template_parameter, object_properties, error",
    [
        # A cluster or link exclusion in a template that does not iterate over
        # its kind, e.g. the injection clusters in battery.yml
        ("exclude", {"name": "area"}, INJECTION_CLUSTER, "only area entries apply"),
        ("exclude", {"name": "area"}, FR_Z_LINK_EXCLUSION, "only area entries apply"),
        ("exclude", {"name": "link"}, INJECTION_CLUSTER, "only area and link entries"),
        (
            "exclude",
            {"name": "area", "cluster-type": "renewable"},
            INJECTION_CLUSTER,
            "only area and renewable entries",
        ),
        (
            "exclude",
            {"name": "area", "cluster-type": "thermal"},
            FR_Z_LINK_EXCLUSION,
            "only area and thermal entries",
        ),
        # Placeholders other than ${area} in a cluster exclusion
        (
            "exclude",
            {"name": "area"},
            {"type": "area", "area": "${area}"},
            "'\\${area}' is not substituted in an entry of type area",
        ),
        (
            "exclude",
            {"name": "link"},
            {"type": "link", "link": "${area} / z_batteries"},
            "'\\${area}' is not substituted in an entry of type link",
        ),
        (
            "exclude",
            {"name": "area", "cluster-type": "thermal"},
            {"type": "thermal", "area": "${area}", "cluster": "${thermal}"},
            "'\\${thermal}' is not substituted in an entry of type thermal",
        ),
        (
            "exclude",
            {"name": "area"},
            {"type": "load", "area": "${area}", "filter": {"value": None}},
            "'\\${area}' is not substituted in an entry of type load",
        ),
        # include is checked the same way
        (
            "include",
            {"name": "area"},
            {"type": "area", "area": "${area}"},
            "'\\${area}' is not substituted in an entry of type area",
        ),
        # Properties filter the objects the template is instantiated for only
        (
            "exclude",
            {"name": "area", "cluster-type": "thermal"},
            {"type": "area", "filter": {"adequacy_patch_mode": "inside"}},
            "only thermal entries can set filter",
        ),
    ],
)
def test_entry_that_never_matches(
    key: str, template_parameter: dict, object_properties: dict, error: str
):
    entries = [{"id": "e", "object-properties": object_properties}]
    with pytest.raises(ValueError, match=f"{key} entry .*{error}"):
        make_template([{**template_parameter, key: entries}])


@pytest.mark.parametrize(
    "template_parameter, object_properties",
    [
        ({"name": "area"}, {"type": "area", "area": "z_batteries"}),
        ({"name": "link"}, {"type": "area", "area": "z_batteries"}),
        ({"name": "link"}, FR_Z_LINK_EXCLUSION),
        ({"name": "area", "cluster-type": "thermal"}, INJECTION_CLUSTER),
        (
            {"name": "area", "cluster-type": "thermal"},
            {"type": "area", "area": "z_batteries"},
        ),
        # Some of the fields of the type: the clusters c of every area
        (
            {"name": "area", "cluster-type": "thermal"},
            {"type": "thermal", "cluster": "c"},
        ),
    ],
)
def test_entry_that_can_match(template_parameter: dict, object_properties: dict):
    entries = [{"id": "e", "object-properties": object_properties}]
    template = make_template([{**template_parameter, "include": entries}])
    assert template.parameter.include and len(template.parameter.include) == 1
    template = make_template([{**template_parameter, "exclude": entries}])
    assert template.parameter.exclude and len(template.parameter.exclude) == 1


def test_column_of_object_properties():
    # A parameter value gives its column beside its object-properties: inside,
    # it would be ignored and the whole matrix read
    data = load_conversion_template("misc_gen_biogas").model_dump(exclude_unset=True)
    value = data["components"][0]["parameters"][0]["value"]
    value["object_properties"]["column"] = value.pop("column")
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        ConversionTemplate.model_validate(data)
    # Only a column of a matrix can be deleted: the whole series would be blanked
    data = load_conversion_template("ror").model_dump(exclude_unset=True)
    data["legacy_objects_to_delete"][0]["object_properties"]["column"] = 1
    with pytest.raises(ValueError, match="can set column only on"):
        ConversionTemplate.model_validate(data)


@pytest.mark.parametrize("model", ["load", "lib.", ".load", "a.b.c"])
def test_invalid_model_reference(model: str):
    data = load_conversion_template("load").model_dump(exclude_unset=True)
    with pytest.raises(ValueError, match=f"'<library id>.<model id>', got '{model}'"):
        ConversionTemplate.model_validate({**data, "model": model})


@pytest.mark.parametrize("include", [[], None])
def test_empty_include(include: Optional[list]):
    # `include:` with its entries commented out is null
    with pytest.raises(ValueError, match="include must not be empty"):
        make_template([{"name": "area", "include": include}])
    # Without include, every object
    assert make_template([{"name": "area"}]).parameter.include is None


@pytest.mark.parametrize(
    "template_parameter, component_id",
    [
        ({"name": "area"}, "${area}_${thermal}"),
        ({"name": "area", "cluster-type": "renewable"}, "${area}_${thermal}"),
        ({"name": "link"}, "${area}_link"),
        ({"name": "area"}, "${aera}_load"),
        ({"name": "link"}, "${link.area_frm_id}_node"),
    ],
)
def test_unknown_placeholder(template_parameter: dict, component_id: str):
    # Rejected at load, not when the template is instantiated
    components = [{"id": component_id, "parameters": []}]
    with pytest.raises(ValueError, match="unknown placeholder"):
        make_template([template_parameter], components=components)


def test_scenario_dependent_parameters_need_a_group():
    data = load_conversion_template("wind").model_dump(exclude_unset=True)
    del data["components"][0]["scenario_group"]
    with pytest.raises(
        ValueError, match="'.*_wind'.*\\['available_power'\\].*scenario-group"
    ):
        ConversionTemplate.model_validate(data)
    # No scenario-dependent parameter: no group needed
    data["components"][0]["parameters"][2]["scenario_dependent"] = False
    ConversionTemplate.model_validate(data)


def test_study_object_substitutions():
    assert FR_GAZ.substitutions() == {"${area}": "fr", "${thermal}": "gaz"}
    assert FR.substitutions() == {"${area}": "fr"}
    assert AT_FR.substitutions()["${link}"] == "at / fr"


def _entries(*entries: dict) -> list[SelectionEntry]:
    return [SelectionEntry.model_validate(e) for e in entries]


def test_battery_exclusions():
    exclusions = load_conversion_template("battery").parameter.exclude or []
    # An excluded area also excludes its clusters and the links it is an end of
    assert matches(Z_BATTERIES, exclusions)
    assert matches(Z_CLUSTER, exclusions)
    assert matches(FR_Z_LINK, exclusions)
    assert not matches(FR, exclusions)
    assert not matches(FR_INJ, exclusions)


def test_cluster_exclusion_with_area_placeholder():
    exclusions = _entries(
        entry("thermal", area="${area}", cluster="${area}_batteries_inj")
    )
    # ${area} stands for the area of the cluster, of the excluded type only
    assert matches(FR_INJ, exclusions)
    assert not matches(
        StudyObject(ObjectKind.THERMAL, area="it", cluster="fr_batteries_inj"),
        exclusions,
    )
    assert not matches(
        StudyObject(ObjectKind.RENEWABLE, area="fr", cluster="fr_batteries_inj"),
        exclusions,
    )
    assert not matches(FR_GAZ, exclusions)


def test_link_exclusion():
    exclusions = _entries(entry("link", link="fr / z_batteries"))
    assert matches(FR_Z_LINK, exclusions)
    assert not matches(FR, exclusions)
    assert not matches(Z_BATTERIES, exclusions)


BATTERY_ARTEFACTS = {
    "fr_thermal_fr_batteries_inj",
    "fr_z_batteries_link",
    "z_batteries_thermal_z_batteries_batteries_fr_1",
    "z_batteries_thermal_z_batteries_batteries_fr_2",
}


def _study_converter(
    study: Study,
    mode: str,
    models: Sequence[str] = (),
    template_folder: Optional[Path] = None,
) -> AntaresStudyConverter:
    return AntaresStudyConverter(
        study_input=study,
        logger=Logger(__name__, study.path),
        mode=mode,
        lib_paths=LIB_PATHS,
        models_to_convert=list(models),
        output_path=study.path.parent / "converter_output" / study.path.name,
        template_folder=template_folder,
    )


def _converter(
    tmp_path: Path,
    mode: str,
    models: list[str],
    template_folder: Optional[Path] = None,
) -> AntaresStudyConverter:
    input_path = tmp_path / "input" / BATTERY_STUDY.name
    shutil.copytree(BATTERY_STUDY, input_path)
    return _study_converter(read_study_local(input_path), mode, models, template_folder)


@pytest.mark.parametrize("mode", ["full", "hybrid"])
@pytest.mark.parametrize("excluding", [False, True])
def test_exclusions_are_local(tmp_path: Path, mode: str, excluding: bool):
    converter = _converter(tmp_path, mode, ["battery", "thermal", "link"])
    templates = converter.check_templates()
    if excluding:
        templates = exclude_battery_artefacts(templates)
    system, _ = converter.system_and_scenario_groups(templates)
    ids = {component.id for component in system.components}
    assert {"fr_battery", "fr_thermal_fr_nuclear_epr"} <= ids
    # What battery excludes only applies to battery: unless the thermal and
    # link templates exclude them too, the battery artefacts are converted
    assert ids & BATTERY_ARTEFACTS == (set() if excluding else BATTERY_ARTEFACTS)


def test_excluded_objects_stay_legacy_in_hybrid_mode(tmp_path: Path):
    converter = _converter(tmp_path, "hybrid", ["thermal", "link"])
    system, _ = converter.system_and_scenario_groups(
        exclude_battery_artefacts(converter.check_templates())
    )
    assert not {component.id for component in system.components} & BATTERY_ARTEFACTS
    # Not converted, so not deleted: the binding constraints referencing them
    # do not make the deletion fail
    delete_legacy_objects(
        converter.study, converter.areas, converter.legacy_objects, converter.logger
    )
    assert "fr_batteries_inj" in converter.study.get_areas()["fr"].get_thermals()
    assert "fr / z_batteries" in converter.study.get_links()


def test_instantiate_thermal():
    template = load_conversion_template("thermal")
    instance = template.instantiate(FR_GAZ.substitutions())
    component = instance.components[0]
    assert component.id == "fr_thermal_gaz"
    assert component.scenario_group == "thermal_fr_gaz_group"
    cluster = component.parameters[0].value.object_properties
    assert cluster is not None
    assert (cluster.area, cluster.cluster) == ("fr", "gaz")
    name = next(prop for prop in component.properties if prop.id == "name")
    assert name.value.constant == "gaz"
    deleted = instance.legacy_objects_to_delete[0].object_properties
    assert (deleted.type, deleted.area, deleted.cluster) == ("thermal", "fr", "gaz")
    # The template itself keeps its placeholders
    assert template.components[0].id == "${area}_thermal_${thermal}"


def test_instantiate_link_attributes():
    instance = load_conversion_template("link").instantiate(AT_FR.substitutions())
    assert instance.components[0].id == "at / fr_link"
    assert [c.component2 for c in instance.connections] == ["at_node", "fr_node"]
    assert [c.area for c in instance.area_connections] == ["at", "fr"]
    assert instance.legacy_objects_to_delete[0].object_properties.link == "at / fr"


def test_instantiate_battery_term_ids():
    # "%" and "." in binding constraint term ids are not interpreted
    instance = load_conversion_template("battery").instantiate(FR.substitutions())
    fields = {
        param.id: param.value.object_properties.field
        for param in instance.components[0].parameters
        if param.value.object_properties is not None
    }
    assert fields["efficiency_injection"] == "fr%z_batteries"
    assert fields["efficiency_withdrawal"] == "fr.fr_batteries_inj"


def test_instantiate_keeps_non_finite_constants():
    parameter = {"id": "max", "value": {"constant": float("inf")}}
    component = {"id": "${area}_c", "parameters": [parameter]}
    template = make_template([{"name": "area"}], components=[component])
    instance = template.instantiate(FR.substitutions())
    assert instance.components[0].parameters[0].value.constant == float("inf")


def test_study_objects_skip_excluded_and_disabled(
    local_study_w_links: Study, caplog: pytest.LogCaptureFixture
):
    study = local_study_w_links
    areas = study.get_areas()
    areas["fr"].create_renewable_cluster("pv", RenewableClusterProperties())
    areas["fr"].create_renewable_cluster(
        "pv_off", RenewableClusterProperties(enabled=False)
    )
    areas["it"].create_renewable_cluster(
        "it_off", RenewableClusterProperties(enabled=False)
    )
    exclude_it = [entry("area", area="it")]
    logger = logging.getLogger(__name__)

    renewable = with_entries(
        load_conversion_template("renewable_power_generation"), exclude=exclude_it
    )
    with caplog.at_level(logging.WARNING):
        objects = list(study_objects(renewable, study, areas, logger))
    assert objects == [StudyObject(ObjectKind.RENEWABLE, area="fr", cluster="pv")]
    # A disabled cluster is skipped with a warning, unless its area is excluded
    assert "'pv_off'" in caplog.text and "'it_off'" not in caplog.text

    # A link is excluded with either of its areas: "it" ends "at / it" and
    # "fr / it", "at" starts "at / fr" and "at / it"
    link = with_entries(load_conversion_template("link"), exclude=exclude_it)
    assert list(study_objects(link, study, areas, logger)) == [AT_FR]
    exclude_at = [{"id": "at", "object-properties": {"type": "area", "area": "at"}}]
    link = with_entries(load_conversion_template("link"), exclude=exclude_at)
    links = study_objects(link, study, areas, logger)
    assert [obj.link for obj in links] == ["fr / it"]


def _user_template(
    folder: Path, name: str, file_name: str = "user.yml", built_in: str = "load"
) -> None:
    """Write to `folder` the built-in template `built_in`, renamed `name` and
    converting only fr."""
    text = (DEFAULT_TEMPLATE_FOLDER / f"{built_in}.yml").read_text(encoding="utf-8")
    # The first one only: the template parameter of area.yml is also "area"
    text = text.replace(f"name: {built_in}", f"name: {name}", 1)
    include = (
        "    - name: area\n      include:\n"
        "        - {id: fr, object-properties: {type: area, area: fr}}\n"
    )
    text = text.replace("    - name: area\n", include)
    (folder / file_name).write_text(text, encoding="utf-8")


def test_user_template_in_hybrid_mode(fr_load: Study, tmp_path: Path):
    _user_template(tmp_path, "my_load")
    converter = _study_converter(fr_load, "hybrid", ["my_load"], tmp_path)
    converter.process_all()
    assert "fr_load_gems" in converter.output_system_path.read_text()
    # The legacy load it replaces is blanked
    load = converter.study.get_areas()["fr"].get_load_matrix()
    assert load.empty or not load.any(axis=None)


def test_user_template_with_built_in_name(tmp_path: Path):
    _user_template(tmp_path, "load")
    with pytest.raises(ValueError, match=r"\['load'\] .* built-in .* 'my_load'"):
        available_templates(LOGGER, tmp_path)


def test_invalid_user_template(tmp_path: Path):
    (tmp_path / "broken.yml").write_text("template:\n  name: broken\n")
    with pytest.raises(ValueError, match="broken.yml"):
        available_templates(LOGGER, tmp_path)


def test_user_templates_with_same_name(tmp_path: Path):
    _user_template(tmp_path, "my_load", "a.yml")
    _user_template(tmp_path, "my_load", "b.yml")
    with pytest.raises(ValueError, match=r"a\.yml and .*b\.yml .* 'my_load'"):
        available_templates(LOGGER, tmp_path)


def test_template_folder_warnings(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    # A .yaml file is not read: the folder has no template
    _user_template(tmp_path, "my_load", "old.yaml")
    with caplog.at_level(logging.WARNING):
        assert "my_load" not in available_templates(LOGGER, tmp_path)
    assert "['old.yaml']" in caplog.text and "has no conversion template" in caplog.text


def test_renamed_model_fails_before_copy(tmp_path: Path):
    with pytest.raises(ValueError, match="'hydro' .*renamed 'lt_storage'"):
        _converter(tmp_path, "hybrid", ["hydro"])
    assert not (tmp_path / "input" / "converter_output").exists()


def test_template_folder_needs_models(local_study: Study, tmp_path: Path):
    # Which built-in templates the user's replace is not known
    folder = tmp_path / "templates"
    folder.mkdir()
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="List the models to convert"):
        AntaresStudyConverter(
            local_study, LOGGER, output_path=output, template_folder=folder
        )
    assert not output.exists()


def test_select_templates():
    selected = select_templates(BUILT_IN_TEMPLATES, ["wind", "thermal*", "thermal"])
    assert list(selected) == ["wind", "thermal", "thermal_must_run"]
    with pytest.raises(ValueError, match=r"Unknown model 'hydro_\*'"):
        select_templates(BUILT_IN_TEMPLATES, ["wind", "hydro_*"])


def test_area_warning_in_hybrid_mode(
    local_study_w_areas: Study, caplog: pytest.LogCaptureFixture
):
    converter = _study_converter(local_study_w_areas, "hybrid", ["area", "load"])
    assert set(converter.selected_templates) == {"area", "load"}
    assert "'area' is converted in hybrid mode" in caplog.text


def test_area_connection_to_absent_component(fr_load: Study, tmp_path: Path):
    _user_template(tmp_path, "my_load")
    template = tmp_path / "user.yml"
    text = template.read_text(encoding="utf-8")
    template.write_text(
        text.replace("- component: ${area}_load", "- component: ${area}_laod"),
        encoding="utf-8",
    )
    converter = _study_converter(fr_load, "hybrid", ["my_load"], tmp_path)
    with pytest.raises(ValueError, match=r"converted system: \['fr_laod_gems'\]"):
        converter.process_all()
    # Stopped before the legacy load is blanked
    assert converter.study.get_areas()["fr"].get_load_matrix().any(axis=None)


def test_connection_to_absent_component(fr_load: Study):
    # No area template listed, and none added: fr_load has no fr_node
    converter = _study_converter(fr_load, "full", ["load"])
    with pytest.raises(ValueError, match=r"not in the converted system: \['fr_node'\]"):
        converter.process_all()
    assert not converter.output_system_path.exists()


@pytest.mark.parametrize("mode", ["full", "hybrid"])
def test_user_area_template(fr_load: Study, tmp_path: Path, mode: str):
    # Its own model, and only some areas: no built-in area added (full mode),
    # and it is not dropped (hybrid mode)
    _user_template(tmp_path, "my_area", built_in="area")
    template = tmp_path / "user.yml"
    template.write_text(
        template.read_text().replace("antares_legacy_models.area", "my_lib.node")
    )
    converter = _study_converter(fr_load, mode, ["my_area", "load"], tmp_path)
    system, _ = converter.system_and_scenario_groups(converter.selected_templates)
    models = {c.id: c.model for c in system.components}
    load_id = "fr_load" if mode == "full" else "fr_load_gems"
    assert models == {load_id: "antares_legacy_models.load", "fr_node": "my_lib.node"}


def test_must_run_clusters_go_to_thermal_must_run(local_study_w_thermal: Study):
    study = local_study_w_thermal
    areas = study.get_areas()
    areas["fr"].create_thermal_cluster("nuke", ThermalClusterProperties(must_run=True))
    logger = logging.getLogger(__name__)

    def clusters(model: str) -> list[str | None]:
        template = load_conversion_template(model)
        return [obj.cluster for obj in study_objects(template, study, areas, logger)]

    assert clusters("thermal") == ["gaz"]
    assert clusters("thermal_must_run") == ["nuke"]


def test_production_factor_clusters_go_to_their_template(local_study_w_areas: Study):
    study = local_study_w_areas
    areas = study.get_areas()
    for interpretation in TimeSeriesInterpretation:
        areas["fr"].create_renewable_cluster(
            interpretation.name,
            RenewableClusterProperties(ts_interpretation=interpretation),
        )

    assert _selected(load_conversion_template("renewable_power_generation"), study) == [
        ("fr", "power_generation")
    ]
    template = load_conversion_template("renewable_production_factor")
    assert _selected(template, study) == [("fr", "production_factor")]


@pytest.fixture
def study_w_clusters(local_study_with_st_storage: Study) -> Study:
    """Areas fr, it, at; links at / fr, at / it, fr / it.
    fr: thermal gaz, coal, it_gaz
    it: thermal it_gaz, coal"""
    study = local_study_with_st_storage
    areas = study.get_areas()
    areas["fr"].create_thermal_cluster("coal", ThermalClusterProperties())
    areas["fr"].create_thermal_cluster("it_gaz", ThermalClusterProperties())
    areas["it"].create_thermal_cluster("it_gaz", ThermalClusterProperties())
    areas["it"].create_thermal_cluster("coal", ThermalClusterProperties())
    return study


def _with_include(
    model: str, *include: dict, exclude: Sequence[dict] = ()
) -> ConversionTemplate:
    """The reference template of `model`, with `include` and `exclude`."""
    return with_entries(load_conversion_template(model), list(include), exclude)


def _selected(template: ConversionTemplate, study: Study) -> list:
    """The objects `template` is instantiated for, in study order: a link id,
    an area id, or (area, cluster)."""
    objects = study_objects(
        template, study, study.get_areas(), logging.getLogger(__name__)
    )
    return [
        (obj.area, obj.cluster) if obj.cluster else obj.link or obj.area
        for obj in objects
    ]


def test_include_selects(study_w_clusters: Study):
    # In study order, whatever the order of the entries
    area = _with_include("area", entry("area", area="it"), entry("area", area="fr"))
    assert _selected(area, study_w_clusters) == ["fr", "it"]
    # A named cluster
    thermal = _with_include("thermal", entry("thermal", area="fr", cluster="coal"))
    assert _selected(thermal, study_w_clusters) == [("fr", "coal")]
    # The union of the entries: all of fr, and only coal in it
    thermal = _with_include(
        "thermal",
        entry("area", area="fr"),
        entry("thermal", area="it", cluster="coal"),
    )
    assert _selected(thermal, study_w_clusters) == [
        ("fr", "gaz"),
        ("fr", "coal"),
        ("fr", "it_gaz"),
        ("it", "coal"),
    ]


def test_exclude_applies_after_include(study_w_clusters: Study):
    thermal = _with_include(
        "thermal",
        entry("area", area="fr"),
        entry("area", area="it"),
        exclude=[
            entry("thermal", area="fr", cluster="coal"),
            entry("area", area="it"),
        ],
    )
    assert _selected(thermal, study_w_clusters) == [("fr", "gaz"), ("fr", "it_gaz")]


def _filter_entry(type_: str, filter_: dict, **fields: str) -> dict:
    """An entry of `include` or `exclude` with `filter_`."""
    filtered = entry(type_, **fields)
    filtered["id"] += "_" + "_".join(filter_)
    filtered["object-properties"]["filter"] = filter_
    return filtered


def test_selection_by_cluster_properties(study_w_clusters: Study):
    areas = study_w_clusters.get_areas()
    areas["fr"].create_thermal_cluster("epr", ThermalClusterProperties(group="Nuclear"))
    areas["it"].create_thermal_cluster(
        "nuke", ThermalClusterProperties(group="nuclear")
    )
    # Strings compared case-insensitively
    nuclear = _filter_entry("thermal", {"group": "NUCLEAR"})
    thermal = _with_include("thermal", nuclear)
    assert _selected(thermal, study_w_clusters) == [("fr", "epr"), ("it", "nuke")]
    # Narrowed down to an area
    fr_nuclear = _filter_entry("thermal", {"group": "nuclear"}, area="fr")
    thermal = _with_include("thermal", fr_nuclear)
    assert _selected(thermal, study_w_clusters) == [("fr", "epr")]


def test_selection_by_area_and_link_properties(study_w_clusters: Study):
    study_w_clusters.get_areas()["it"].update_properties(
        AreaPropertiesUpdate(adequacy_patch_mode=AdequacyPatchMode.INSIDE)
    )
    study_w_clusters.get_links()["at / fr"].update_properties(
        LinkPropertiesUpdate(asset_type=AssetType.DC)
    )
    # Enums compared by value
    inside = _filter_entry("area", {"adequacy_patch_mode": "inside"})
    assert _selected(_with_include("area", inside), study_w_clusters) == ["it"]
    dc = _filter_entry("link", {"asset_type": "dc"})
    assert _selected(_with_include("link", dc), study_w_clusters) == ["at / fr"]


def test_selection_by_area_data(study_w_clusters: Study):
    areas = study_w_clusters.get_areas()
    areas["it"].hydro.update_properties(HydroPropertiesUpdate(reservoir=True))
    areas["at"].hydro.set_mod_series(pd.DataFrame(np.ones((365, 1))))
    # The conditions of a filter all apply: only fr has no inflows and no
    # reservoir (series empty or all zeros, as in the reference templates)
    no_hydro = _filter_entry("hydro", {"mod_inflows": None, "reservoir": False})
    hydro = with_entries(load_conversion_template("lt_storage"), exclude=[no_hydro])
    assert _selected(hydro, study_w_clusters) == ["at", "it"]
    # Narrowed down to an area
    no_hydro = _filter_entry("hydro", {"mod_inflows": None}, area="it")
    hydro = with_entries(load_conversion_template("lt_storage"), exclude=[no_hydro])
    assert _selected(hydro, study_w_clusters) == ["at", "fr"]


def test_selection_by_cluster_series(study_w_clusters: Study):
    # Only the coal cluster of fr has a non-zero series
    coal = study_w_clusters.get_areas()["fr"].get_thermals()["coal"]
    coal.set_series(pd.DataFrame(np.ones((8760, 1))))
    no_series = _filter_entry("thermal", {"thermal_series": None})
    thermal = with_entries(load_conversion_template("thermal"), exclude=[no_series])
    assert _selected(thermal, study_w_clusters) == [("fr", "coal")]


def test_user_include_keeps_the_must_run_split(study_w_clusters: Study):
    areas = study_w_clusters.get_areas()
    areas["fr"].create_thermal_cluster("nuke", ThermalClusterProperties(must_run=True))
    areas["it"].create_thermal_cluster("nuke", ThermalClusterProperties(must_run=True))
    # The reference exclusion on must_run applies after the user's include
    fr = entry("area", area="fr")
    assert _selected(_with_include("thermal_must_run", fr), study_w_clusters) == [
        ("fr", "nuke")
    ]


@pytest.mark.parametrize(
    "model, include, error",
    [
        # Each entry that matches nothing is named
        (
            "load",
            [entry("area", area="fr"), entry("area", area="de")],
            "'load'.*\\['area_de'\\] match no area",
        ),
        # fr / at is not an antares-craft link id: at / fr is
        ("link", [entry("link", link="fr / at")], "match no link"),
        # An area with no cluster of the template's type
        ("thermal", [entry("area", area="at")], "\\['area_at'\\] match no thermal"),
        # ${area} entries fail only if no area has such a cluster
        (
            "thermal",
            [entry("thermal", area="${area}", cluster="${area}_nuclear")],
            "match no thermal",
        ),
    ],
)
def test_include_must_match_the_study(
    study_w_clusters: Study, model: str, include: list[dict], error: str
):
    template = _with_include(model, *include)
    with pytest.raises(ValueError, match=error):
        check_include_matches_study(
            template, study_w_clusters, study_w_clusters.get_areas()
        )


def test_include_checked_before_exclude(study_w_clusters: Study):
    # An entry whose objects are all excluded is valid
    thermal = _with_include(
        "thermal",
        entry("thermal", area="it", cluster="coal"),
        exclude=[entry("area", area="it")],
    )
    check_include_matches_study(thermal, study_w_clusters, study_w_clusters.get_areas())
    assert _selected(thermal, study_w_clusters) == []


def test_include_filter_only_may_match_nothing(study_w_clusters: Study):
    # No id to misspell: e.g. a study without a cluster of this group
    thermal = _with_include("thermal", entry("thermal", filter={"group": "no_such"}))
    check_include_matches_study(thermal, study_w_clusters, study_w_clusters.get_areas())
    assert _selected(thermal, study_w_clusters) == []


def test_included_disabled_cluster(study_w_clusters: Study):
    areas = study_w_clusters.get_areas()
    areas["fr"].create_thermal_cluster("off", ThermalClusterProperties(enabled=False))
    thermal = _with_include("thermal", entry("thermal", area="fr", cluster="off"))
    # It exists, so including it is not an error (it is skipped when converted)
    check_include_matches_study(thermal, study_w_clusters, areas)


def test_include_checked_at_load(study_w_clusters: Study):
    converter = _study_converter(study_w_clusters, "full")
    converter.selected_templates = {
        "load": _with_include("load", entry("area", area="de"))
    }
    with pytest.raises(ValueError, match="\\['area_de'\\] match no area"):
        converter.check_templates()


def test_area_objects_not_listed_stay_legacy(study_w_clusters: Study):
    areas = study_w_clusters.get_areas()
    for area in ("fr", "it"):
        areas[area].set_load(create_dataframe_from_constant(8760, value=100))
    converter = _study_converter(study_w_clusters, "hybrid")
    load = _with_include("load", entry("area", area="fr"))
    system, _ = converter.system_and_scenario_groups({"load": load})
    assert [c.id for c in system.components] == ["fr_load_gems"]
    delete_legacy_objects(
        converter.study, converter.areas, converter.legacy_objects, converter.logger
    )
    # An area-level object is blanked, not deleted: only the listed one. A
    # blanked load reads back as zeros
    areas = converter.study.get_areas()
    assert [a for a in areas if areas[a].get_load_matrix().to_numpy().any()] == ["it"]


def test_duplicate_component_ids_from_link_ids(local_study: Study):
    # "a / b_c" and "a_b / c" both give the component id a_b_c_link
    for area in ("a", "b_c", "a_b", "c"):
        local_study.create_area(area)
    local_study.create_link(area_from="a", area_to="b_c")
    local_study.create_link(area_from="a_b", area_to="c")
    converter = _study_converter(local_study, "full")
    link = load_conversion_template("link")
    with pytest.raises(ValueError, match="Duplicate component ids.*'a_b_c_link'"):
        converter.system_and_scenario_groups({"link": link})

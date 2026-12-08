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
from typing import Optional

import pytest
from antares.craft.model.renewable import RenewableClusterProperties
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.converter import AntaresStudyConverter
from antares_gems_converter.input_converter.src.deletion import delete_legacy_objects
from antares_gems_converter.input_converter.src.logger import Logger
from antares_gems_converter.input_converter.src.parsing import (
    ComponentConversionConfig,
    ConversionTemplate,
    ObjectKind,
    ObjectProperties,
)
from antares_gems_converter.input_converter.src.scenario_builder import (
    legacy_sb_source,
    read_year_ts,
)
from antares_gems_converter.input_converter.src.templates import (
    MODEL_TEMPLATE_FOLDER,
    StudyObject,
    available_templates,
    is_excluded,
    load_conversion_template,
    study_objects,
)
from tests.input_converter.conftest import (
    LIB_PATHS,
    exclude_battery_artefacts,
    with_exclude,
)

BATTERY_STUDY = Path(__file__).parent / "resources" / "mini_test_batterie_BP23"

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
    "renewable": ObjectKind.RENEWABLE,
    "wind": ObjectKind.AREA,
    "misc_gen": ObjectKind.AREA,
    "lt_storage": ObjectKind.AREA,
    "ror": ObjectKind.AREA,
}


def test_for_each_covers_every_template():
    assert set(EXPECTED_FOR_EACH) == set(available_templates())


@pytest.mark.parametrize("model, kind", EXPECTED_FOR_EACH.items())
def test_for_each(model: str, kind: ObjectKind):
    assert load_conversion_template(model).for_each == kind


def _template(template_parameters: list[dict], **body: list) -> ConversionTemplate:
    return ConversionTemplate.model_validate(
        {
            "name": "test",
            "model": "lib.model",
            "template-parameters": template_parameters,
            "components": [{"id": "c", "parameters": []}],
            **body,
        }
    )


@pytest.mark.parametrize(
    "template_parameters, error",
    [
        ([], "exactly one template parameter, got 0"),
        ([{"name": "area"}, {"name": "link"}], "exactly one template parameter, got 2"),
        ([{"name": "zone"}], "named 'area' or 'link'"),
        ([{"name": "area", "cluster-type": "hydro"}], "cluster-type must be one of"),
        ([{"name": "link", "cluster-type": "thermal"}], "cluster-type must be one of"),
    ],
)
def test_invalid_template_parameters(template_parameters: list[dict], error: str):
    with pytest.raises(ValueError, match=error):
        _template(template_parameters)


@pytest.mark.parametrize(
    "object_properties",
    [
        {"type": "areas", "area": "z_batteries"},
        {"type": "link", "area": "z_batteries"},
        {"type": "thermal", "cluster": "inj"},
        {"type": "area", "area": "fr", "cluster": "fr_batteries_inj"},
    ],
)
def test_invalid_exclusion(object_properties: dict):
    exclude = [{"id": "e", "object-properties": object_properties}]
    with pytest.raises(ValueError, match="invalid exclusion"):
        _template([{"name": "area", "exclude": exclude}])


INJECTION_CLUSTER = {"type": "thermal", "area": "${area}", "cluster": "${area}_inj"}
FR_Z_LINK_EXCLUSION = {"type": "link", "link": "fr / z_batteries"}


@pytest.mark.parametrize(
    "template_parameter, object_properties, error",
    [
        # A cluster or link exclusion in a template that does not iterate over
        # its kind, e.g. the injection clusters in battery.yml
        ({"name": "area"}, INJECTION_CLUSTER, "only area exclusions apply"),
        ({"name": "area"}, FR_Z_LINK_EXCLUSION, "only area exclusions apply"),
        ({"name": "link"}, INJECTION_CLUSTER, "only area and link exclusions"),
        (
            {"name": "area", "cluster-type": "renewable"},
            INJECTION_CLUSTER,
            "only area and renewable exclusions",
        ),
        (
            {"name": "area", "cluster-type": "thermal"},
            FR_Z_LINK_EXCLUSION,
            "only area and thermal exclusions",
        ),
        # Placeholders other than ${area} in a cluster exclusion
        (
            {"name": "area"},
            {"type": "area", "area": "${area}"},
            "'\\${area}' is not substituted in an exclusion of type area",
        ),
        (
            {"name": "link"},
            {"type": "link", "link": "${area} / z_batteries"},
            "'\\${area}' is not substituted in an exclusion of type link",
        ),
        (
            {"name": "area", "cluster-type": "thermal"},
            {"type": "thermal", "area": "${area}", "cluster": "${thermal}"},
            "'\\${thermal}' is not substituted in an exclusion of type thermal",
        ),
    ],
)
def test_exclusion_that_never_matches(
    template_parameter: dict, object_properties: dict, error: str
):
    exclude = [{"id": "e", "object-properties": object_properties}]
    with pytest.raises(ValueError, match=error):
        _template([{**template_parameter, "exclude": exclude}])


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
    ],
)
def test_exclusion_that_can_match(template_parameter: dict, object_properties: dict):
    exclude = [{"id": "e", "object-properties": object_properties}]
    template = _template([{**template_parameter, "exclude": exclude}])
    assert len(template.excluded_objects) == 1


def test_unknown_link_attribute():
    component2 = "${link}.area_frm_id._node"
    connection = {
        "component1": "c",
        "port1": "p",
        "component2": component2,
        "port2": "p",
    }
    with pytest.raises(ValueError, match="unknown link attribute"):
        _template([{"name": "link"}], connections=[connection])


def test_study_object_substitutions():
    assert FR_GAZ.substitutions() == {"${area}": "fr", "${thermal}": "gaz"}
    assert FR.substitutions() == {"${area}": "fr"}
    assert AT_FR.substitutions()["${link}"] == "at / fr"


def test_read_year_ts(fr_wind: Study):
    sb = fr_wind.get_scenario_builder()
    sb.wind.get_area("fr").set_new_scenario([2])
    sb.thermal.get_cluster("fr", "gaz").set_new_scenario([3])
    sb.renewable.get_cluster("fr", "generation").set_new_scenario([4])
    sb.link.get_link("at / fr").set_new_scenario([5])

    wind = ObjectProperties(type="wind", area="fr")
    assert read_year_ts(sb, wind) == {0: 2}
    gaz = ObjectProperties(type="thermal", area="fr", cluster="gaz")
    assert read_year_ts(sb, gaz) == {0: 3}
    generation = ObjectProperties(type="renewable", area="fr", cluster="generation")
    assert read_year_ts(sb, generation) == {0: 4}
    assert read_year_ts(sb, ObjectProperties(type="link", link="at / fr")) == {0: 5}
    assert read_year_ts(None, wind) == {}


@pytest.mark.parametrize(
    "model, obj, source",
    [
        ("thermal", FR_GAZ, {"type": "thermal", "area": "fr", "cluster": "gaz"}),
        ("wind", FR, {"type": "wind", "area": "fr"}),
        # Several fields of the same object
        ("lt_storage", FR, {"type": "hydro", "area": "fr"}),
        ("link", AT_FR, {"type": "link", "link": "at / fr"}),
        # No object with a legacy SB entry
        ("st_storage", StudyObject(ObjectKind.ST_STORAGE, "fr", "s"), None),
    ],
)
def test_legacy_sb_source(model: str, obj: StudyObject, source: Optional[dict]):
    component = load_conversion_template(model).instantiate(obj.substitutions())
    found = legacy_sb_source(model, component.components[0])
    if source is None:
        assert found is None
    else:
        assert found is not None
        assert found.model_dump(exclude={"field"}, exclude_none=True) == source


def test_legacy_sb_source_several_objects():
    value = {"object-properties": {"type": "thermal", "area": "fr", "cluster": "gaz"}}
    other = {"object-properties": {"type": "thermal", "area": "fr", "cluster": "coal"}}
    component = ComponentConversionConfig.model_validate(
        {
            "id": "c",
            "parameters": [
                {"id": "p", "scenario-dependent": True, "value": value},
                {"id": "q", "scenario-dependent": True, "value": other},
            ],
        }
    )
    with pytest.raises(ValueError, match="component 'c'.*several legacy objects"):
        legacy_sb_source("t", component)
    # A parameter that is not scenario-dependent does not count
    component.parameters[1].scenario_dependent = False
    assert legacy_sb_source("t", component) == ObjectProperties(
        **value["object-properties"]
    )


def test_battery_exclusions():
    exclusions = load_conversion_template("battery").excluded_objects
    # An excluded area also excludes its clusters and the links it is an end of
    assert is_excluded(Z_BATTERIES, exclusions)
    assert is_excluded(Z_CLUSTER, exclusions)
    assert is_excluded(FR_Z_LINK, exclusions)
    assert not is_excluded(FR, exclusions)
    assert not is_excluded(FR_INJ, exclusions)


def test_cluster_exclusion_with_area_placeholder():
    exclusions = [
        ObjectProperties(
            type="thermal", area="${area}", cluster="${area}_batteries_inj"
        )
    ]
    # ${area} stands for the area of the cluster, of the excluded type only
    assert is_excluded(FR_INJ, exclusions)
    assert not is_excluded(
        StudyObject(ObjectKind.THERMAL, area="it", cluster="fr_batteries_inj"),
        exclusions,
    )
    assert not is_excluded(
        StudyObject(ObjectKind.RENEWABLE, area="fr", cluster="fr_batteries_inj"),
        exclusions,
    )
    assert not is_excluded(FR_GAZ, exclusions)


def test_link_exclusion():
    exclusions = [ObjectProperties(type="link", link="fr / z_batteries")]
    assert is_excluded(FR_Z_LINK, exclusions)
    assert not is_excluded(FR, exclusions)
    assert not is_excluded(Z_BATTERIES, exclusions)


BATTERY_ARTEFACTS = {
    "fr_thermal_fr_batteries_inj",
    "fr_z_batteries_link",
    "z_batteries_thermal_z_batteries_batteries_fr_1",
    "z_batteries_thermal_z_batteries_batteries_fr_2",
}


def _converter(
    tmp_path: Path,
    mode: str,
    models: list[str],
    template_folder: Optional[Path] = None,
) -> AntaresStudyConverter:
    input_path = tmp_path / "input" / BATTERY_STUDY.name
    shutil.copytree(BATTERY_STUDY, input_path)
    return AntaresStudyConverter(
        study_input=input_path,
        logger=Logger(__name__, str(input_path)),
        mode=mode,
        output_folder=tmp_path / "output",
        lib_paths=LIB_PATHS,
        models_to_convert=models,
        template_folder=template_folder,
    )


@pytest.mark.parametrize("mode", ["full", "hybrid"])
@pytest.mark.parametrize("excluding", [False, True])
def test_exclusions_are_local(tmp_path: Path, mode: str, excluding: bool):
    converter = _converter(tmp_path, mode, ["battery", "thermal", "link"])
    templates = converter.load_and_check_templates()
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
        exclude_battery_artefacts(converter.load_and_check_templates())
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


def test_instantiate_ignores_substitution_order():
    # "${link}" first would turn "${link}.area_from_id_node" into
    # "at / fr.area_from_id_node"
    substitutions = dict(reversed(AT_FR.substitutions().items()))
    instance = load_conversion_template("link").instantiate(substitutions)
    assert [c.component2 for c in instance.connections] == ["at_node", "fr_node"]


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
    template = _template([{"name": "area"}], components=[component])
    instance = template.instantiate(FR.substitutions())
    assert instance.components[0].parameters[0].value.constant == float("inf")


def test_instantiate_rejects_unresolved_placeholder():
    template = load_conversion_template("thermal")
    with pytest.raises(ValueError, match="unresolved placeholder"):
        template.instantiate(FR.substitutions())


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
    exclude_it = [{"id": "it", "object-properties": {"type": "area", "area": "it"}}]
    logger = logging.getLogger(__name__)

    renewable = with_exclude(load_conversion_template("renewable"), exclude_it)
    with caplog.at_level(logging.WARNING):
        objects = list(study_objects(renewable, study, areas, logger))
    assert objects == [StudyObject(ObjectKind.RENEWABLE, area="fr", cluster="pv")]
    # A disabled cluster is skipped with a warning, unless its area is excluded
    assert "'pv_off'" in caplog.text and "'it_off'" not in caplog.text

    # A link is excluded with either of its areas: "it" ends "at / it" and
    # "fr / it", "at" starts "at / fr" and "at / it"
    link = with_exclude(load_conversion_template("link"), exclude_it)
    assert list(study_objects(link, study, areas, logger)) == [AT_FR]
    exclude_at = [{"id": "at", "object-properties": {"type": "area", "area": "at"}}]
    link = with_exclude(load_conversion_template("link"), exclude_at)
    links = study_objects(link, study, areas, logger)
    assert [obj.link for obj in links] == ["fr / it"]


def _user_template(
    folder: Path, name: str, file_name: str = "user.yml", built_in: str = "load"
) -> None:
    """Write to `folder` the built-in template `built_in`, renamed `name`."""
    text = (MODEL_TEMPLATE_FOLDER / f"{built_in}.yml").read_text(encoding="utf-8")
    (folder / file_name).write_text(
        # The first one only: the template parameter of area.yml is also "area"
        text.replace(f"name: {built_in}", f"name: {name}", 1)
    )


def test_user_template_converted(fr_load: Study, tmp_path: Path):
    _user_template(tmp_path, "my_load")
    converter = AntaresStudyConverter(
        study_input=fr_load,
        logger=Logger(__name__, fr_load.path),
        lib_paths=LIB_PATHS,
        models_to_convert=["my_load"],
        output_folder=fr_load.path.parent / "converter_output",
        template_folder=tmp_path,
    )
    system, _ = converter.system_and_scenario_groups(
        converter.load_and_check_templates()
    )
    # Only fr has a load: the other areas are skipped, as with the built-in one
    assert [c.id for c in system.components if c.id.endswith("_load")] == ["fr_load"]


def test_user_template_with_built_in_name(tmp_path: Path):
    _user_template(tmp_path, "load")
    with pytest.raises(ValueError, match=r"\['load'\] .* name of a built-in"):
        available_templates(tmp_path)


def test_invalid_user_template(tmp_path: Path):
    (tmp_path / "broken.yml").write_text("template:\n  name: broken\n")
    with pytest.raises(ValueError, match="broken.yml"):
        available_templates(tmp_path)


def test_user_templates_with_same_name(tmp_path: Path):
    _user_template(tmp_path, "my_load", "a.yml")
    _user_template(tmp_path, "my_load", "b.yml")
    with pytest.raises(ValueError, match=r"a\.yml and .*b\.yml .* 'my_load'"):
        available_templates(tmp_path)


def test_template_folder_warnings(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    # A .yaml file is not read: the folder has no template
    _user_template(tmp_path, "my_load", "old.yaml")
    with caplog.at_level(logging.WARNING):
        assert "my_load" not in available_templates(tmp_path)
    assert "['old.yaml']" in caplog.text and "has no conversion template" in caplog.text


def test_renamed_model_fails_before_copy(tmp_path: Path):
    with pytest.raises(ValueError, match="'hydro' is now 'lt_storage'"):
        _converter(tmp_path, "hybrid", ["hydro"])
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("mode", ["full", "hybrid"])
def test_area_template_recognised_by_model(tmp_path: Path, mode: str):
    folder = tmp_path / "templates"
    folder.mkdir()
    _user_template(folder, "my_area", built_in="area")
    converter = _converter(tmp_path, mode, ["my_area", "load"], folder)
    # Full: replaces the built-in area; hybrid: dropped like it
    expected = ["my_area", "load"] if mode == "full" else ["load"]
    assert list(converter.load_and_check_templates()) == expected

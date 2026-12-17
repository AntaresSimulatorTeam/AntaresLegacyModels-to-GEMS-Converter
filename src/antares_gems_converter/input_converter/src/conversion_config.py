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

"""The YAML configuration file of the command line."""

from pathlib import Path
from typing import Annotated, Any, Optional

import yaml
from pydantic import (
    AfterValidator,
    BeforeValidator,
    DirectoryPath,
    Field,
    FilePath,
    ValidationError,
    model_validator,
)

from antares_gems_converter.input_converter.src.data_preprocessing.data_classes import (
    ConversionMode,
)
from antares_gems_converter.input_converter.src.parsing import ModifiedBaseModel

ROOT_KEY = "conversion"


def _expand_path(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    if not value.strip():
        # Path("") is the current directory
        raise ValueError("the path is empty")
    return Path(value).expanduser()


def _check_parent_exists(path: Path) -> Path:
    if not path.parent.is_dir():
        raise ValueError(f"the folder {path.parent} does not exist")
    return path


ExistingFile = Annotated[FilePath, BeforeValidator(_expand_path)]
ExistingFolder = Annotated[DirectoryPath, BeforeValidator(_expand_path)]
OutputFolder = Annotated[
    Path, BeforeValidator(_expand_path), AfterValidator(_check_parent_exists)
]


class ConversionConfig(ModifiedBaseModel):
    """The arguments of `AntaresStudyConverter` a user can set."""

    study_path: ExistingFolder
    output_path: OutputFolder
    lib_paths: Annotated[list[ExistingFile], Field(min_length=1)]
    mode: ConversionMode = ConversionMode.FULL
    overwrite: bool = False
    models_to_convert: Optional[Annotated[list[str], Field(min_length=1)]] = None
    template_folder: Optional[ExistingFolder] = None
    external_data_folder: Optional[ExistingFolder] = None
    modeler_scenario_builder_file: Optional[ExistingFile] = None
    copy_all: bool = True

    @model_validator(mode="before")
    @classmethod
    def _drop_empty_keys(cls, data: Any) -> Any:
        """A key without value is the same as no key."""
        if not isinstance(data, dict):
            return data
        return {key: value for key, value in data.items() if value is not None}


def _describe_errors(error: ValidationError) -> str:
    """One line per error: the key, what is wrong and the value read."""
    lines = []
    for details in error.errors():
        key = ".".join(str(part) for part in details["loc"]) or ROOT_KEY
        line = f"  {key}: {details['msg']}"
        if details["type"] != "missing":
            line += f" (got '{details['input']}')"
        lines.append(line)
    return "\n".join(lines)


def read_conversion_config(path: Path) -> ConversionConfig:
    try:
        tree = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise ValueError(f"{path} is not a valid YAML file: {e}") from e
    if not isinstance(tree, dict) or list(tree) != [ROOT_KEY]:
        raise ValueError(f"{path} must have a single root key, '{ROOT_KEY}'")
    try:
        return ConversionConfig.model_validate(tree[ROOT_KEY])
    except ValidationError as e:
        raise ValueError(
            f"Invalid configuration file {path}:\n{_describe_errors(e)}"
        ) from e

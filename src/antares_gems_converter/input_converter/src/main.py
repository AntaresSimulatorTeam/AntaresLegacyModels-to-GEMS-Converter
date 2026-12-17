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
import os
import sys
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from pathlib import Path

from .conversion_config import read_conversion_config
from .converter import AntaresStudyConverter
from .logger import Logger

LOGGER_PATH: str = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data/logging.log"
)


class CreateFileIfMissing:
    """
    Argparse type that accepts a file path and creates the file if it doesn't exist.
    Fails if the path points to an existing directory or if the parent directory is missing.
    """

    def __call__(self, string: str) -> Path:
        path = Path(string).expanduser().resolve()

        if path.exists() and not path.is_file():
            raise ArgumentTypeError(f"Path exists and is not a file: '{path}'")

        if not path.parent.exists():
            raise ArgumentTypeError(f"Parent directory does not exist: '{path.parent}'")

        if not path.exists():
            try:
                path.touch()
            except Exception as e:
                raise ArgumentTypeError(f"Failed to create file: {e}")

        return path


def existing_file(string: str) -> Path:
    """Argparse type that accepts the path of an existing file."""
    path = Path(string).expanduser()
    if not path.is_file():
        raise ArgumentTypeError(f"The file does not exist: '{path}'")
    return path


def parse_commandline() -> Namespace:
    """Parse command-line arguments using argparse to specify configuration file paths,
    logging options, and version display. Returns the parsed arguments."""
    parser = ArgumentParser()
    parser.add_argument(
        "-c",
        "--conf",
        type=existing_file,
        help="Give the path of the YAML configuration file",
        required=True,
    )
    parser.add_argument(
        "-l",
        "--logging",
        type=CreateFileIfMissing(),
        help="Give the path of the logger file",
        default=LOGGER_PATH,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_commandline()
    log_path = args.logging
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger: logging.Logger = Logger(__name__, log_path)

    try:
        config = read_conversion_config(args.conf)
    except ValueError as e:
        sys.exit(f"Aborting: {e}")

    converter = AntaresStudyConverter(
        study_input=config.study_path,
        logger=logger,
        mode=config.mode.value,
        output_path=config.output_path,
        lib_paths=[str(path) for path in config.lib_paths],
        models_to_convert=config.models_to_convert,
        copy_all=config.copy_all,
        external_data_folder=config.external_data_folder,
        modeler_scenario_builder_file=config.modeler_scenario_builder_file,
        template_folder=config.template_folder,
        overwrite=config.overwrite,
    )
    converter.process_all()


if __name__ == "__main__":
    main()

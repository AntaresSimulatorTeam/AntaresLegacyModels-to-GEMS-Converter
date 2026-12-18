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

import pytest
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.converter import AntaresStudyConverter
from tests.input_converter.conftest import DEFAULT_TEMPLATES, LIB_PATHS


@pytest.mark.parametrize(
    "mode, not_converted",
    # Not the templates of reference_models/ (battery...): only if listed
    [("full", set()), ("hybrid", {"area"})],
)
def test_default_models(
    local_study_w_areas: Study, tmp_path: Path, mode: str, not_converted: set[str]
) -> None:
    converter = AntaresStudyConverter(
        study_input=local_study_w_areas,
        logger=logging.getLogger(__name__),
        mode=mode,
        output_path=tmp_path / "output" / local_study_w_areas.name,
        # The library of the Antares legacy models is enough
        lib_paths=LIB_PATHS[:1],
    )
    assert set(converter.selected_templates) == set(DEFAULT_TEMPLATES) - not_converted
    converter.process_all()
    assert converter.output_system_path.is_file()

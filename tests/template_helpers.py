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
"""Build conversion templates with `values` and `exclude` entries."""
from typing import Optional, Sequence

from antares_gems_converter.input_converter.src.parsing import ConversionTemplate


def entry(type_: str, **fields: str) -> dict:
    """An entry of `values` or `exclude`, its id made of its fields."""
    return {
        "id": "_".join([type_, *fields.values()]),
        "object-properties": {"type": type_, **fields},
    }


def with_entries(
    template: ConversionTemplate,
    values: Optional[list[dict]] = None,
    exclude: Sequence[dict] = (),
) -> ConversionTemplate:
    """A copy of `template` with `values`, if given, and `exclude` added to
    its own exclusions."""
    # exclude_unset: a dumped `values: None` would read as `values:` left empty
    data = template.model_dump(exclude_unset=True)
    parameter = data["template_parameters"][0]
    if values is not None:
        parameter["values"] = values
    parameter["exclude"] = (parameter.get("exclude") or []) + list(exclude)
    return ConversionTemplate.model_validate(data)

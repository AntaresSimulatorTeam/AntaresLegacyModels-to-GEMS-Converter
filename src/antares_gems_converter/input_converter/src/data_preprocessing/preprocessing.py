from pathlib import Path
from typing import Any, Union

import numpy as np
import pandas as pd
from antares.craft.model.binding_constraint import (
    BindingConstraint,
    BindingConstraintFrequency,
    BindingConstraintOperator,
    ConstraintTerm,
)
from antares.craft.model.link import Link
from antares.craft.model.study import Study

from antares_gems_converter.input_converter.src.config import (
    MATRIX_TYPES_TO_GET_METHOD,
    TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD,
    TIMESERIES_NAME_TO_METHOD,
)
from antares_gems_converter.input_converter.src.data_preprocessing.data_classes import (
    ConversionMode,
)
from antares_gems_converter.input_converter.src.parsing import (
    ConversionValue,
    ObjectProperties,
    Operand,
    Operation,
)
from antares_gems_converter.input_converter.src.utils import (
    save_to_file,
)

SERIES_FOLDER = "data-series"
# The right-hand sides of a binding constraint: {field: {operator: the matrix
# getter}}; rhs is ambiguous for both, rhs_less and rhs_greater give its bounds
RHS_FIELDS: dict[str, dict[BindingConstraintOperator, str]] = {
    "rhs": {
        BindingConstraintOperator.LESS: "get_less_term_matrix",
        BindingConstraintOperator.GREATER: "get_greater_term_matrix",
        BindingConstraintOperator.EQUAL: "get_equal_term_matrix",
    },
    "rhs_less": {
        BindingConstraintOperator.LESS: "get_less_term_matrix",
        BindingConstraintOperator.BOTH: "get_less_term_matrix",
        BindingConstraintOperator.EQUAL: "get_equal_term_matrix",
    },
    "rhs_greater": {
        BindingConstraintOperator.GREATER: "get_greater_term_matrix",
        BindingConstraintOperator.BOTH: "get_greater_term_matrix",
        BindingConstraintOperator.EQUAL: "get_equal_term_matrix",
    },
}


def binding_constraint_rhs(
    binding: BindingConstraint, field: str
) -> Union[float, pd.DataFrame]:
    """The right-hand side `field` of `binding` (rhs: that of its operator,
    rhs_less: upper bound, rhs_greater: lower bound), hourly; 0 when the
    matrix is empty (the Antares default). A ValueError is raised when the
    operator has no such right-hand side.

    The matrix of a daily or weekly constraint has one row per day: each day
    gives its value / 24 to each of its hours, which the GEMS model sums over
    the day or the week."""
    operator = binding.properties.operator
    getter = RHS_FIELDS[field].get(operator)
    if getter is None:
        hint = ": use rhs_less and rhs_greater" if field == "rhs" else ""
        raise ValueError(
            f"Binding constraint '{binding.id}': no {field} for operator "
            f"{operator.value}{hint}"
        )
    matrix: pd.DataFrame = getattr(binding, getter)()
    if matrix.empty:
        return 0.0
    if binding.properties.time_step == BindingConstraintFrequency.HOURLY:
        return matrix
    return pd.DataFrame(np.repeat(matrix.to_numpy() / 24, 24, axis=0))


class ModelConversionPreprocessor:
    param_id: str

    def __init__(self, study: Study, mode: ConversionMode, output_folder: Path):
        # Values computed by an earlier parameter, referenced by `divide_by`.
        # Per instance: a class-level dict leaked values across conversions.
        self.preprocessed_values: dict[str, float] = {}
        self.study = study
        self.mode = mode
        self.output_folder = output_folder
        self.output_file = Path(".")
        self.file_path = Path(".")

    def calculate_matrix_data_values(
        self, obj: ConversionValue, type_resource: str
    ) -> pd.DataFrame:
        if not obj.object_properties or not obj.object_properties.area:
            raise ValueError(
                f"Object properties and its area from {obj} must not be None"
            )
        area: str = obj.object_properties.area
        return getattr(
            self.study.get_areas()[area], MATRIX_TYPES_TO_GET_METHOD[type_resource]
        )()

    def calculate_link_data_values(self, obj: ConversionValue) -> pd.DataFrame:
        if (
            not obj.object_properties
            or not obj.object_properties.link
            or not obj.object_properties.field
        ):
            raise ValueError(
                f"Object properties, its link, and field from {obj} must not be None"
            )
        link_id = obj.object_properties.link

        link: Link = self.study.get_links()[link_id]
        return getattr(link, TIMESERIES_NAME_TO_METHOD[obj.object_properties.field])()

    def calculate_cluster_data_values(
        self, type_resource: str, obj: ConversionValue
    ) -> Union[Any, pd.DataFrame]:
        if (
            not obj.object_properties
            or not obj.object_properties.area
            or not obj.object_properties.field
        ):
            raise ValueError(
                f"Object properties, its area, and field from {obj} must not be None"
            )
        area: str = obj.object_properties.area
        if area not in self.study.get_areas():
            raise KeyError(f"Area {area} is not found in the study")
        cluster = getattr(
            self.study.get_areas()[area],
            TEMPLATE_CLUSTER_TYPE_TO_GET_METHOD[type_resource],
        )()[obj.object_properties.cluster]
        if obj.object_properties.field in TIMESERIES_NAME_TO_METHOD:
            time_series = getattr(
                cluster, TIMESERIES_NAME_TO_METHOD[obj.object_properties.field]
            )()
        else:
            cluster_properties = getattr(cluster, "properties")
            field_name = obj.object_properties.field
            value = getattr(cluster_properties, field_name)
            if value is None:
                raise ValueError(
                    f"Parameter {field_name} of {cluster.name} in area {area} is None."
                )
            if type_resource == "thermal":
                self.preprocessed_values[self.param_id] = value
            return value
        return time_series

    def calculate_binding_constraint_data_values(
        self, obj: ConversionValue
    ) -> Union[float, pd.Series, pd.DataFrame]:
        if (
            not obj.object_properties
            or not obj.object_properties.field
            or not obj.object_properties.binding_constraint_id
        ):
            raise ValueError(
                f"Object properties, its field, and binding constraint ID from {obj} must not be None"
            )
        binding: BindingConstraint = self.study.get_binding_constraints()[
            obj.object_properties.binding_constraint_id
        ]
        if obj.object_properties.field in RHS_FIELDS:
            return binding_constraint_rhs(binding, obj.object_properties.field)
        terms = binding.get_terms()
        # Not a KeyError, which the converter only logs: a misspelt term id
        # would silently stop the template's conversion
        if obj.object_properties.field not in terms:
            raise ValueError(
                f"Binding constraint '{binding.id}': field "
                f"'{obj.object_properties.field}' is neither one of "
                f"{list(RHS_FIELDS)} nor a term, expected one of {list(terms)}"
            )
        term: ConstraintTerm = terms[obj.object_properties.field]
        return term.weight

    def calculate_area_data_values(self, obj: ConversionValue) -> float:
        if (
            not obj.object_properties
            or not obj.object_properties.area
            or not obj.object_properties.field
        ):
            raise ValueError(
                f"Object properties, its area, and field from {obj} must not be None"
            )
        area_id: str = obj.object_properties.area
        if area_id not in self.study.get_areas():
            raise KeyError(f"Area {area_id} is not found in the study")
        area_properties = self.study.get_areas()[area_id].properties
        value = getattr(area_properties, obj.object_properties.field)
        if value is None:
            raise ValueError(
                f"Field {obj.object_properties.field} of area {area_id} is None."
            )
        return value

    def calculate_hydro_data_values(
        self, obj: ConversionValue
    ) -> Union[Any, pd.DataFrame]:
        if (
            not obj.object_properties
            or not obj.object_properties.area
            or not obj.object_properties.field
        ):
            raise ValueError(
                f"Object properties, its area, and field from {obj} must not be None"
            )
        area: str = obj.object_properties.area
        if area not in self.study.get_areas():
            raise KeyError(f"Area {area} is not found in the study")
        hydro = getattr(self.study.get_areas()[area], "hydro")
        if obj.object_properties.field in TIMESERIES_NAME_TO_METHOD:
            time_series = getattr(
                hydro, TIMESERIES_NAME_TO_METHOD[obj.object_properties.field]
            )()
            if obj.object_properties.field in ["maxpower", "reservoir_levels"]:
                time_series = (
                    time_series.loc[time_series.index.repeat(24)]
                    .copy()
                    .reset_index(drop=True)
                )
            elif obj.object_properties.field in ["mod_inflows"]:
                time_series = (
                    time_series.loc[time_series.index.repeat(24)]
                    .copy()
                    .reset_index(drop=True)
                    / 24
                )
        else:
            hydro_properties = getattr(hydro, "properties")
            field_name = obj.object_properties.field
            value = getattr(hydro_properties, field_name)
            if field_name == "overflow_spilled_cost_difference":
                value += self.study.get_areas()[area].properties.energy_cost_spilled
            return value
        return time_series

    def _raw_value(self, obj: ConversionValue) -> Any:
        """The scalar or the full time series that `obj` reads from the study."""
        if obj.object_properties is None or obj.object_properties.type is None:
            raise ValueError(f"Object properties {obj} must not be None")
        type_resource: str = obj.object_properties.type
        if type_resource == "area":
            return self.calculate_area_data_values(obj)
        elif type_resource in ["load", "wind", "solar", "misc_gen"]:
            return self.calculate_matrix_data_values(obj, type_resource)
        elif type_resource == "binding_constraint":
            return self.calculate_binding_constraint_data_values(obj)
        elif type_resource == "link":
            return self.calculate_link_data_values(obj)
        elif type_resource in ["st_storage", "thermal", "renewable"]:
            return self.calculate_cluster_data_values(type_resource, obj)
        elif type_resource in ["hydro"]:
            return self.calculate_hydro_data_values(obj)
        return pd.DataFrame()

    def num_series(self, value_content: ConversionValue) -> int:
        """Number of time series (columns) that `value_content` reads: 1 for a
        constant, a scalar or a single column."""
        if value_content.constant is not None or value_content.column is not None:
            return 1
        value_content.check_validity()
        data = self._raw_value(value_content)
        return data.shape[1] if isinstance(data, pd.DataFrame) else 1

    def calculate_value(
        self, obj: ConversionValue, component_id: str
    ) -> Union[float, str]:
        self.file_path = Path(f"{self.param_id}_{component_id.replace(' / ','_')}.tsv")
        self.output_file = self.output_folder / "input" / SERIES_FOLDER / self.file_path

        data = self._raw_value(obj)
        if not isinstance(data, pd.DataFrame) and obj.operation is None:
            # A scalar or a property (string, enum...), read as is; a number
            # can be an operand of another parameter
            if isinstance(data, (int, float)) and not isinstance(data, bool):
                self.preprocessed_values[self.param_id] = float(data)
            return data
        values: Union[pd.DataFrame, pd.Series, float, int] = data
        # A single series: the column read, or the only column of the matrix
        if isinstance(data, pd.DataFrame) and (
            obj.column is not None or data.shape[1] == 1
        ):
            # An absent column must be excluded by the template's filter
            if obj.column is not None and obj.column >= data.shape[1]:
                props = obj.object_properties
                raise ValueError(
                    f"Area '{props and props.area}': its {props and props.type} "
                    f"matrix has no column {obj.column}; exclude this area with "
                    f"a filter in the template"
                )
            values = data.iloc[:, obj.column or 0]
        if obj.operation is not None:
            values = self._resolved(obj.operation).execute(
                values, self.preprocessed_values
            )
        if isinstance(values, pd.Series) and values.nunique(dropna=False) == 1:
            # A constant series is written as a scalar (NaN counts as a value)
            values = float(values.iloc[0])
        if isinstance(values, (int, float)):
            self.preprocessed_values[self.param_id] = float(values)
            return float(values)
        save_to_file(values, self.output_file)
        return str(self.file_path).removesuffix(".tsv")

    def _resolved(self, operation: Operation) -> Operation:
        """`operation`, its operands read from the study when they are objects."""
        operands = operation.operands
        if not any(isinstance(operand, ObjectProperties) for operand in operands):
            return operation
        return operation.with_operands([self._read_operand(o) for o in operands])

    def _read_operand(self, operand: Operand) -> Operand:
        """`operand`, read from the study when it is an object."""
        if not isinstance(operand, ObjectProperties):
            return operand
        value = self._raw_value(ConversionValue(object_properties=operand))
        # The read may record the operand under the current parameter id
        self.preprocessed_values.pop(self.param_id, None)
        if isinstance(value, (pd.DataFrame, pd.Series)):
            raise ValueError(f"Operand {operand} must be a scalar, not a time series")
        return float(value)

    def convert_param_value(
        self, id: str, value_content: ConversionValue, component_id: str
    ) -> Union[str, float]:
        self.param_id = id
        if value_content.constant is not None:
            return value_content.constant
        value_content.check_validity()
        return self.calculate_value(value_content, component_id)

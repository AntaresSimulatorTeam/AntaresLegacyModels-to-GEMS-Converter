from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from antares.craft.model.binding_constraint import (
    BindingConstraint,
    BindingConstraintFrequency,
    BindingConstraintOperator,
    ConstraintTerm,
)
from antares.craft.model.link import Link
from antares.craft.model.st_storage import AdditionalConstraintVariable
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
    ExternalData,
    ObjectProperties,
    Operand,
    Operation,
    PropertyConversionValue,
)
from antares_gems_converter.input_converter.src.utils import (
    save_to_file,
)

SERIES_FOLDER = "data-series"
HOURS_PER_YEAR = 8760
HOURS_PER_WEEK = 168
STORAGE_CONSTRAINT_FIELDS = (
    "hourly_bound",
    "is_hour_constrained",
    "injection_weight",
    "withdrawal_weight",
)
EXTERNAL_DATA_SEPARATORS = {".csv": ",", ".tsv": "\t"}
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


def binding_constraint_rhs(binding: BindingConstraint, field: str) -> pd.DataFrame:
    """The right-hand side `field` of `binding` (rhs: that of its operator,
    rhs_less: upper bound, rhs_greater: lower bound), for the 8760 hours
    of the year (the matrices cover a leap year); zeros when the study gives no
    matrix. A ValueError is raised when the operator has no such right-hand side.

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
    if binding.properties.time_step != BindingConstraintFrequency.HOURLY:
        matrix = pd.DataFrame(np.repeat(matrix.to_numpy() / 24, 24, axis=0))
    return matrix.iloc[:HOURS_PER_YEAR]


class ModelConversionPreprocessor:
    param_id: str

    def __init__(
        self,
        study: Study,
        mode: ConversionMode,
        output_folder: Path,
        external_data_folder: Optional[Path] = None,
    ):
        # Numeric values of earlier parameters, referenced by an operation.
        # Per instance: a class-level dict leaked values across conversions.
        self.preprocessed_values: dict[str, float] = {}
        self.study = study
        self.mode = mode
        self.output_folder = output_folder
        self.external_data_folder = external_data_folder
        # Files of the external data folder, read once: (path, is a table) -> data
        self._external_files: dict[tuple[Path, bool], pd.DataFrame] = {}
        self.output_file = Path(".")
        self.file_path = Path(".")

    def _external_path(self, file: str) -> tuple[Path, str]:
        """The path of `file` in the external data folder, and its separator."""
        if self.external_data_folder is None:
            raise ValueError(
                f"external-data '{file}': no external_data_folder is configured"
            )
        folder = self.external_data_folder.resolve()
        path = (folder / file).resolve()
        if not path.is_relative_to(folder):
            raise ValueError(f"external-data '{file}' is outside {folder}")
        if path.suffix not in EXTERNAL_DATA_SEPARATORS:
            raise ValueError(f"external-data '{file}': expected a .csv or .tsv file")
        if not path.is_file():
            raise ValueError(f"external-data '{file}' not found in {folder}")
        return path, EXTERNAL_DATA_SEPARATORS[path.suffix]

    def _read_external(self, file: str, is_table: bool) -> pd.DataFrame:
        """The series file (numbers) or the keyed table (text, first column as
        index) `file`, read once. A .csv has a header row, a .tsv has none."""
        path, sep = self._external_path(file)
        if (path, is_table) in self._external_files:
            return self._external_files[(path, is_table)]
        try:
            # The header is read as a row: pandas then rejects the rows wider than it.
            # Only an empty cell is missing: "NA" or "None" may be a key or a text
            data = pd.read_csv(
                path,
                sep=sep,
                header=None,
                dtype=str,
                skipinitialspace=True,
                keep_default_na=False,
                na_values=[""],
            )
            if path.suffix == ".csv":
                header, data = data.iloc[0], data.iloc[1:]
                if pd.to_numeric(header, errors="coerce").notna().all():
                    raise ValueError("a header row is needed")
                if header.isna().any() or not header.is_unique:
                    raise ValueError("header names must be non-empty and unique")
                if data.empty:
                    raise ValueError("no row after the header")
            if is_table:
                data = data.set_axis(header, axis=1).set_index(header[0])
                if not data.index.is_unique:
                    raise ValueError("the table has duplicate keys")
            else:
                data = data.astype(float)
                if not np.isfinite(data.to_numpy()).all():
                    raise ValueError("empty, nan or infinite values")
        except ValueError as e:
            raise ValueError(
                f"external-data '{file}': {e} (separator: ',' for .csv, tab for "
                ".tsv; decimal separator: '.')"
            ) from e
        self._external_files[(path, is_table)] = data
        return data

    def _read_external_cell(
        self, external: ExternalData, as_number: bool
    ) -> Union[float, str]:
        assert external.cell is not None
        table = self._read_external(external.file, is_table=True)
        key, field = external.cell.key, external.cell.field
        label = f"external-data '{external.file}', key '{key}', field '{field}'"
        if key not in table.index or field not in table.columns:
            raise ValueError(f"{label}: not in the table")
        value = table.at[key, field]
        if pd.isna(value):
            raise ValueError(f"{label}: empty")
        if not as_number:
            return str(value)
        number = pd.to_numeric(value, errors="coerce")
        if not np.isfinite(number):
            raise ValueError(
                f"{label}: '{value}' is not a number (decimal separator: '.')"
            )
        return float(number)

    def _cell_value(self, obj: ConversionValue) -> Union[float, str]:
        """The value of an external-data cell: a number for a parameter, the
        text for a property (a number if an operation applies)."""
        assert obj.external_data is not None
        as_number = obj.operation is not None or not isinstance(
            obj, PropertyConversionValue
        )
        value = self._read_external_cell(obj.external_data, as_number)
        if obj.operation is not None:
            operation = self._resolved(obj.operation)
            value = float(operation.execute(float(value), self.preprocessed_values))
        if isinstance(value, float):
            self.preprocessed_values[self.param_id] = value
        return value

    @staticmethod
    def _check_external_shape(
        file: str,
        values: Union[pd.DataFrame, pd.Series],
        time_dependent: bool,
        scenario_dependent: bool,
    ) -> None:
        rows = len(values)
        columns = 1 if isinstance(values, pd.Series) else values.shape[1]
        expected_rows = HOURS_PER_YEAR if time_dependent else 1
        if rows != expected_rows or (not scenario_dependent and columns != 1):
            raise ValueError(
                f"external-data '{file}': {rows} rows and {columns} columns, "
                f"expected {expected_rows} rows"
                + ("" if scenario_dependent else " and 1 column")
            )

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

    def calculate_storage_constraint_data_values(
        self, obj: ConversionValue
    ) -> Union[float, pd.DataFrame]:
        """A field of an additional constraint of a short-term storage, the
        weighted sum of its injection and withdrawal over the hours of an
        occurrence against the sum of the hourly bounds:
        - hourly_bound: the right-hand side series;
        - injection_weight, withdrawal_weight: given by the constraint variable;
        - is_hour_constrained: 1 for the hours of an occurrence, else 0. Only
          this field reads an occurrence, <constraint id>_<index from 0>.
        """
        source = obj.object_properties
        if not source or not (
            source.area and source.cluster and source.storage_constraint
        ):
            raise ValueError(
                f"Object properties, its area, cluster and storage_constraint from "
                f"{obj} must not be None"
            )
        if source.field not in STORAGE_CONSTRAINT_FIELDS:
            raise ValueError(
                f"Unknown field '{source.field}' of a st_storage_constraint, "
                f"expected one of {STORAGE_CONSTRAINT_FIELDS}"
            )
        storage = self.study.get_areas()[source.area].get_st_storages()[source.cluster]
        constraints = storage.get_constraints()
        if source.field == "is_hour_constrained":
            constraint_id, _, index = source.storage_constraint.rpartition("_")
            occurrence = constraints[constraint_id].occurrences[int(index)]
            return self._weekly_mask(occurrence.hours)
        constraint = constraints[source.storage_constraint]
        if source.field == "hourly_bound":
            # The matrix may cover a leap year
            matrix = storage.get_constraint_term(constraint.id)
            return matrix.iloc[:HOURS_PER_YEAR]
        injection = source.field == "injection_weight"
        if constraint.variable == AdditionalConstraintVariable.INJECTION:
            return 1.0 if injection else 0.0
        if constraint.variable == AdditionalConstraintVariable.WITHDRAWAL:
            return 0.0 if injection else 1.0
        # netting: the variation of the level without inflows
        if injection:
            return storage.properties.efficiency
        efficiency_withdrawal = storage.properties.efficiency_withdrawal
        return -(1.0 if efficiency_withdrawal is None else efficiency_withdrawal)

    def _weekly_mask(self, hours: list[int]) -> pd.DataFrame:
        """1 for the `hours` (1 to 168) of each week of the year, else 0. The
        rows are the hours of the year, and the weeks start on the first
        simulated day of the study."""
        parameters = self.study.get_settings().general_parameters
        first_hour = (parameters.simulation_start - 1) * 24
        hour_of_week = (np.arange(HOURS_PER_YEAR) - first_hour) % HOURS_PER_WEEK + 1
        return pd.DataFrame(np.isin(hour_of_week, hours).astype(int))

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
        """The scalar or the full time series that `obj` reads from the study
        or from an external series file."""
        if obj.external_data is not None:
            return self._read_external(obj.external_data.file, is_table=False)
        # Not a constant (handled by the callers): object-properties is set
        assert obj.object_properties is not None
        type_resource: str = obj.object_properties.type
        if type_resource == "area":
            return self.calculate_area_data_values(obj)
        elif type_resource in ["load", "wind", "solar", "misc_gen"]:
            return self.calculate_matrix_data_values(obj, type_resource)
        elif type_resource == "binding_constraint":
            return self.calculate_binding_constraint_data_values(obj)
        elif type_resource == "st_storage_constraint":
            return self.calculate_storage_constraint_data_values(obj)
        elif type_resource == "link":
            return self.calculate_link_data_values(obj)
        elif type_resource in ["st_storage", "thermal", "renewable"]:
            return self.calculate_cluster_data_values(type_resource, obj)
        # The last of parsing.ALLOWED_TYPES, checked at load
        return self.calculate_hydro_data_values(obj)

    @staticmethod
    def _is_max(value_content: ConversionValue) -> bool:
        """Whether the value is the maximum of a series or a matrix: a scalar."""
        operation = value_content.operation
        return operation is not None and operation.type == "max"

    def num_series(self, value_content: ConversionValue) -> int:
        """Number of time series (columns) that `value_content` reads: 1 for a
        constant, a scalar, a single column or a maximum."""
        if (
            value_content.constant is not None
            or value_content.column is not None
            or self._is_max(value_content)
        ):
            return 1
        data = self._raw_value(value_content)
        return data.shape[1] if isinstance(data, pd.DataFrame) else 1

    def calculate_value(
        self,
        obj: ConversionValue,
        component_id: str,
        time_dependent: bool = False,
        scenario_dependent: bool = False,
    ) -> Union[float, str]:
        """`time_dependent` and `scenario_dependent` give the expected shape of
        an external series."""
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
        if isinstance(data, pd.DataFrame):
            values = self._select_series(obj, data, time_dependent, scenario_dependent)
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

    def _select_series(
        self,
        obj: ConversionValue,
        data: pd.DataFrame,
        time_dependent: bool,
        scenario_dependent: bool,
    ) -> Union[pd.DataFrame, pd.Series]:
        """The series of `data` that `obj` reads: its `column`, the only column
        of the matrix, or the whole matrix. The shape of an external series is
        checked."""
        external = obj.external_data
        if obj.column is not None and obj.column >= data.shape[1]:
            raise ValueError(
                f"{external or obj.object_properties}: no column {obj.column}, "
                f"it has {data.shape[1]}"
            )
        series: Union[pd.DataFrame, pd.Series] = data
        if obj.column is not None or data.shape[1] == 1:
            series = data.iloc[:, obj.column or 0]
        # The maximum of a file of any shape is a scalar
        if external is not None and not self._is_max(obj):
            self._check_external_shape(
                external.file, series, time_dependent, scenario_dependent
            )
        return series

    def _resolved(self, operation: Operation) -> Operation:
        """`operation`, its operands read from the study when they are objects."""
        return operation.with_operands(
            [self._read_operand(operand) for operand in operation.operands]
        )

    def _read_operand(self, operand: Operand) -> Operand:
        """`operand`, read from the study when it is an object."""
        if not isinstance(operand, ObjectProperties):
            return operand
        value = self._raw_value(ConversionValue(object_properties=operand))
        if isinstance(value, (pd.DataFrame, pd.Series)):
            raise ValueError(f"Operand {operand} must be a scalar, not a time series")
        return float(value)

    def convert_param_value(
        self,
        id: str,
        value_content: ConversionValue,
        component_id: str,
        time_dependent: bool = False,
        scenario_dependent: bool = False,
    ) -> Union[str, float]:
        self.param_id = id
        constant = value_content.constant
        if constant is not None:
            # The constant of a property may be a string
            if isinstance(constant, (int, float)):
                self.preprocessed_values[id] = float(constant)
            return constant
        if value_content.is_table_cell:
            return self._cell_value(value_content)
        return self.calculate_value(
            value_content, component_id, time_dependent, scenario_dependent
        )

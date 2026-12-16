from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from antares.craft.model.binding_constraint import BindingConstraint, ConstraintTerm
from antares.craft.model.link import Link
from antares.craft.model.renewable import TimeSeriesInterpretation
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
    Operation,
    PropertyConversionValue,
)
from antares_gems_converter.input_converter.src.utils import (
    check_dataframe_validity,
    save_to_file,
)

SERIES_FOLDER = "data-series"
HOURS_PER_YEAR = 8760
EXTERNAL_DATA_SEPARATORS = {".csv": ",", ".tsv": "\t"}


class ModelConversionPreprocessor:
    param_id: str

    def __init__(
        self,
        study: Study,
        mode: ConversionMode,
        output_folder: Path,
        external_data_folder: Optional[Path] = None,
    ):
        # Values computed by an earlier parameter, referenced by `divide_by`.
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
        index) `file`, read once. Only a .tsv series file has no header."""
        path, sep = self._external_path(file)
        if (path, is_table) in self._external_files:
            return self._external_files[(path, is_table)]
        try:
            # The header is read as a row: pandas then rejects the rows wider than it
            data = pd.read_csv(
                path, sep=sep, header=None, dtype=str, skipinitialspace=True
            )
            if is_table or path.suffix == ".csv":
                header, data = data.iloc[0], data.iloc[1:]
                if pd.to_numeric(header, errors="coerce").notna().all():
                    raise ValueError("a header row is needed")
                if header.isna().any() or not header.is_unique:
                    raise ValueError("header names must be non-empty and unique")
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

    def _apply_renewable_ts_interpretation(
        self, type_resource: str, field: str, cluster: Any, time_series: pd.DataFrame
    ) -> pd.DataFrame:
        # Antares "production-factor" series are in [0, 1] (fraction of installed
        # capacity); the GEMS renewable model expects available_power in MW, so
        # scale by the cluster's installed capacity.
        if (
            type_resource != "renewable"
            or field != "renewable_series"
            or cluster.properties.ts_interpretation
            != TimeSeriesInterpretation.PRODUCTION_FACTOR
        ):
            return time_series
        return (
            time_series
            * cluster.properties.nominal_capacity
            * cluster.properties.unit_count
        )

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
            time_series = self._apply_renewable_ts_interpretation(
                type_resource, obj.object_properties.field, cluster, time_series
            )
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
        term: ConstraintTerm = binding.get_terms()[obj.object_properties.field]
        if obj.operation:
            return obj.operation.execute(term.weight)
        else:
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
            # TODO No timeseries linked to binding constraints for the moment
            return self.calculate_binding_constraint_data_values(obj)
        elif type_resource == "link":
            return self.calculate_link_data_values(obj)
        elif type_resource in ["st_storage", "thermal", "renewable"]:
            return self.calculate_cluster_data_values(type_resource, obj)
        elif type_resource in ["hydro"]:
            return self.calculate_hydro_data_values(obj)
        return pd.DataFrame()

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
        if not isinstance(data, pd.DataFrame):
            return data
        external = obj.external_data
        if external is not None and (obj.column or 0) >= data.shape[1]:
            raise ValueError(
                f"external-data '{external.file}': no column {obj.column}, "
                f"it has {data.shape[1]}"
            )
        series: Union[pd.DataFrame, pd.Series] = data
        # A single series: the column read, or the only column of the matrix
        if obj.column is not None or data.shape[1] == 1:
            series = data.iloc[:, obj.column or 0]
        # The maximum of a file of any shape is a scalar
        if external is not None and not self._is_max(obj):
            self._check_external_shape(
                external.file, series, time_dependent, scenario_dependent
            )
        values: Union[pd.DataFrame, pd.Series, float, int] = series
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
        """`operation`, its operand read from the study when it is an object."""
        operand = operation.operand
        if not isinstance(operand, ObjectProperties):
            return operation
        param_id = self.param_id
        value = self._raw_value(ConversionValue(object_properties=operand))
        # The read may record the operand under the current parameter id
        self.preprocessed_values.pop(param_id, None)
        if isinstance(value, (pd.DataFrame, pd.Series)):
            raise ValueError(f"Operand {operand} must be a scalar, not a time series")
        return operation.with_operand(float(value))

    def convert_param_value(
        self,
        id: str,
        value_content: ConversionValue,
        component_id: str,
        time_dependent: bool = False,
        scenario_dependent: bool = False,
    ) -> Union[str, float]:
        self.param_id = id
        if value_content.constant is not None:
            return value_content.constant
        if value_content.is_table_cell:
            return self._cell_value(value_content)
        return self.calculate_value(
            value_content, component_id, time_dependent, scenario_dependent
        )

    def check_timeseries_validity(self, value_content: ConversionValue) -> bool:
        # Only the series of the study are checked
        if value_content.constant is not None or value_content.external_data:
            return True
        if value_content.object_properties.type in [  # type: ignore
            "load",
            "wind",
            "solar",
            "misc_gen",
        ]:
            time_series: pd.DataFrame = getattr(
                self.study.get_areas()[value_content.object_properties.area],  # type: ignore
                MATRIX_TYPES_TO_GET_METHOD[value_content.object_properties.type],  # type: ignore
            )()
        elif value_content.object_properties.type in ["hydro"]:  # type: ignore
            if value_content.object_properties.field is not None and value_content.object_properties.field in TIMESERIES_NAME_TO_METHOD:  # type: ignore
                hydro = getattr(
                    self.study.get_areas()[value_content.object_properties.area],  # type: ignore
                    "hydro",
                )
                time_series = getattr(
                    hydro,
                    TIMESERIES_NAME_TO_METHOD[value_content.object_properties.field],  # type: ignore
                )()
            else:
                # Scalar hydro field: no time series to check.
                return True
        else:
            # Not a time series type: nothing to check.
            return True
        if getattr(value_content, "column", None) is not None:
            time_series: pd.Series = time_series.iloc[:, value_content.column]  # type: ignore
        return check_dataframe_validity(time_series)

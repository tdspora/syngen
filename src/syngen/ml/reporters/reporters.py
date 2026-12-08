from typing import Dict, Tuple, Optional, Callable, Union, List, Set, Literal, Any
import itertools
from collections import defaultdict
from copy import deepcopy
import os
import json

import pandas as pd
from loguru import logger
from syngen.ml.utils import (
    nan_labels_to_float,
    convert_date_to_timestamp,
    fetch_config
)
from syngen.ml.format_settings import set_format_settings, load_saved_artifact
from syngen.ml.metrics import AccuracyTest, SampleAccuracyTest
from syngen.ml.data_loaders import DataLoader, DataFrameFetcher
from syngen.ml.metrics.utils import text_to_continuous
from syngen.ml.mlflow_tracker import MlflowTracker
from syngen.ml.utils import ProgressBarHandler


class Reporter:
    """
    The base of the reporters. A subclass implements `report()`, which builds the report
    and returns `False` when it skipped the report and wrote no file (for example, when
    the table has too few rows for its metrics); any other result means the report was built.
    """

    def __init__(
        self,
        table_name: str,
        paths: Dict[str, str],
        config: Dict[str, str],
        metadata: Dict,
        loader: Optional[Callable[[str], pd.DataFrame]] = None,
        type_of_process: Literal["train", "infer"] = "train"
    ):
        self.table_name = table_name
        self.paths = paths
        self.config = config
        self.metadata = deepcopy(metadata)
        self.loader = loader
        self.dataset = None
        self.columns_nan_labels = dict()
        self.na_values = dict()
        self.technical_columns = self._fetch_technical_columns()
        self.type_of_process = type_of_process

    def _fetch_technical_columns(self) -> Set[str]:
        """
        Check if there are technical columns in the dataframe and return them
        """
        path_to_flatten_metadata = self.paths.get("path_to_flatten_metadata")
        if os.path.exists(path_to_flatten_metadata):
            with open(path_to_flatten_metadata, "r") as f:
                flatten_metadata = json.load(f)
            if (flatten_metadata_of_table := flatten_metadata.get(self.table_name)) is not None:
                flattening_mapping = flatten_metadata_of_table.get("flattening_mapping")
                technical_columns = set(f"{col}_" for col in flattening_mapping.keys())
                return technical_columns
        return set()

    def _apply_table_format_settings(self):
        """
        Apply the format settings for the table if they exist
        """
        dataset = fetch_config(self.paths["dataset_pickle_path"])
        set_format_settings(dataset.format)

    def _fetch_dataframe(self) -> pd.DataFrame:
        """
        Fetch the data using the callback function
        """
        data, _ = DataFrameFetcher(
            loader=self.loader,
            table_name=self.table_name
        ).load_data()
        logger.warning(
            f"The original data of the table - '{self.table_name}' "
            "has been fetched using the callback function. "
            "The data may have been modified since the beginning of the training process."
        )
        return data

    def _extract_report_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if self.loader:
            original = self._fetch_dataframe()
        else:
            self._apply_table_format_settings()
            original, _ = DataLoader(
                path=self.paths["input_data_path"],
                table_name=self.table_name,
                metadata=self.metadata,
                sensitive=True
            ).load_data()
        with load_saved_artifact():
            synthetic, _ = DataLoader(path=self.paths["path_to_merged_infer"]).load_data()
        synthetic = synthetic[
            [col for col in synthetic.columns if col not in self.technical_columns]
        ]
        original = original[
            [col for col in original.columns if col not in self.technical_columns]
        ]
        return original, synthetic

    def fetch_data_types(self):
        self.dataset = fetch_config(self.paths["dataset_pickle_path"])
        self.columns_nan_labels = self.dataset.nan_labels_dict
        types = (
            self.dataset.str_columns,
            self.dataset.date_columns,
            self.dataset.int_columns,
            self.dataset.float_columns,
            self.dataset.binary_columns,
            self.dataset.categorical_columns,
            self.dataset.long_text_columns,
            self.dataset.email_columns,
        )

        # eliminate keys columns from the report
        keys_columns = (
            set(self.dataset.pk_columns) |
            set(self.dataset.fk_columns) |
            set(self.dataset.uq_columns)
        )
        types = tuple(columns - keys_columns - self.technical_columns for columns in types)

        return types

    @staticmethod
    def convert_dates_to_timestamps(data: pd.Series, date_format: str, na_values: List[str]):
        """
        Convert the string values of dates to timestamps
        """
        return [
            convert_date_to_timestamp(d, date_format, na_values) for d in data
        ]

    def preprocess_data(self, original: pd.DataFrame, synthetic: pd.DataFrame):
        """
        Preprocess original and synthetic data.
        Return original data, synthetic data, float columns, integer columns, categorical columns
        without keys columns
        """
        types = self.fetch_data_types()
        excluded_columns = self.dataset.uuid_columns
        for column in self.dataset.cast_to_integer:
            original[column] = pd.to_numeric(
                original[column], errors="coerce", downcast="integer"
            )
            synthetic[column] = pd.to_numeric(
                synthetic[column], errors="coerce", downcast="integer"
            )
        for column in self.dataset.cast_to_float:
            original[column] = pd.to_numeric(
                original[column], errors="coerce", downcast="float"
            )
            synthetic[column] = pd.to_numeric(
                synthetic[column], errors="coerce", downcast="float"
            )
        original = nan_labels_to_float(
            original, self.columns_nan_labels, excluded_columns, process="report"
        )
        synthetic = nan_labels_to_float(
            synthetic, self.columns_nan_labels, excluded_columns, process="report"
        )
        (
            str_columns,
            date_columns,
            int_columns,
            float_columns,
            binary_columns,
            categorical_columns,
            long_text_columns,
            email_columns,
        ) = types

        original = original[[col for col in original.columns if col in set().union(*types)]]
        synthetic = synthetic[[col for col in synthetic.columns if col in set().union(*types)]]
        na_values = self.dataset.format.get("na_values")
        for date_col, date_format in self.dataset.date_mapping.items():
            # 'date_mapping' covers all date columns of the table, but the key
            # and technical columns have been removed from the report above
            if date_col not in date_columns:
                continue
            original[date_col] = self.convert_dates_to_timestamps(
                original[date_col], date_format, na_values
            )
            synthetic[date_col] = self.convert_dates_to_timestamps(
                synthetic[date_col], date_format, na_values
            )

        int_columns = date_columns | int_columns
        text_columns = str_columns | long_text_columns | email_columns
        original = text_to_continuous(original, text_columns).drop(text_columns, axis=1)
        synthetic = text_to_continuous(synthetic, text_columns).drop(text_columns, axis=1)

        for col in [i + "_word_count" for i in text_columns]:
            if original[col].nunique() < 50:  # ToDo check if we need this
                categorical_columns = categorical_columns | {col}
            else:
                int_columns = int_columns | {col}
        int_columns = int_columns | {i + "_char_len" for i in text_columns}

        categorical_columns = categorical_columns | binary_columns

        for col in categorical_columns:
            cast_to_str: Callable[[Any], str] = lambda x: "nan" if pd.isna(x) else str(x)
            original[col] = original[col].map(cast_to_str)
            synthetic[col] = synthetic[col].map(cast_to_str)
        return (
            original,
            synthetic,
            float_columns,
            int_columns,
            categorical_columns,
            date_columns,
        )


class Report:
    """
    Singleton metaclass for registration all needed reporters
    """

    _reporters: Dict[str, Union[Reporter, List]] = {}

    def __new__(cls):
        if not hasattr(cls, "instance"):
            cls.instance = super(Report, cls).__new__(cls)
        return cls.instance

    @classmethod
    def register_reporter(cls, table: str, reporter: Reporter):
        """
        Register all needed reporters
        """
        list_of_reporters = cls._reporters.get(table, [])
        list_of_reporters.append(reporter)
        cls._reporters[table] = list_of_reporters

    @classmethod
    def unregister_reporters(cls, table: str):
        """
        Unregister all reporters for a table
        """
        cls._reporters[table] = list()

    @classmethod
    def clear_report(cls):
        """
        Delete unnecessary reporters
        """
        cls._reporters.clear()

    @classmethod
    def _group_reporters(cls):
        """
        Group reporters by table name
        """
        list_of_reporters = itertools.chain.from_iterable(cls._reporters.values())
        sorted_reporters = sorted(list_of_reporters, key=lambda r: r.table_name)
        grouped_reporters = defaultdict(list)

        for reporter in sorted_reporters:
            grouped_reporters[reporter.table_name].append(reporter)

        return grouped_reporters

    @classmethod
    def generate_report(cls):
        """
        Generate all needed reports
        """
        grouped_reporters = cls._group_reporters()

        if grouped_reporters:
            logger.warning("The report(s) generation might be time-consuming")

        for table_name, reporters in grouped_reporters.items():
            cls._start_mlflow_run(table_name)
            delta = 0.25 / len(reporters)

            for reporter in reporters:
                cls._launch_reporter(reporter, delta)

            MlflowTracker().end_run()

    @staticmethod
    def _start_mlflow_run(table_name: str):
        MlflowTracker().start_run(
            run_name=f"{table_name}-REPORT",
            tags={"table_name": table_name, "process": "report"},
        )

    @classmethod
    def _launch_reporter(cls, reporter, delta: float):
        if reporter.__class__.report_type == "sample":
            # TODO: now the sample report isn't generated if the flatten metadata exists
            # This should be refactored in the future
            flatten_metadata_exists = os.path.exists(reporter.paths["path_to_flatten_metadata"])
            table_name = reporter.table_name
            if flatten_metadata_exists:
                logger.warning(
                    f"The sample report isn't available for a table - '{table_name}' "
                    "as it contains JSON column(s)."
                )
                return
            if reporter.loader is not None:
                logger.warning(
                    f"The sample report isn't available for a table - '{table_name}' "
                    "when a custom 'loader' is provided."
                )
                return

        cls._log_and_update_progress(
            delta,
            f"The calculation of {reporter.__class__.report_type} metrics for the table - "
            f"'{reporter.table_name}' has started"
        )

        result = reporter.report()

        if result is False:
            # The reporter skipped the report and wrote no file (EPMCTDM-8057)
            message = (
                f"The {reporter.__class__.report_type} report of the table - "
                f"'{reporter.table_name}' is skipped"
            )
        elif (
                reporter.__class__.report_type == "accuracy"
                and "accuracy" not in reporter.config["reports"]
                and "metrics_only" in reporter.config["reports"]
        ):
            message = (
                f"The metrics for the table - '{reporter.table_name}' have been evaluated"
            )
        else:
            message = (
                f"The {reporter.__class__.report_type} report of the table - "
                f"'{reporter.table_name}' has been generated"
            )
        cls._log_and_update_progress(delta, message)

    @staticmethod
    def _log_and_update_progress(delta: float, message: str):
        ProgressBarHandler().set_progress(delta=delta, message=message)
        logger.info(message)
        ProgressBarHandler().set_progress(
            progress=ProgressBarHandler().progress + delta,
            delta=delta,
            message=message
        )

    @property
    def reporters(self) -> Dict[str, Reporter]:
        return self._reporters


class AccuracyReporter(Reporter):
    """
    Reporter for running an accuracy test
    """

    report_type = "accuracy"

    def report(self):
        """
        Run the report
        """
        original, synthetic = self._extract_report_data()
        (
            original,
            synthetic,
            float_columns,
            int_columns,
            categorical_columns,
            date_columns,
        ) = self.preprocess_data(original, synthetic)
        accuracy_test = AccuracyTest(
            original=original,
            synthetic=synthetic,
            paths=self.paths,
            table_name=self.table_name,
            type_of_process=self.type_of_process,
            config=self.config
        )
        accuracy_test.report(
            cont_columns=list(float_columns | int_columns),
            categorical_columns=list(categorical_columns),
            date_columns=list(date_columns),
        )


class SampleAccuracyReporter(Reporter):
    """
    Reporter for running a sample test
    """

    report_type = "sample"

    def _extract_report_data(self):
        self._apply_table_format_settings()
        original, _ = DataLoader(path=self.paths["source_path"]).load_data()
        sampled, _ = DataLoader(
            path=self.paths["input_data_path"],
            table_name=self.table_name,
            metadata=self.metadata,
            sensitive=True
        ).load_data()
        return original, sampled

    def report(self):
        """
        Run the report
        """
        original, sampled = self._extract_report_data()
        (
            original,
            sampled,
            float_columns,
            int_columns,
            categorical_columns,
            date_columns,
        ) = self.preprocess_data(original, sampled)
        accuracy_test = SampleAccuracyTest(
            original,
            sampled,
            self.paths,
            self.table_name,
            self.config,
        )
        accuracy_test.report(
            cont_columns=list(float_columns | int_columns),
            categorical_columns=list(categorical_columns),
            date_columns=list(date_columns),
        )

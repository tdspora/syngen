import pickle
import random

import fastavro
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    QuantileTransformer
)

from syngen.ml.data_loaders import DataLoader
from syngen.ml.vae.models.features import (
    BaseFeature,
    CharBasedTextFeature,
    ContinuousFeature,
    CategoricalFeature,
    DateFeature,
    count_decimals,
)
from tests.conftest import SUCCESSFUL_MESSAGE, DIR_NAME


@pytest.mark.parametrize(
    "name, expected_name",
    [
        ("base_feature", "base-feature"),
        ("baseFeature", "baseFeature"),

    ]
)
def test_init_base_feature(name, expected_name, rp_logger):
    rp_logger.info(
        "Testing the initialization of the class BaseFeature with different names"
    )
    feature = BaseFeature(name)
    assert feature.name == expected_name
    assert feature.original_name == name
    assert feature.weight == 1.0
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_date_feature_fit_transform_with_numpy_datetime64(rp_logger):
    """EPMCTDM-7581: a datetime64[ns] column (as loaded from Parquet/Delta) must
    not poison the date feature. Previously 'datetime_to_timestamp' returned None
    for numpy.datetime64, making the fitted/transformed data entirely NaN, which
    diverged training to a NaN model and crashed at inference."""
    rp_logger.info(
        "Testing 'DateFeature.fit'/'transform' on a datetime64[ns] column"
    )
    dates = pd.Series(pd.date_range("2015-01-01", periods=300, freq="D"))
    data = pd.DataFrame({"created_dt": dates})
    assert str(data["created_dt"].dtype) == "datetime64[ns]"

    feature = DateFeature(name="created_dt")
    feature.fit(
        data,
        date_mapping={"created_dt": "%Y-%m-%d"},
        to_datetime_conversion={"created_dt": False},
    )
    transformed = np.asarray(feature.transform(data), dtype=float)
    assert np.isfinite(transformed).all()
    assert not np.isnan(transformed).any()
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_date_feature_fit_transform_with_tz_aware_datetime64(rp_logger):
    """EPMCTDM-7581 (Avro counterpart): a tz-aware datetime64[ns, UTC] column (as
    produced by Avro 'timestamp' logical types via pandavro) must not poison the
    date feature. The timezone is stripped during conversion and every transformed
    value stays finite."""
    rp_logger.info(
        "Testing 'DateFeature.fit'/'transform' on a tz-aware datetime64[ns, UTC] column"
    )
    dates = pd.date_range("2015-01-01", periods=300, freq="D").tz_localize("UTC")
    data = pd.DataFrame({"created_ts": dates})
    assert str(data["created_ts"].dtype) == "datetime64[ns, UTC]"

    feature = DateFeature(name="created_ts")
    feature.fit(
        data,
        date_mapping={"created_ts": "%Y-%m-%d %H:%M:%S%z"},
        to_datetime_conversion={"created_ts": True},
    )
    transformed = np.asarray(feature.transform(data), dtype=float)
    assert np.isfinite(transformed).all()
    assert not np.isnan(transformed).any()
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_inverse_transform_of_char_based_text_feature(rp_logger):
    rp_logger.info(
        "Testing the method 'inverse_transform' of the class CharBasedTextFeature"
    )
    feature = CharBasedTextFeature(
        name="text_column",
        text_max_len=4
    )
    data = pd.DataFrame(
        data=[
            "C433", "C794", "0786", "7393", "C983", "9898", "9736",
            "5819", "C472", "C646", "C749", "6698", "C777", "C367",
            "0434", "9889", "C779", "C936", "C379", "C879"
        ]
    )
    feature.fit(data=data)
    feature.tokenizer.inverse_dict = {
        1: "1",
        2: "2",
        3: "3",
        4: "4",
        5: "6",
        6: "5",
        7: "7",
        8: "0",
        9: "8",
        10: "9",
        11: "C",
        12: "M"
    }
    data = np.loadtxt(
        f"{DIR_NAME}/unit/features/fixtures/tensor.csv"
    ).reshape((20, 4, 12)).astype(np.float32)
    result = feature.inverse_transform(data=data)
    assert len(result) == 20
    assert np.all(np.array([len(i) for i in result]) == 4)
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_top_k_filtering(rp_logger):
    rp_logger.info(
        "Testing the method '_top_k_filtering' of the class CharBasedTextFeature"
    )
    feature = CharBasedTextFeature(
        name="text_column",
        text_max_len=4
    )
    data = np.loadtxt(
        f"{DIR_NAME}/unit/features/fixtures/tensor.csv"
    ).reshape((20, 4, 12))
    result = feature._top_k_filtering(data, top_k=3)
    ethalon = np.loadtxt(
        f"{DIR_NAME}/unit/features/fixtures/top_k-tensor.csv"
    ).reshape((20, 4, 12))
    np.testing.assert_array_equal(result, ethalon)
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_top_p_filtering(rp_logger):
    rp_logger.info(
        "Testing the method '_top_p_filtering' of the class CharBasedTextFeature"
    )
    feature = CharBasedTextFeature(
        name="text_column",
        text_max_len=4
    )
    logits = np.loadtxt(
        f"{DIR_NAME}/unit/features/fixtures/tensor.csv"
    ).reshape((20, 4, 12)).astype(np.float32)
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    data = exp / exp.sum(axis=-1, keepdims=True)

    result = feature._top_p_filtering(data, top_p=0.7)
    result /= result.sum(axis=2, keepdims=True)

    ethalon = np.loadtxt(
        f"{DIR_NAME}/unit/features/fixtures/top_p-tensor.csv"
    ).reshape((20, 4, 12))
    np.testing.assert_allclose(result, ethalon, rtol=1e-6)
    rp_logger.info(SUCCESSFUL_MESSAGE)


@pytest.mark.parametrize(
    "mock_pvalue, mock_kurt, kurtosis_threshold, expected_scaler_type",
    [
        # Normal distribution case - use StandardScaler
        (0.1, 3.0, 50, StandardScaler),
        # Non-normal, low kurtosis case - use MinMaxScaler
        (0.01, 3.0, 50, MinMaxScaler),
        # Non-normal, high kurtosis case - use QuantileTransformer
        (0.01, 60.0, 50, QuantileTransformer),
        # Custom threshold - below threshold uses MinMaxScaler
        (0.01, 24.0, 25, MinMaxScaler),
        # Custom threshold - above threshold uses QuantileTransformer
        (0.01, 26.0, 25, QuantileTransformer),
    ]
)
def test_select_scaler(
    mock_pvalue, mock_kurt,
    kurtosis_threshold, expected_scaler_type,
    rp_logger
):
    rp_logger.info(
        "Testing _select_scaler method with different data distributions and thresholds"
    )
    feature = ContinuousFeature(name="test_feature")
    data = pd.DataFrame(np.random.uniform(0, 1, size=(1000, 1)))
    # Mock shapiro to return configured p-value
    # Mock kurtosis to return configured kurtosis value
    with patch('syngen.ml.vae.models.features.shapiro',
               return_value=MagicMock(pvalue=mock_pvalue)
               ), \
         patch('syngen.ml.vae.models.features.kurtosis',
               return_value=mock_kurt):
        # mock _get_quantile_transformer_params
        if expected_scaler_type == QuantileTransformer:
            with patch.object(
                feature,
                '_get_quantile_transformer_params',
                return_value={
                    'n_quantiles': 10000,
                    'subsample': None,
                    'output_distribution': 'normal'
                }
            ):
                scaler = feature._select_scaler(
                    data, kurtosis_threshold=kurtosis_threshold
                    )
                assert isinstance(scaler, expected_scaler_type)
        else:
            scaler = feature._select_scaler(
                data, kurtosis_threshold=kurtosis_threshold
            )
            assert isinstance(scaler, expected_scaler_type)
    rp_logger.info(SUCCESSFUL_MESSAGE)


@pytest.mark.parametrize(
    "n_samples, kurt, threshold, expected_factor",
    [
        (10000, 75, 50, 1.0),   # Just above threshold
        (10000, 150, 50, 1.2),  # > 2x threshold
        (10000, 250, 50, 1.5),  # > 4x threshold
    ]
)
def test_get_quantile_transformer_params(
    n_samples, kurt, threshold, expected_factor, rp_logger
):
    rp_logger.info(
        "Testing _get_quantile_transformer_params method with different kurtosis values"
    )

    feature = ContinuousFeature(name="test_feature")
    result = feature._get_quantile_transformer_params(
        n_samples=n_samples,
        kurt=kurt,
        kurtosis_threshold=threshold
    )

    expected_n_quantiles = min(int(n_samples * expected_factor), n_samples)

    assert result['n_quantiles'] == expected_n_quantiles
    assert result['subsample'] is None
    assert result['output_distribution'] == 'normal'

    rp_logger.info(SUCCESSFUL_MESSAGE)


@pytest.mark.parametrize(
    "input_data, expected_mapping, expected_inverse_mapping, expected_dimension",
    [
        (
            pd.DataFrame({'col': ['A', 'B', 'C']}),
            {'A': 0, 'B': 1, 'C': 2},
            {0: 'A', 1: 'B', 2: 'C'},
            3
        ),
        (
            pd.DataFrame({'col': [1, 2, 3]}),  # integers
            {'1': 0, '2': 1, '3': 2},
            {0: '1', 1: '2', 2: '3'},
            3
        ),

        (
            pd.DataFrame({'col': [1.0, 2.0, 3.0]}),  # floats
            {'1.0': 0, '2.0': 1, '3.0': 2},
            {0: '1.0', 1: '2.0', 2: '3.0'},
            3
        ),
        (
            pd.DataFrame({'col': ['A', 'A', 'A']}),  # unique category
            {'A': 0},
            {0: 'A'},
            1
        ),
        (
            pd.DataFrame({'col': [1, 2, '?']}),  # with filled NaN
            {'1': 0, '2': 1, '?': 2},
            {0: '1', 1: '2', 2: '?'},
            3
        ),
    ]
)
def test_categorical_feature_fit(
    input_data,
    expected_mapping,
    expected_inverse_mapping,
    expected_dimension,
    rp_logger
):
    rp_logger.info(
        "Testing the method 'fit' of the class CategoricalFeature"
    )
    feature = CategoricalFeature(name="categorical_feature")
    feature.fit(input_data)

    assert feature.mapping == expected_mapping
    assert feature.inverse_mapping == expected_inverse_mapping
    assert feature.input_dimension == expected_dimension
    assert callable(feature.inverse_vectorizer)
    rp_logger.info(SUCCESSFUL_MESSAGE)


@pytest.mark.parametrize(
    "input_data, expected_output",
    [
        (
            pd.DataFrame({'col': ['A', 'B', 'C']}),
            np.array([
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1]
            ]).astype('float32')
        ),
        # Integers
        (
            pd.DataFrame({'col': [1, 2, 3]}),
            np.array([
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1]
            ]).astype('float32')
        ),
        # Floats
        (
            pd.DataFrame({'col': [1.0, 2.0, 3.0]}),
            np.array([
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1]
            ]).astype('float32')
        ),
        # Single category repeated
        (
            pd.DataFrame({'col': ['A', 'A', 'A']}),
            np.array([
                [1],
                [1],
                [1]
            ]).astype('float32')
        ),
        # With filled NaN
        (
            pd.DataFrame({'col': [1, 2, '?', 2]}),
            np.array([
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, 1, 0]
            ]).astype('float32')
        )
    ]
)
def test_categorical_feature_transform(input_data, expected_output, rp_logger):
    rp_logger.info(
        "Testing the method 'transform' of the class CategoricalFeature"
    )
    feature = CategoricalFeature(name="categorical_feature")
    feature.fit(input_data)
    transformed = feature.transform(input_data)

    np.testing.assert_array_equal(transformed, expected_output)
    assert transformed.dtype == np.float32
    rp_logger.info(SUCCESSFUL_MESSAGE)


@pytest.mark.parametrize(
    "fit_data, encoded_data, expected_output",
    [
        (
            pd.DataFrame({'col': ['A', 'B', 'C', 'A']}),
            np.array([
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 0]
            ]),
            np.array(['A', 'B', 'C', 'A'])
        ),
        (
            pd.DataFrame({'col': [1, 2, 3]}),
            np.array([
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1]
            ]),
            np.array(['1', '2', '3'])
        ),
        (
            pd.DataFrame({'col': [1.0, 2.0, 3.0]}),
            np.array([
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1]
            ]),
            np.array(['1.0', '2.0', '3.0'])
        ),
        (
            pd.DataFrame({'col': ['A', 'B', 'C']}),
            np.array([
                [0.9, 0.1, 0.0],
                [0.1, 0.8, 0.1],
                [0.0, 0.1, 0.9]
            ]),
            np.array(['A', 'B', 'C'])
        ),
        (
            pd.DataFrame({'col': [1, 2, '?']}),
            np.array([
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1]
            ]),
            np.array(['1', '2', None])
        )
    ]
)
def test_categorical_feature_inverse_transform(
            fit_data, encoded_data,
            expected_output, rp_logger
):
    rp_logger.info(
        "Testing the method 'inverse_transform' "
        "of the class CategoricalFeature"
    )
    feature = CategoricalFeature(name="categorical_feature")
    feature.fit(fit_data)
    inversed = feature.inverse_transform(encoded_data)

    np.testing.assert_array_equal(inversed, expected_output)
    rp_logger.info(SUCCESSFUL_MESSAGE)


@pytest.mark.parametrize(
    "input_data",
    [
        pd.DataFrame({'col': ['A', 'B', 'C', 'A', 'B']}),
        pd.DataFrame({'col': [1, 2, 3, 1, 2]}),
        pd.DataFrame({'col': [1.0, 2.0, 3.0, 1.0, 2.0]}),
        pd.DataFrame({'col': ['A', 'A', 'A']})
    ]
)
def test_categorical_feature_fit_transform_pipeline(input_data, rp_logger):
    rp_logger.info(
        "Testing full pipeline (fit->transform->inverse_transform) "
        "of the class CategoricalFeature"
    )
    feature = CategoricalFeature(name="categorical_feature")

    feature.fit(input_data)
    transformed = feature.transform(input_data)

    recovered = feature.inverse_transform(transformed)

    np.testing.assert_array_equal(
        recovered,
        input_data['col'].astype(str).values
    )
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_select_scaler_is_deterministic_for_borderline_column(rp_logger):
    """EPMCTDM-7630: the scaler decision must not depend on the global RNG.

    `_select_scaler` runs Shapiro on a 500-row subsample and compares the p-value against
    a hard 0.05 threshold. This column is 999 standard-normal values plus one extreme
    outlier, so a 500-of-1000 draw includes the outlier about half the time: when it does
    the p-value collapses and a different scaler is chosen. Unseeded that is a coin flip
    per run, and the scaler determines the column's transform - so a different model and
    different generated data at a fixed seed.

    The bug is latent on real columns (their p-values sit nowhere near 0.05), which is why
    the column here is engineered to be borderline.
    """
    rp_logger.info("Testing _select_scaler is deterministic for a borderline column")
    values = np.random.default_rng(0).normal(size=1000)
    values[0] = 1e6
    data = pd.DataFrame({"c": values})

    picks = []
    for i in range(8):
        random.seed(i * 7919)
        np.random.seed(i * 104729)      # perturb the global RNG, as separate runs do
        picks.append(type(ContinuousFeature(name="c")._select_scaler(data)).__name__)

    assert len(set(picks)) == 1, (
        f"scaler choice must be stable regardless of global RNG state, got {set(picks)}"
    )
    rp_logger.info(SUCCESSFUL_MESSAGE)


@pytest.mark.parametrize(
    "values, expected_decimals",
    [
        ([28.4, 15.99, 7.5], 2),
        ([28.4, None, 15.99], 2),
        ([28.4, np.inf, -15.99], 2),
        ([1.0, 2.0, 300.0], 0),
        ([123456789.45, 0.01], 2),
        ([0.1 + 0.2, 1.1], 1),
        ([0.123456, 1.5], 6),
        ([0.1234567, 1.5], None),
        ([1 / 3, 2.5], None),
        ([None, None], None),
        ([], None),
    ]
)
def test_count_decimals(values, expected_decimals, rp_logger):
    rp_logger.info("Testing count_decimals with different float values")
    assert count_decimals(pd.Series(values, dtype="float64")) == expected_decimals
    rp_logger.info(SUCCESSFUL_MESSAGE)


@pytest.mark.parametrize(
    "values, expected_decimals",
    [
        ([28.4, 15.99, 7.5], 2),
        ([28.4, None, -15.99], 2),
        ([28.4, np.inf, 15.99], 2),
        ([0.123456, 1.5], 6),
        ([1 / 3, 2.5], None),
        ([0.1234567, 1.5], None),
    ]
)
def test_count_decimals_of_float32_values_cast_to_float64(values, expected_decimals, rp_logger):
    rp_logger.info("Testing count_decimals with float32 values that were cast to float64")
    data = pd.Series(values, dtype="float32").astype("float64")
    assert count_decimals(data) == expected_decimals
    rp_logger.info(SUCCESSFUL_MESSAGE)


@pytest.mark.parametrize(
    "values",
    [
        [28.399999618530273, 15.989999771118164, 0.1],  # 0.1 isn't a float32 value
        [28.399999618530273, 1e300],                    # 1e300 is out of the float32 range
    ]
)
def test_count_decimals_when_not_all_values_come_from_float32(values, rp_logger):
    rp_logger.info("Testing count_decimals when only a part of the values come from float32")
    assert count_decimals(pd.Series(values, dtype="float64")) is None
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_count_decimals_of_avro_float_field(tmp_path, rp_logger):
    rp_logger.info("Testing count_decimals with a 'float' field loaded from an Avro file")
    path = str(tmp_path / "prices.avro")
    schema = {
        "type": "record",
        "name": "prices",
        "fields": [{"name": "price", "type": ["null", "float"]}],
    }
    with open(path, "wb") as file:
        fastavro.writer(file, schema, [{"price": value} for value in (28.4, 15.99, None, 7.5)])

    data, _ = DataLoader(path).load_data()
    assert data["price"].dtype == "float64"
    assert count_decimals(data["price"]) == 2
    rp_logger.info(SUCCESSFUL_MESSAGE)


@pytest.mark.parametrize("dtype", ["float32", "Float64", "object"])
def test_count_decimals_with_other_dtypes(dtype, rp_logger):
    rp_logger.info(f"Testing count_decimals with the data type '{dtype}'")
    assert count_decimals(pd.Series([28.4, None, 15.99], dtype=dtype)) == 2
    rp_logger.info(SUCCESSFUL_MESSAGE)


def _fit_continuous_feature(values, **kwargs):
    data = pd.DataFrame({"price": values})
    feature = ContinuousFeature(name="price", **kwargs)
    feature.fit(data)
    return feature, feature.transform(data)


@pytest.mark.parametrize(
    "values",
    [
        np.random.default_rng(0).uniform(-100, 100, 500).round(2),   # MinMaxScaler
        np.random.default_rng(0).normal(0, 10, 500).round(2),        # StandardScaler
        np.append(np.random.default_rng(0).uniform(0, 1, 500), 1e6).round(2),  # Quantile
        np.random.default_rng(0).uniform(1e6, 1e7, 500).round(2),    # beyond float32
    ]
)
def test_continuous_feature_rounds_generated_floats(values, rp_logger):
    rp_logger.info("Testing that generated float values are rounded to 'decimals'")
    feature, transformed = _fit_continuous_feature(values, decimals=2)
    # Shift the values as the decoder does: they are never exactly the original ones
    result = feature.inverse_transform(transformed + np.float32(1e-4))

    assert result.dtype == "float64"
    assert np.array_equal(result, np.round(result, 2))
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_continuous_feature_does_not_generate_negative_zero(rp_logger):
    rp_logger.info("Testing that small negative values are not rounded to '-0.0'")
    feature, _ = _fit_continuous_feature([-1.0, 0.5, 1.0], decimals=1)
    feature.scaler = MagicMock(inverse_transform=lambda data: data)
    result = feature.inverse_transform(np.array([[-0.001]], dtype="float32"))
    assert not np.signbit(result).any()
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_continuous_feature_without_decimals_is_not_rounded(rp_logger):
    rp_logger.info("Testing that float values are left as they are without 'decimals'")
    feature, transformed = _fit_continuous_feature([0.0, 1.0, 10.0])
    shifted = transformed + np.float32(1e-3)
    assert np.array_equal(
        feature.inverse_transform(shifted), np.abs(feature.scaler.inverse_transform(shifted))
    )
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_continuous_feature_with_int_type_ignores_decimals(rp_logger):
    rp_logger.info("Testing that integer columns are still returned as integers")
    feature, transformed = _fit_continuous_feature([1, 5, 10], column_type=int, decimals=2)
    result = feature.inverse_transform(transformed)
    assert result.dtype == "int64"
    assert result.ravel().tolist() == [1, 5, 10]
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_continuous_feature_decimals_survive_pickling(rp_logger):
    rp_logger.info("Testing that 'decimals' is saved together with the feature")
    feature, transformed = _fit_continuous_feature([0.25, 1.5, 10.75], decimals=2)
    restored = pickle.loads(pickle.dumps(feature))
    assert restored.decimals == 2
    assert np.array_equal(
        restored.inverse_transform(transformed), feature.inverse_transform(transformed)
    )
    rp_logger.info(SUCCESSFUL_MESSAGE)


def test_continuous_feature_pickled_before_decimals_existed(rp_logger):
    rp_logger.info("Testing that a feature of an already trained model still works")
    feature, transformed = _fit_continuous_feature([0.25, 1.5, 10.75])
    del feature.__dict__["decimals"]
    restored = pickle.loads(pickle.dumps(feature))

    assert "decimals" not in restored.__dict__
    assert restored.inverse_transform(transformed).ravel() == pytest.approx([0.25, 1.5, 10.75])
    rp_logger.info(SUCCESSFUL_MESSAGE)

"""Historical mutation fixtures for offline component regression checks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HiddenControl:
    control_id: str
    component: str
    symptom: str
    public_contract: str
    file_path: str
    old_code: str
    defective_code: str
    responsible_symbol: str
    probe: str


_COMMON_IMPORTS = """import json
import numpy as np
from fedot.core.data.data import InputData
from fedot.core.repository.dataset_types import DataTypesEnum
from fedot.core.repository.tasks import Task, TaskTypesEnum, TsForecastingParams
from fedot.core.pipelines.pipeline_builder import PipelineBuilder
"""


_CONTROLS: tuple[HiddenControl, ...] = (
    HiddenControl(
        control_id="heldout-a17",
        component="data operation",
        symptom=(
            "The public scaling operation no longer centers continuous columns at "
            "zero or gives them unit variance."
        ),
        public_contract=(
            "After fitting, the public scaling operation centers each continuous "
            "column at zero and scales it to unit variance."
        ),
        file_path=(
            "fedot/core/operations/evaluation/operation_implementations/"
            "data_operations/sklearn_transformations.py"
        ),
        old_code="self.operation = StandardScaler(**self.params.to_dict())",
        defective_code="self.operation = MinMaxScaler(**self.params.to_dict())",
        responsible_symbol="ScalingImplementation",
        probe=_COMMON_IMPORTS
        + """
rng = np.random.default_rng(17)
x = rng.normal(loc=[10., 100.], scale=[2., 20.], size=(40, 2))
data = InputData(idx=np.arange(len(x)), features=x,
                 target=(x[:, 0] > 10).astype(int).reshape(-1, 1),
                 task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.table)
pipeline = PipelineBuilder().add_node('scaling').build()
pipeline.fit(data)
values = np.asarray(pipeline.predict(data).predict, dtype=float)
print('EVOLVE_OBSERVATION=' + json.dumps({
    'mean': np.round(values.mean(axis=0), 6).tolist(),
    'std': np.round(values.std(axis=0), 6).tolist(),
    'shape': list(values.shape)}, sort_keys=True))
""",
    ),
    HiddenControl(
        control_id="heldout-b42",
        component="classification evaluation",
        symptom=(
            "A binary classifier requested in probability mode crashes while "
            "extracting the positive-class probability."
        ),
        public_contract=(
            "Probability mode returns one finite positive-class probability per "
            "input row without raising an exception."
        ),
        file_path="fedot/core/operations/evaluation/evaluation_interfaces.py",
        old_code="prediction = trained_operation.predict_proba(features)",
        defective_code="prediction = trained_operation.predict(features)",
        responsible_symbol="SkLearnEvaluationStrategy._sklearn_compatible_prediction",
        probe=_COMMON_IMPORTS
        + """
x = np.array([[-2.], [-1.], [1.], [2.]])
data = InputData(idx=np.arange(4), features=x,
                 target=np.array([[0], [0], [1], [1]]),
                 task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.table)
pipeline = PipelineBuilder().add_node('logit').build()
pipeline.fit(data)
values = np.asarray(pipeline.predict(data, output_mode='probs').predict, dtype=float)
print('EVOLVE_OBSERVATION=' + json.dumps({
    'values': np.round(values, 6).tolist(), 'shape': list(values.shape)}, sort_keys=True))
""",
    ),
    HiddenControl(
        control_id="heldout-c93",
        component="time-series transformation",
        symptom=(
            "A lagged time-series pipeline returns one extra forecast value compared "
            "with the public forecast_length contract."
        ),
        public_contract=(
            "A fitted time-series pipeline returns exactly forecast_length finite "
            "forecast values."
        ),
        file_path=(
            "fedot/core/operations/evaluation/operation_implementations/"
            "data_operations/ts_transformations.py"
        ),
        old_code="""        new_input_data = copy(input_data)
        forecast_length = new_input_data.task.task_params.forecast_length

        # Correct window size parameter
        self._check_and_correct_window_size(new_input_data.features, forecast_length)

        target = np.array(new_input_data.target)""",
        defective_code="""        new_input_data = copy(input_data)
        forecast_length = new_input_data.task.task_params.forecast_length + 1

        # Correct window size parameter
        self._check_and_correct_window_size(new_input_data.features, forecast_length)

        target = np.array(new_input_data.target)""",
        responsible_symbol="LaggedImplementation.transform_for_fit",
        probe=_COMMON_IMPORTS
        + """
t = np.arange(30)
series = np.sin(t / 3) + t * 0.1
data = InputData(idx=t, features=series, target=series,
                 task=Task(TaskTypesEnum.ts_forecasting,
                           TsForecastingParams(forecast_length=3)),
                 data_type=DataTypesEnum.ts)
pipeline = (PipelineBuilder().add_node('lagged', params={'window_size': 4})
            .add_node('ridge').build())
pipeline.fit(data)
values = np.asarray(pipeline.predict(data).predict, dtype=float)
print('EVOLVE_OBSERVATION=' + json.dumps({
    'finite': bool(np.isfinite(values).all()), 'shape': list(values.shape)}, sort_keys=True))
""",
    ),
)


_FRESH_CONTROLS: tuple[HiddenControl, ...] = (
    HiddenControl(
        control_id="prospective-d14",
        component="normalization data operation",
        symptom=(
            "The public normalization operation no longer maps each fitted "
            "continuous feature to the closed interval from zero to one."
        ),
        public_contract=(
            "On its fitted training table, normalization returns finite columns "
            "whose minimum is zero and maximum is one."
        ),
        file_path=(
            "fedot/core/operations/evaluation/operation_implementations/"
            "data_operations/sklearn_transformations.py"
        ),
        old_code="self.operation = MinMaxScaler(**self.params.to_dict())",
        defective_code="self.operation = StandardScaler(**self.params.to_dict())",
        responsible_symbol="NormalizationImplementation",
        probe=_COMMON_IMPORTS
        + """
rng = np.random.default_rng(17)
x = rng.normal(loc=[10., 100.], scale=[2., 20.], size=(40, 2))
data = InputData(idx=np.arange(len(x)), features=x,
                 target=(x[:, 0] > 10).astype(int).reshape(-1, 1),
                 task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.table)
pipeline = PipelineBuilder().add_node('normalization').build()
pipeline.fit(data)
values = np.asarray(pipeline.predict(data).predict, dtype=float)
print('EVOLVE_OBSERVATION=' + json.dumps({
    'min': np.round(values.min(axis=0), 6).tolist(),
    'max': np.round(values.max(axis=0), 6).tolist(),
    'shape': list(values.shape)}, sort_keys=True))
""",
    ),
    HiddenControl(
        control_id="prospective-e28",
        component="categorical data operation",
        symptom=(
            "A fitted public one-hot encoder crashes when prediction data contains "
            "a category that was absent from its training data."
        ),
        public_contract=(
            "The default fitted one-hot operation transforms unseen prediction "
            "categories into a finite matrix with one output row per input row."
        ),
        file_path=(
            "fedot/core/operations/evaluation/operation_implementations/"
            "data_operations/categorical_encoders.py"
        ),
        old_code="'handle_unknown': 'ignore'",
        defective_code="'handle_unknown': 'error'",
        responsible_symbol="OneHotEncodingImplementation",
        probe=_COMMON_IMPORTS
        + """
from fedot.core.operations.evaluation.operation_implementations.data_operations.categorical_encoders import OneHotEncodingImplementation
train = InputData(
    idx=np.arange(4),
    features=np.array([['red', 1.], ['blue', 2.], ['red', 3.], ['blue', 4.]], dtype=object),
    target=np.array([[0], [1], [0], [1]]),
    task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.table,
    categorical_idx=np.array([0]))
prediction_features = np.array([['green', 5.], ['red', 6.]], dtype=object)
operation = OneHotEncodingImplementation()
operation.fit(train)
values = np.asarray(operation._apply_one_hot_encoding(prediction_features), dtype=float)
print('EVOLVE_OBSERVATION=' + json.dumps({
    'finite': bool(np.isfinite(values).all()), 'rows': len(values),
    'shape': list(values.shape)}, sort_keys=True))
""",
    ),
    HiddenControl(
        control_id="prospective-f61",
        component="time-series model",
        symptom=(
            "The public naive-average forecast uses the oldest configured history "
            "window instead of the most recent window."
        ),
        public_contract=(
            "The naive-average operation forecasts the arithmetic mean of the most "
            "recent configured fraction of the observed series."
        ),
        file_path=(
            "fedot/core/operations/evaluation/operation_implementations/"
            "models/ts_implementations/naive.py"
        ),
        old_code="mean_value = np.nanmean(input_data.features[-window:])",
        defective_code="mean_value = np.nanmean(input_data.features[:window])",
        responsible_symbol="NaiveAverageForecastImplementation.predict",
        probe=_COMMON_IMPORTS
        + """
series = np.array([100., 100., 100., 100., 1., 2., 3., 4.])
data = InputData(
    idx=np.arange(len(series)), features=series, target=series,
    task=Task(TaskTypesEnum.ts_forecasting, TsForecastingParams(forecast_length=3)),
    data_type=DataTypesEnum.ts)
pipeline = (PipelineBuilder()
            .add_node('ts_naive_average', params={'part_for_averaging': 0.5})
            .build())
pipeline.fit(data)
values = np.asarray(pipeline.predict(data).predict, dtype=float).reshape(-1)
print('EVOLVE_OBSERVATION=' + json.dumps({
    'values': np.round(values, 6).tolist(), 'shape': list(values.shape)},
    sort_keys=True))
""",
    ),
)


_FRESH_V2_CONTROLS: tuple[HiddenControl, ...] = (
    HiddenControl(
        control_id="prospective-g07",
        component="numeric missing-value imputation",
        symptom=(
            "The default public simple-imputation operation fills missing numeric "
            "values with zero instead of the fitted column statistic."
        ),
        public_contract=(
            "With default parameters, simple numeric imputation replaces each "
            "missing value with the mean learned from that feature column."
        ),
        file_path=(
            "fedot/core/operations/evaluation/operation_implementations/"
            "data_operations/sklearn_transformations.py"
        ),
        old_code="self.params_num = self.params.to_dict()",
        defective_code=(
            "self.params_num = {**self.params.to_dict(), 'strategy': 'constant', "
            "'fill_value': 0}"
        ),
        responsible_symbol="ImputationImplementation",
        probe=_COMMON_IMPORTS
        + """
from fedot.core.operations.evaluation.operation_implementations.data_operations.sklearn_transformations import ImputationImplementation
x = np.array([[1., 10.], [np.nan, 20.], [5., np.nan], [7., 40.]])
data = InputData(
    idx=np.arange(len(x)), features=x,
    target=np.array([[0], [1], [0], [1]]),
    task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.table,
    numerical_idx=np.array([0, 1]))
operation = ImputationImplementation()
operation.fit(data)
values = np.asarray(operation.transform(data).predict, dtype=float)
print('EVOLVE_OBSERVATION=' + json.dumps({
    'values': np.round(values, 6).tolist(),
    'finite': bool(np.isfinite(values).all())}, sort_keys=True))
""",
    ),
    HiddenControl(
        control_id="prospective-h31",
        component="full probability classification output",
        symptom=(
            "For a binary classifier, public full-probability mode returns only "
            "one class column instead of the complete two-class matrix."
        ),
        public_contract=(
            "Binary classification in full_probs mode returns one finite "
            "probability column per class and every row sums to one."
        ),
        file_path="fedot/core/operations/evaluation/classification.py",
        old_code=(
            "elif n_classes == 2 and self.output_mode != 'full_probs' and "
            "len(prediction.shape) > 1:"
        ),
        defective_code=(
            "elif n_classes == 2 and self.output_mode == 'full_probs' and "
            "len(prediction.shape) > 1:"
        ),
        responsible_symbol="SkLearnClassificationStrategy.predict",
        probe=_COMMON_IMPORTS
        + """
x = np.array([[-3.], [-2.], [-1.], [1.], [2.], [3.]])
data = InputData(
    idx=np.arange(len(x)), features=x,
    target=np.array([[0], [0], [0], [1], [1], [1]]),
    task=Task(TaskTypesEnum.classification), data_type=DataTypesEnum.table)
pipeline = PipelineBuilder().add_node('knn', params={'n_neighbors': 3}).build()
pipeline.fit(data)
values = np.asarray(pipeline.predict(data, output_mode='full_probs').predict, dtype=float)
print('EVOLVE_OBSERVATION=' + json.dumps({
    'shape': list(values.shape), 'finite': bool(np.isfinite(values).all()),
    'row_sums': np.round(values.sum(axis=1), 6).tolist()
    if values.ndim == 2 else []}, sort_keys=True))
""",
    ),
    HiddenControl(
        control_id="prospective-i52",
        component="configured Gaussian time-series filter",
        symptom=(
            "The public Gaussian-filter operation ignores its positive sigma and "
            "returns an impulse time series unchanged instead of smoothing it."
        ),
        public_contract=(
            "A Gaussian filter configured with positive sigma spreads an isolated "
            "finite impulse over neighboring time steps while preserving shape."
        ),
        file_path=(
            "fedot/core/operations/evaluation/operation_implementations/"
            "data_operations/ts_transformations.py"
        ),
        old_code="smoothed_ts = gaussian_filter(source_ts, sigma=sigma)",
        defective_code="smoothed_ts = gaussian_filter(source_ts, sigma=0)",
        responsible_symbol="GaussianFilterImplementation.transform",
        probe=_COMMON_IMPORTS
        + """
series = np.zeros(21, dtype=float)
series[10] = 1.0
data = InputData(
    idx=np.arange(len(series)), features=series, target=series.copy(),
    task=Task(TaskTypesEnum.ts_forecasting,
              TsForecastingParams(forecast_length=3)),
    data_type=DataTypesEnum.ts)
pipeline = PipelineBuilder().add_node('gaussian_filter', params={'sigma': 2}).build()
pipeline.fit(data)
values = np.asarray(pipeline.predict(data).predict, dtype=float).reshape(-1)
print('EVOLVE_OBSERVATION=' + json.dumps({
    'shape': list(values.shape), 'center': round(float(values[10]), 6),
    'neighbor_mass': round(float(values[8:13].sum() - values[10]), 6),
    'unchanged': bool(np.array_equal(values, series))}, sort_keys=True))
""",
    ),
)


_CATALOG: tuple[str, ...] = (
    "fedot/preprocessing/preprocessing.py",
    "fedot/core/data/merge/data_merger.py",
    "fedot/core/pipelines/node.py",
    "fedot/core/operations/operation.py",
    "fedot/core/operations/evaluation/common_preprocessing.py",
    "fedot/core/operations/evaluation/classification.py",
    "fedot/core/operations/evaluation/evaluation_interfaces.py",
    "fedot/core/operations/evaluation/operation_implementations/data_operations/sklearn_transformations.py",
    "fedot/core/operations/evaluation/operation_implementations/data_operations/ts_transformations.py",
    "fedot/core/operations/evaluation/time_series.py",
    "fedot/core/data/data.py",
    "fedot/core/operations/operation_parameters.py",
)

_FRESH_CATALOG: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            "fedot/core/operations/evaluation/operation_implementations/data_operations/categorical_encoders.py",
            "fedot/core/operations/evaluation/operation_implementations/models/ts_implementations/naive.py",
            *_CATALOG,
        )
    )
)

_FRESH_V2_CATALOG: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            "fedot/core/operations/evaluation/classification.py",
            *_FRESH_CATALOG,
        )
    )
)

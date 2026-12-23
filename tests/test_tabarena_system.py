import numpy as np
import pandas as pd
import pytest

pytest.importorskip('tabarena')
from autogluon.core.metrics import get_metric
from sklearn.datasets import make_classification, make_regression
from fedotllm.evolve_bench.tabarena_system import FedotSystem


@pytest.mark.parametrize('task', ['binary', 'multiclass', 'regression'])
def test_real_fedot_through_native_system_api(task, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    if task == 'regression':
        x,y = make_regression(n_samples=90,n_features=4,random_state=42)
        metric = 'root_mean_squared_error'
    else:
        x,y = make_classification(n_samples=90,n_features=4,n_informative=3,n_redundant=0,
                                  n_classes=3 if task=='multiclass' else 2,random_state=42)
        y = np.array(['label-'+str(value) for value in y])
        metric = 'log_loss'
    frame = pd.DataFrame(x,index=np.arange(100,190))
    target = pd.Series(y,index=frame.index)
    model = FedotSystem(problem_type=task,eval_metric=get_metric(metric,problem_type=task),
                        fit_kwargs={'time_limit':10,'num_cpus':1,'num_gpus':0},
                        fedot_params={'with_tuning':False,'logging_level':50})
    result = model.fit_custom(frame.iloc[:70],target.iloc[:70],frame.iloc[70:],split_seed=42)
    predictions = result['predictions']
    assert list(predictions.index) == list(frame.index[70:])
    if task != 'regression':
        probabilities = result['probabilities']
        assert list(probabilities.columns) == list(np.unique(y[:70]))
        assert np.isfinite(probabilities.to_numpy()).all()
        assert np.allclose(probabilities.sum(axis=1),1)
    else:
        assert np.isfinite(predictions.to_numpy()).all()
    model.cleanup()


@pytest.mark.parametrize('shape', ['flat', 'column', 'matrix'])
def test_binary_probability_shapes_keep_train_classes_and_index(shape):
    from sklearn.preprocessing import LabelEncoder
    model = FedotSystem(problem_type='binary', eval_metric=get_metric('log_loss', problem_type='binary'))
    model.labels = LabelEncoder().fit(['zebra', 'apple'])
    positive = np.array([.8, .1])
    values = {'flat': positive, 'column': positive[:, None],
              'matrix': np.column_stack((1-positive, positive))}[shape]
    class Predictor:
        def predict_proba(self, X, **kwargs):
            return values
    model.model = Predictor()
    result = model._predict_proba(pd.DataFrame({'x':[1, 2]}, index=[9, 3]))
    assert result.columns.tolist() == ['apple', 'zebra']
    assert result.index.tolist() == [9, 3]
    assert np.allclose(result['zebra'], positive)


def test_real_fedot_native_categories_and_missing_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X = pd.DataFrame({'number': np.arange(60, dtype=float),
                      'category': ['red', 'blue', None] * 20})
    X.loc[::7, 'number'] = np.nan
    y = pd.Series(['yes', 'no'] * 30)
    model = FedotSystem(problem_type='binary', eval_metric=get_metric('log_loss', problem_type='binary'),
                        fit_kwargs={'time_limit':10, 'num_cpus':1, 'num_gpus':0},
                        fedot_params={'with_tuning':False, 'logging_level':50})
    result = model.fit_custom(X.iloc[:48], y.iloc[:48], X.iloc[48:], split_seed=42)
    assert np.isfinite(result['probabilities'].to_numpy()).all()
    assert result['probabilities'].index.tolist() == X.index[48:].tolist()
    model.cleanup()


def test_binary_wrong_column_count_is_rejected():
    from sklearn.preprocessing import LabelEncoder
    model = FedotSystem(problem_type='binary', eval_metric=get_metric('log_loss', problem_type='binary'))
    model.labels = LabelEncoder().fit(['zebra', 'apple'])
    class Predictor:
        def predict_proba(self, X, **kwargs):
            return np.ones((len(X), 3))/3
    model.model = Predictor()
    with pytest.raises(ValueError, match='dimensions'):
        model._predict_proba(pd.DataFrame({'x':[1, 2]}))


@pytest.mark.parametrize('values', [[[-.1, 1.1]], [[.8, .8]], [[float('nan'), .5]]])
def test_invalid_probability_values_are_rejected(values):
    from sklearn.preprocessing import LabelEncoder
    model = FedotSystem(problem_type='binary', eval_metric=get_metric('log_loss', problem_type='binary'))
    model.labels = LabelEncoder().fit(['zebra', 'apple'])
    class Predictor:
        def predict_proba(self, X, **kwargs):
            return np.array(values)
    model.model = Predictor()
    with pytest.raises(ValueError, match='probabilit'):
        model._predict_proba(pd.DataFrame({'x':[1]}))


def test_native_driver_keeps_child_logs_out_of_result(tmp_path, monkeypatch, capfd):
    import json
    import os
    import subprocess
    import sys
    from fedot.api import main as fedot_main
    from fedotllm.evolve_bench.native_dev_worker import main
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fedot_main, '__file__', str(tmp_path/'fedot/api/main.py'))
    request = tmp_path/'input.json'
    request.write_text(json.dumps(dict(train_x=[[0],[1]], train_y=[0,1],
        test_x=[[2],[3]], row_ids=[11,7], fit_seconds=120)))
    monkeypatch.setattr(sys, 'argv', ['driver', str(request)])
    def fit(self, X, y, X_test, **kwargs):
        print('python-library-output', flush=True)
        subprocess.run([sys.executable, '-c', 'print("child-library-output")'], check=True)
        return {'probabilities':pd.DataFrame({0:[.8,.3],1:[.2,.7]}, index=X_test.index)}
    monkeypatch.setattr(FedotSystem, 'fit_custom', fit)
    monkeypatch.setattr(FedotSystem, 'get_metadata', lambda self: {'search_completed':True})
    monkeypatch.setattr(FedotSystem, 'cleanup', lambda self: None)
    capfd.readouterr()
    original = os.dup(1)
    original_stdout = sys.stdout
    try:
        main()
    finally:
        sys.stdout = original_stdout
        os.dup2(original, 1)
        os.close(original)
    captured = capfd.readouterr()
    output = json.loads(captured.out)
    assert output['row_ids'] == [11,7] and output['predictions'] == [.2,.7]
    assert 'python-library-output' in captured.err and 'child-library-output' in captured.err

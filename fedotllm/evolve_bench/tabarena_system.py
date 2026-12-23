"""FEDOT as a native TabArena external AutoML system."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
try:
    from tabarena.legacy.benchmark.exec_models import ExternalSystemModel
except ImportError:
    from tabarena.benchmark.exec_models import ExternalSystemModel


class FedotSystem(ExternalSystemModel):
    def __init__(self, *, fedot_params=None, **kwargs):
        super().__init__(**kwargs)
        self.fedot_params = dict(fedot_params or {})
        self.model = None
        self.labels = None

    def _fit_system(self, X, y, *, target_name, problem_type, eval_metric,
                    validation_metadata, num_cpus, num_gpus, memory_limit,
                    time_limit, random_state):
        from fedot.api.main import Fedot
        if problem_type not in ('binary', 'multiclass', 'regression'):
            raise ValueError('unsupported FEDOT problem type')
        if num_gpus:
            raise ValueError('this FEDOT profile uses CPUs')
        target = y.to_numpy()
        if problem_type != 'regression':
            self.labels = LabelEncoder().fit(target)
            target = self.labels.transform(target)
        options = dict(self.fedot_params)
        options.setdefault('use_operations_cache', False)
        options.setdefault('use_predictions_cache', False)
        options.update(problem='regression' if problem_type == 'regression' else 'classification',
                       n_jobs=num_cpus if num_cpus is not None else 1,
                       seed=random_state if random_state is not None else 42,
                       timeout=time_limit / 60 if time_limit is not None else None)
        self.model = Fedot(**options)
        self.model.fit(features=X, target=target)
        return self

    def _predict(self, X):
        prediction = np.asarray(self.model.predict(X)).reshape(-1)
        if self.labels is not None:
            prediction = self.labels.inverse_transform(prediction.astype(int))
        return pd.Series(prediction, index=X.index)

    def _predict_proba(self, X):
        prediction = np.asarray(self.model.predict_proba(X, probs_for_all_classes=True))
        if len(self.labels.classes_) == 2 and (prediction.ndim == 1 or prediction.shape == (len(X), 1)):
            positive = prediction.reshape(-1)
            prediction = np.column_stack((1 - positive, positive))
        if prediction.shape != (len(X), len(self.labels.classes_)):
            raise ValueError('FEDOT returned unexpected probability dimensions')
        if not np.isfinite(prediction).all():
            raise ValueError('FEDOT returned non-finite probabilities')
        if (prediction < 0).any() or (prediction > 1).any() or not np.allclose(prediction.sum(axis=1), 1):
            raise ValueError('FEDOT returned invalid probability values or sums')
        return pd.DataFrame(prediction, index=X.index, columns=self.labels.classes_)

    def get_metadata(self):
        return {'search_completed': bool(getattr(self.model.api_composer, 'was_optimised', False)),
                'pipeline': str(self.model.current_pipeline)}

    def cleanup(self):
        if self.model is not None and self.model.current_pipeline is not None:
            self.model.current_pipeline.unfit()

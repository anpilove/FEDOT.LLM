"""Metrics computed outside the evaluated FEDOT process."""
import numpy as np
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score


def score(task, truth, prediction, *, classes=None, prediction_classes=None, train=None, season=None):
    truth = np.asarray(truth)
    prediction = np.asarray(prediction, dtype=float)
    if truth.ndim != 1 or len(truth) != len(prediction) or not np.isfinite(prediction).all():
        raise ValueError('invalid prediction shape or values')
    if task == 'binary':
        if prediction.shape != truth.shape or (prediction < 0).any() or (prediction > 1).any():
            raise ValueError('invalid binary probabilities')
        order = list(classes) if classes is not None else np.unique(truth).tolist()
        if len(order) != 2 or len(set(order)) != 2 or set(truth) != set(order):
            raise ValueError('binary classes mismatch')
        return float(roc_auc_score(truth == order[1], prediction))
    if task == 'multiclass':
        if classes is None or list(classes) != list(prediction_classes or []):
            raise ValueError('class order mismatch')
        if prediction.shape != (len(truth), len(classes)) or (prediction < 0).any() or (prediction > 1).any() or not np.allclose(prediction.sum(axis=1), 1):
            raise ValueError('invalid multiclass probabilities')
        if len(set(classes)) != len(classes):
            raise ValueError('duplicate classes')
        mapping = {label: index for index, label in enumerate(classes)}
        try:
            encoded = [mapping[label] for label in truth]
        except KeyError as exc:
            raise ValueError('truth class absent from training') from exc
        return float(log_loss(encoded, prediction, labels=list(range(len(classes)))))
    if prediction.shape != truth.shape:
        raise ValueError('invalid prediction shape')
    if task == 'regression':
        return float(np.sqrt(mean_squared_error(truth, prediction)))
    if task == 'forecast':
        history = np.asarray(train, dtype=float)
        if type(season) is not int or season < 1 or history.ndim != 1 or len(history) <= season or not np.isfinite(history).all():
            raise ValueError('invalid forecast history or season')
        scale = np.mean(np.abs(history[season:] - history[:-season]))
        return None if scale == 0 else float(np.mean(np.abs(truth - prediction)) / scale)
    raise ValueError('unknown task')

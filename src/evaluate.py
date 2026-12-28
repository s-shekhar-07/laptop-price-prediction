import numpy as np
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)


def scores(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "MAPE": float(mean_absolute_percentage_error(actual, predicted) * 100),
    }


def bootstrap_interval(actual, predicted, metric, groups, rounds=2000, seed=42):
    actual, predicted, groups = map(np.asarray, (actual, predicted, groups))
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = []
    for _ in range(rounds):
        rows = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        values.append(scores(actual[rows], predicted[rows])[metric])
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)

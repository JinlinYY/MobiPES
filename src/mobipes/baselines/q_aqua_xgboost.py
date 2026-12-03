"""Direct distance-based XGBoost baseline for q-AQUA trimers."""
import csv
from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

from mobipes.data.datasets import load
from mobipes.data.splits import partition
from mobipes.features import trimer_distances as geometry


def main():
    x, y = load('q-aqua', 3)
    train, val, test = partition(x, 101, len(x))
    features = geometry(x)
    rows = []
    for budget in (10, 20, 50, 100, len(train)):
        selected = train[:budget]
        best_error = float('inf')
        for depth in (2, 4, 6):
            model = XGBRegressor(max_depth=depth, n_estimators=1200,
                                 learning_rate=.05, subsample=.9,
                                 colsample_bytree=.9, tree_method='hist',
                                 n_jobs=4, random_state=101,
                                 early_stopping_rounds=50)
            model.fit(features[selected], y[selected],
                      eval_set=[(features[val], y[val])], verbose=False)
            if model.best_score < best_error:
                best_error, best = model.best_score, model
        error = best.predict(features[test]) - y[test]
        row = dict(seed=101, train=budget, test=len(test), depth=best.max_depth,
                   trees=best.best_iteration+1, mae=np.abs(error).mean(),
                   rmse=np.sqrt(np.mean(error**2)),
                   r2=1-np.sum(error**2)/np.sum((y[test]-y[test].mean())**2))
        rows.append(row)
        print(row, flush=True)
    path = Path('results/vpm/q_aqua_xgboost_direct.csv')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()

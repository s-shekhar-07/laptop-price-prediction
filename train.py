import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict

from src.cleaning import audit, clean, load_raw
from src.config import CLEAN, INTERVAL, MODEL, REPORTS, SEED, FOLDS
from src.evaluate import bootstrap_interval, scores
from src.explain import by_factor, permutation_table, shap_values
from src.models import candidates, search_spaces
from src.split import families, folds, train_test

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="Found unknown categories")


def out_of_fold(model, X, y, groups, cv):
    return cross_val_predict(model, X, y, groups=groups, cv=cv, n_jobs=-1)


def main():
    start = time.time()
    df, log = clean(load_raw())
    checks = audit(df)
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    df.to_csv(CLEAN, index_label="row_id")
    checks.to_csv(REPORTS / "cleaning_audit.csv", index=False)

    train, test = train_test(df)
    X, y = train.drop(columns="Price"), train["Price"]
    X_test, y_test = test.drop(columns="Price"), test["Price"]
    groups = families(train)
    print(f"{len(train)} training rows, {len(test)} test rows, "
          f"{groups.nunique()} / {families(test).nunique()} laptop families")

    models = candidates()
    rows, oof = [], {}
    for name, model in models.items():
        oof[name] = out_of_fold(model, X, y, groups, folds())
        loose = out_of_fold(model, X, y, None, KFold(FOLDS, shuffle=True, random_state=SEED))
        rows.append({"model": name, "stage": "default", **scores(y, oof[name]),
                     "MAE_random_split": scores(y, loose)["MAE"]})
        print(f"{name:30s} MAE {rows[-1]['MAE']:9.0f}  R2 {rows[-1]['R2']:.3f}")

    tuned, params = {}, {}
    for name, space in search_spaces().items():
        search = RandomizedSearchCV(models[name], space, n_iter=30, cv=folds(), random_state=SEED,
                                    scoring="neg_mean_absolute_error", n_jobs=-1, refit=False)
        search.fit(X, y, groups=groups)
        label = name + " (tuned)"
        tuned[label] = models[name].set_params(**search.best_params_)
        params[label] = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
        oof[label] = out_of_fold(tuned[label], X, y, groups, folds())
        loose = out_of_fold(tuned[label], X, y, None, KFold(FOLDS, shuffle=True, random_state=SEED))
        rows.append({"model": label, "stage": "tuned", **scores(y, oof[label]),
                     "MAE_random_split": scores(y, loose)["MAE"]})
        print(f"{label:30s} MAE {rows[-1]['MAE']:9.0f}  R2 {rows[-1]['R2']:.3f}")

    blend = VotingRegressor([(n.split()[0].lower(), m) for n, m in tuned.items()])
    oof["Blend of tuned models"] = np.mean([oof[n] for n in tuned], axis=0)
    rows.append({"model": "Blend of tuned models", "stage": "ensemble",
                 **scores(y, oof["Blend of tuned models"])})

    table = pd.DataFrame(rows).sort_values("MAE", ignore_index=True)
    table.to_csv(REPORTS / "model_comparison.csv", index=False)
    winner = table.loc[0, "model"]
    final = {**models, **tuned, "Blend of tuned models": blend}[winner]
    final.fit(X, y)
    explainer_model = tuned["XGBoost (tuned)"].fit(X, y)

    log_error = np.abs(np.log(y) - np.log(oof[winner]))
    level = min(1.0, np.ceil((len(y) + 1) * INTERVAL) / len(y))
    margin = float(np.quantile(log_error, level, method="higher"))

    predicted = final.predict(X_test)
    low, high = predicted * np.exp(-margin), predicted * np.exp(margin)
    result = scores(y_test, predicted)
    out = test.assign(Predicted=predicted.round(2), Low=low.round(2), High=high.round(2),
                      Error=(predicted - y_test).round(2),
                      ErrorPct=((predicted / y_test - 1) * 100).round(2))
    out.to_csv(REPORTS / "test_predictions.csv", index_label="row_id")

    honest = pd.concat([pd.Series(oof[winner], index=train.index), pd.Series(predicted, index=test.index)])
    honest.rename("Estimate").sort_index().round(2).to_csv(REPORTS / "listing_estimates.csv", index_label="row_id")

    values, matrix, base = shap_values(explainer_model, X_test)
    factors = by_factor(values)
    (factors.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")
     .to_csv(REPORTS / "price_factors_shap.csv", index_label="factor"))
    permutation = permutation_table(final, X_test, y_test)
    permutation.to_csv(REPORTS / "price_factors_permutation.csv", index=False)

    test_groups = families(test)
    metrics = {
        "cleaning": log,
        "rows": {"train": len(train), "test": len(test),
                 "train_families": int(groups.nunique()), "test_families": int(test_groups.nunique())},
        "winner": winner,
        "tuned_params": params,
        "cross_validation": table.set_index("model").loc[winner, ["MAE", "RMSE", "R2", "MAPE"]].to_dict(),
        "test": result,
        "test_MAE_95ci": bootstrap_interval(y_test, predicted, "MAE", test_groups),
        "test_R2_95ci": bootstrap_interval(y_test, predicted, "R2", test_groups),
        "train_fit": scores(y, final.predict(X)),
        "baseline_test": scores(y_test, np.full(len(y_test), y.median())),
        "linear_test": scores(y_test, models["Multiple Linear"].fit(X, y).predict(X_test)),
        "interval": {"target": INTERVAL, "log_margin": margin,
                     "test_coverage": float(((y_test >= low) & (y_test <= high)).mean())},
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    joblib.dump({"model": final, "explainer": explainer_model, "margin": margin, "name": winner},
                MODEL, compress=3)

    print(f"\nSelected by cross-validation: {winner}")
    print({k: round(v, 3) for k, v in result.items()})
    print(f"Range coverage on test: {metrics['interval']['test_coverage']:.1%}")
    print(f"Finished in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()

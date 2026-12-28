import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

LABELS = {
    "Ram": "RAM", "Inches": "Screen size", "Weight": "Weight", "ppi": "Screen sharpness",
    "touchscreen": "Touch / IPS panel", "ips": "Touch / IPS panel",
    "cpu_ghz": "Processor", "cpu_gen": "Processor", "cpu_tier": "Processor",
    "cpu_family": "Processor", "cpu_class": "Processor",
    "gpu_tier": "Graphics card", "gpu_brand": "Graphics card",
    "ssd_gb": "Storage", "hdd_gb": "Storage", "flash_gb": "Storage", "total_storage_gb": "Storage",
    "Company": "Brand", "TypeName": "Laptop type", "os_group": "Operating system",
}


def factor_of(column):
    for name in sorted(LABELS, key=len, reverse=True):
        if column == name or column.startswith(name + "_"):
            return LABELS[name]
    return column


def shap_values(fitted, X):
    pipeline = fitted.regressor_
    matrix = pd.DataFrame(pipeline[:-1].transform(X), index=X.index,
                          columns=pipeline.named_steps["prep"].get_feature_names_out())
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    values = pd.DataFrame(explainer.shap_values(matrix), index=X.index, columns=matrix.columns)
    return values, matrix, float(np.ravel(explainer.expected_value)[0])


def by_factor(values):
    return values.T.groupby(factor_of).sum().T


def permutation_table(model, X, y, repeats=20, seed=42):
    result = permutation_importance(model, X, y, scoring="neg_mean_absolute_error",
                                    n_repeats=repeats, random_state=seed, n_jobs=-1)
    return (pd.DataFrame({"column": X.columns, "mae_increase": result.importances_mean,
                          "std": result.importances_std})
            .sort_values("mae_increase", ascending=False, ignore_index=True))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import BINARY, CATEGORICAL, NUMERIC, SEED
from src.features import LaptopFeatures


def preprocessor(numeric=NUMERIC, binary=BINARY, categorical=CATEGORICAL, degree=1):
    scale = StandardScaler()
    if degree > 1:
        scale = Pipeline([("scale", StandardScaler()),
                          ("poly", PolynomialFeatures(degree, include_bias=False)),
                          ("rescale", StandardScaler())])
    parts = [("num", scale, numeric)]
    if binary:
        parts.append(("bin", "passthrough", binary))
    if categorical:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                           sparse_output=False), categorical))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def build(regressor, log_target=True, **prep):
    pipeline = Pipeline([("features", LaptopFeatures()), ("prep", preprocessor(**prep)),
                         ("model", regressor)])
    if not log_target:
        return TransformedTargetRegressor(pipeline)
    return TransformedTargetRegressor(pipeline, func=np.log1p, inverse_func=np.expm1)


def candidates():
    return {
        "Baseline (median)": build(DummyRegressor(strategy="median")),
        "Simple Linear (RAM only)": build(LinearRegression(), log_target=False, numeric=["Ram"],
                                          binary=[], categorical=[]),
        "Multiple Linear": build(LinearRegression()),
        "Polynomial (deg 2) + Ridge": build(Ridge(alpha=10), degree=2),
        "KNN": build(KNeighborsRegressor(n_neighbors=5, weights="distance")),
        "Decision Tree": build(DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=SEED)),
        "SVR (RBF)": build(SVR(C=1.0, epsilon=0.05)),
        "Neural Network (MLP)": build(MLPRegressor(hidden_layer_sizes=(32,), solver="lbfgs", alpha=5.0,
                                                   max_iter=400, random_state=SEED)),
        "Random Forest": build(RandomForestRegressor(300, random_state=SEED, n_jobs=1)),
        "Gradient Boosting": build(GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                                             subsample=0.8, random_state=SEED)),
        "XGBoost": build(XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                      colsample_bytree=0.6, random_state=SEED, n_jobs=1)),
    }


def search_spaces():
    p = "regressor__model__"
    return {
        "SVR (RBF)": {p + "C": [0.3, 0.5, 1, 2, 3, 5, 10], p + "epsilon": [0.01, 0.03, 0.05, 0.1, 0.15],
                      p + "gamma": [0.003, 0.005, 0.01, 0.02, 0.03, 0.05]},
        "Random Forest": {p + "n_estimators": [400], p + "max_depth": [None, 12, 18],
                          p + "min_samples_leaf": [1, 2, 3], p + "max_features": [0.25, 0.35, 0.5, 0.7]},
        "XGBoost": {p + "n_estimators": [300, 500, 800, 1200], p + "max_depth": [3, 4, 5, 6],
                    p + "learning_rate": [0.02, 0.03, 0.05, 0.08], p + "subsample": [0.6, 0.75, 0.9],
                    p + "colsample_bytree": [0.3, 0.45, 0.6, 0.8], p + "min_child_weight": [1, 3, 5],
                    p + "reg_lambda": [1, 3, 10]},
    }

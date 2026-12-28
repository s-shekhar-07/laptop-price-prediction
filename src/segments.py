import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.config import SEED

SEGMENT_FEATURES = ["Ram", "ssd_gb", "cpu_tier", "gpu_tier", "Weight", "Inches", "ppi"]


def scaled(features):
    return StandardScaler().fit_transform(features[SEGMENT_FEATURES])


def fit_segments(features, k):
    return pd.Series(KMeans(k, n_init=20, random_state=SEED).fit_predict(scaled(features)),
                     index=features.index)


SEGMENT_COUNT = 3


def named_segments(features):
    labels = fit_segments(features, SEGMENT_COUNT)
    centre = features.groupby(labels)[SEGMENT_FEATURES].mean()
    performance = centre["gpu_tier"].idxmax()
    light = centre.drop(index=performance)["Weight"].idxmin()
    names = {performance: "Performance", light: "Thin and light"}
    return labels.map(lambda label: names.get(label, "Everyday"))

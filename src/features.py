import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import FEATURES

CPU_TIERS = [
    (r"Xeon|i7.*H[QK]", 6), (r"Ryzen", 5), (r"i7", 5), (r"i5.*HQ", 4.5), (r"i5", 4),
    (r"i3|Core M", 3), (r"AMD FX|A1[02]", 2.5), (r"AMD A|Pentium|Cortex", 2),
]
GPU_TIERS = [
    (r"GTX ?1080|Quadro M[345]\d{3}|Quadro P[345]", 7),
    (r"GTX ?1070|GTX ?980|RX 580|Quadro M2[02]00|Quadro 3000", 6),
    (r"GTX ?1060|GTX ?970|GTX ?965|Quadro M1[02]00|Radeon Pro|FirePro W6", 5),
    (r"GTX ?1050|GTX ?960|GTX ?950|RX 5[456]0|GTX ?930|GTX ?940|Quadro M6|FirePro|R9|960M", 4),
    (r"MX1[35]0|150MX|940M|R7|Quadro M5|GT 9", 3),
    (r"9[123]0M|930MX|Radeon 5[234]0|R5 M|R17M|Iris", 2),
]


def tier(text, table, default=1):
    return next((score for pattern, score in table if re.search(pattern, str(text))), default)


def parse_storage(text):
    sizes = {"SSD": 0.0, "HDD": 0.0, "Flash": 0.0}
    if pd.isna(text):
        return {k: np.nan for k in sizes}
    for value, unit, kind in re.findall(r"([\d.]+)(GB|TB)\s+(SSD|HDD|Flash|Hybrid)", text):
        gb = float(value) * (1000 if unit == "TB" else 1)
        if kind == "Hybrid" and gb == 508:
            gb = 500.0
        sizes["HDD" if kind == "Hybrid" else kind] += gb
    return sizes


def cpu_family(text):
    text = str(text)
    match = re.search(r"Core (i[357]|M)", text)
    if match:
        return "Core " + match.group(1)
    for name in ["Xeon", "Ryzen", "Celeron", "Pentium", "Atom"]:
        if name in text:
            return name
    return "AMD A/E/FX" if "AMD" in text else "Other"


def cpu_class(text):
    match = re.search(r"\d{3,4}(H[QK]|U|Y)\b|\b\d?Y\d{2}\b", str(text))
    if not match:
        return "Standard"
    if match.group(1) in ("HQ", "HK"):
        return "High performance"
    return "Low power" if match.group(1) == "U" else "Ultra low power"


def cpu_generation(text):
    match = re.search(r"i[357] (\d)(?:\d{3}|Y\d{2})|(?:M |m\d-)(\d)Y", str(text))
    return float(match.group(1) or match.group(2)) if match else np.nan


def os_group(text):
    text = str(text).lower()
    if "mac" in text:
        return "macOS"
    if "windows" in text:
        return "Windows"
    if "chrome" in text or "android" in text:
        return "Chrome/Android"
    return "Linux" if "linux" in text else "No OS"


class LaptopFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        known = X.dropna(subset=["Inches"])
        self.inches_by_type_ = known.groupby("TypeName")["Inches"].median().to_dict()
        self.inches_ = float(known["Inches"].median())
        known = X.dropna(subset=["Weight"])
        self.weight_by_type_ = known.groupby("TypeName")["Weight"].median().to_dict()
        self.weight_ = float(known["Weight"].median())
        self.ram_by_cpu_ = X.assign(f=X["Cpu"].map(cpu_family)).groupby("f")["Ram"].median().to_dict()
        self.ram_ = float(X["Ram"].median())
        self.storage_ = X["Memory"].dropna().mode().iloc[0]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.copy()
        X["Inches"] = X["Inches"].fillna(X["TypeName"].map(self.inches_by_type_)).fillna(self.inches_)
        X["Weight"] = X["Weight"].fillna(X["TypeName"].map(self.weight_by_type_)).fillna(self.weight_)
        X["cpu_family"] = X["Cpu"].map(cpu_family)
        X["Ram"] = X["Ram"].fillna(X["cpu_family"].map(self.ram_by_cpu_)).fillna(self.ram_)
        memory = X["Memory"].fillna(self.storage_)

        res = X["ScreenResolution"].str.extract(r"(\d+)x(\d+)").astype(float)
        X["ppi"] = np.sqrt(res[0] ** 2 + res[1] ** 2) / X["Inches"]
        X["touchscreen"] = X["ScreenResolution"].str.contains("Touchscreen").astype(int)
        X["ips"] = X["ScreenResolution"].str.contains("IPS|Retina").astype(int)

        X["cpu_class"] = X["Cpu"].map(cpu_class)
        X["cpu_tier"] = X["Cpu"].map(lambda t: tier(t, CPU_TIERS)).astype(float)
        X["cpu_gen"] = X["Cpu"].map(cpu_generation).fillna(0.0)
        X["cpu_ghz"] = X["Cpu"].str.extract(r"([\d.]+)GHz")[0].astype(float)

        X["gpu_brand"] = X["Gpu"].str.split().str[0]
        X["gpu_tier"] = X["Gpu"].map(lambda t: tier(t, GPU_TIERS)).astype(float)

        disks = pd.DataFrame([parse_storage(m) for m in memory], index=X.index)
        X["ssd_gb"], X["hdd_gb"], X["flash_gb"] = disks["SSD"], disks["HDD"], disks["Flash"]
        X["total_storage_gb"] = disks.sum(axis=1)
        X["os_group"] = X["OpSys"].map(os_group)
        return X[FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES, dtype=object)

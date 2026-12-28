import re

import numpy as np
import pandas as pd

from src.cleaning import to_number
from src.explain import by_factor, shap_values
from src.resale import CONDITION, FIRST_YEAR_DROP, LATER_YEAR_DROP, used_price

INPUTS = ["Company", "TypeName", "Inches", "ScreenResolution", "Cpu", "Ram", "Memory", "Gpu", "OpSys", "Weight"]
RAM_STEPS = [2, 4, 8, 16, 32]
SSD_STEPS = ["128GB SSD", "256GB SSD", "512GB SSD", "1TB SSD"]

PRESETS = {
    "Student": {"Company": "Lenovo", "TypeName": "Notebook", "Cpu": "Intel Core i5 7200U 2.5GHz",
                "Gpu": "Intel HD Graphics 620", "Ram": 8, "Memory": "256GB SSD", "Inches": 15.6,
                "resolution": "1920x1080", "ips": False, "touch": False, "OpSys": "Windows 10", "Weight": 2.1},
    "Basic office": {"Company": "HP", "TypeName": "Notebook", "Cpu": "Intel Core i3 6006U 2GHz",
                     "Gpu": "Intel HD Graphics 520", "Ram": 4, "Memory": "1TB HDD", "Inches": 15.6,
                     "resolution": "1366x768", "ips": False, "touch": False, "OpSys": "Windows 10", "Weight": 1.9},
    "Coding": {"Company": "Dell", "TypeName": "Ultrabook", "Cpu": "Intel Core i7 8550U 1.8GHz",
               "Gpu": "Intel UHD Graphics 620", "Ram": 16, "Memory": "512GB SSD", "Inches": 14.0,
               "resolution": "1920x1080", "ips": True, "touch": False, "OpSys": "Windows 10", "Weight": 1.4},
    "Gaming": {"Company": "Asus", "TypeName": "Gaming", "Cpu": "Intel Core i7 7700HQ 2.8GHz",
               "Gpu": "Nvidia GeForce GTX 1060", "Ram": 16, "Memory": "256GB SSD + 1TB HDD", "Inches": 15.6,
               "resolution": "1920x1080", "ips": True, "touch": False, "OpSys": "Windows 10", "Weight": 2.5},
    "Travel": {"Company": "HP", "TypeName": "Ultrabook", "Cpu": "Intel Core i5 8250U 1.6GHz",
               "Gpu": "Intel UHD Graphics 620", "Ram": 8, "Memory": "256GB SSD", "Inches": 13.3,
               "resolution": "1920x1080", "ips": True, "touch": False, "OpSys": "Windows 10", "Weight": 1.2},
}


def to_row(spec):
    screen = " ".join(filter(None, ["IPS Panel" if spec["ips"] else "", "Touchscreen" if spec["touch"] else "",
                                    spec["resolution"]]))
    row = {k: spec[k] for k in INPUTS if k != "ScreenResolution"} | {"ScreenResolution": screen}
    return pd.DataFrame([row])[INPUTS].astype({"Ram": float, "Inches": float, "Weight": float})


def to_spec(listing):
    screen = str(listing["ScreenResolution"])
    return {"Company": listing["Company"], "TypeName": listing["TypeName"], "Cpu": listing["Cpu"],
            "Gpu": listing["Gpu"], "Ram": int(listing["Ram"]), "Memory": listing["Memory"],
            "Inches": float(listing["Inches"]), "resolution": re.search(r"\d+x\d+", screen).group(),
            "ips": "IPS" in screen or "Retina" in screen, "touch": "Touchscreen" in screen,
            "OpSys": listing["OpSys"], "Weight": float(listing["Weight"])}


def short_name(spec):
    cpu = re.sub(r"^(Intel|AMD|Samsung) |( Dual| Quad)? Core (?=[A-Z]?\d)| [\d.]+GHz$|-Series", "", spec["Cpu"])
    return f"{spec['Company']} {spec['TypeName']}, {cpu}, {int(spec['Ram'])} GB, {spec['Memory']}"


def estimate(bundle, row):
    price = float(bundle["model"].predict(row)[0])
    return {"price": price, "low": price * np.exp(-bundle["margin"]), "high": price * np.exp(bundle["margin"])}


def split_difference(start, end, effects):
    ratio = np.log(end / start)
    weight = (end - start) / ratio if abs(ratio) > 1e-9 else start
    return effects * weight


def reasons(bundle, row):
    values, _, base = shap_values(bundle["explainer"], row)
    effects = by_factor(values).iloc[0]
    start = float(np.expm1(base))
    return start, split_difference(start, start * np.exp(effects.sum()), effects)


def compare_reasons(bundle, first, second):
    values, _, _ = shap_values(bundle["explainer"], pd.concat([first, second], ignore_index=True))
    effects = by_factor(values)
    a, b = bundle["model"].predict(pd.concat([first, second], ignore_index=True))
    return split_difference(float(a), float(b), effects.iloc[1] - effects.iloc[0])


def deal_check(asking, fair, low, high):
    gap = asking / fair - 1
    if asking < low:
        return "Unusually low", "warning", gap, "Check for faults, a replaced battery or a missing bill before you pay."
    if gap < -0.10:
        return "Good price", "good", gap, "Below the estimate, and still inside the likely range."
    if gap <= 0.10:
        return "Fair price", "good", gap, "Within 10% of the estimate."
    if asking <= high:
        return "On the high side", "warning", gap, "Inside the likely range, but there is room to negotiate."
    return "Too high", "critical", gap, "Above the likely range for this laptop."


def bigger_storage(memory):
    ssd = re.search(r"\d+(?:GB|TB) SSD", memory)
    if not ssd:
        return "256GB SSD" if "Flash" in memory else f"256GB SSD + {memory}"
    if ssd.group() not in SSD_STEPS[:-1]:
        return None
    return memory.replace(ssd.group(), SSD_STEPS[SSD_STEPS.index(ssd.group()) + 1], 1)


def upgrades(bundle, spec):
    options = {}
    more_ram = next((r for r in RAM_STEPS if r > spec["Ram"]), None)
    storage = bigger_storage(spec["Memory"])
    if more_ram:
        options[f"{more_ram} GB RAM"] = {"Ram": more_ram}
    if storage:
        options[storage] = {"Memory": storage}
    if more_ram and storage:
        options["Both together"] = {"Ram": more_ram, "Memory": storage}
    if int(spec["resolution"].split("x")[0]) < 1920:
        options["Full HD screen"] = {"resolution": "1920x1080"}
    elif not spec["ips"]:
        options["IPS panel"] = {"ips": True}
    now = estimate(bundle, to_row(spec))["price"]
    gains = {name: estimate(bundle, to_row({**spec, **change}))["price"] - now for name, change in options.items()}
    return pd.Series(gains, dtype=float)


def value_over_time(price, condition, first, later, years=8):
    ages = np.arange(0, years + 0.5, 0.5)
    return pd.Series([used_price(price, a, condition, first, later) for a in ages], index=ages)


def price_many(bundle, table):
    missing = [c for c in INPUTS if c not in table.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    data = table[INPUTS].copy()
    for column, unit in [("Ram", "GB"), ("Weight", "kg"), ("Inches", "")]:
        data[column] = to_number(data[column], unit)
    text = [c for c in INPUTS if c not in ("Ram", "Weight", "Inches")]
    for column in text:
        data[column] = data[column].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()

    checks = {
        "Ram must be 1 to 128": ~data["Ram"].between(1, 128),
        "Inches must be 10 to 18.4": ~data["Inches"].between(10, 18.4),
        "Weight must be 0.5 to 6": ~data["Weight"].between(0.5, 6),
        "ScreenResolution needs a value like 1920x1080": ~data["ScreenResolution"].str.contains(r"\d+x\d+", na=False),
        "Memory needs a value like 256GB SSD": ~data["Memory"].str.contains(r"\d(?:GB|TB)\s+(?:SSD|HDD|Flash|Hybrid)", na=False),
        "Cpu needs a speed like 2.5GHz": ~data["Cpu"].str.contains(r"[\d.]+GHz", na=False),
        "Company, TypeName, Gpu and OpSys cannot be empty":
            data[["Company", "TypeName", "Gpu", "OpSys"]].isna().any(axis=1),
    }
    age = to_number(table["Age"]) if "Age" in table else pd.Series(np.nan, index=table.index)
    condition = table["Condition"] if "Condition" in table else pd.Series(np.nan, index=table.index)
    if "Age" in table:
        checks["Age must be 0 to 30"] = table["Age"].notna() & ~age.between(0, 30)
    if "Condition" in table:
        checks["Condition must be " + ", ".join(CONDITION)] = condition.notna() & ~condition.isin(list(CONDITION))

    problems = pd.Series("", index=table.index)
    for message, bad in checks.items():
        problems = problems.where(~bad.astype(bool), problems + message + ". ")
    ok = problems.eq("")
    result = table.copy()
    for column in ["List price", "Low", "High", "Used price"]:
        result[column] = np.nan
    if ok.any():
        price = bundle["model"].predict(data[ok].astype({c: object for c in text})).astype(float)
        result.loc[ok, "List price"] = price.round(0)
        result.loc[ok, "Low"] = (price * np.exp(-bundle["margin"])).round(0)
        result.loc[ok, "High"] = (price * np.exp(bundle["margin"])).round(0)
        result.loc[ok, "Used price"] = [
            round(used_price(p, 0 if pd.isna(a) else a, "Good" if pd.isna(c) else c, FIRST_YEAR_DROP, LATER_YEAR_DROP))
            if not (pd.isna(a) and pd.isna(c)) else np.nan
            for p, a, c in zip(price, age[ok], condition[ok])]
    result["Status"] = problems.str.strip().replace("", "Priced")
    return result

import numpy as np
import pandas as pd

from src.config import RAW, REFERENCE

TEXT_COLUMNS = ["Company", "TypeName", "ScreenResolution", "Cpu", "Memory", "Gpu", "OpSys"]
LOW_POWER_CPU = r"Celeron|Pentium|Atom|AMD E-Series|AMD A\d|Cortex"
HIGH_POWER_CPU = r"Xeon|\d{4}H[QK]|Ryzen"


def load_raw(path=RAW):
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def to_number(series, unit=""):
    return pd.to_numeric(series.astype("string").str.replace(unit, "", regex=False).str.strip(),
                         errors="coerce").astype(float)


def clean(raw):
    log = {"raw_rows": len(raw)}
    df = raw.dropna(how="all").copy()
    log["blank_rows_removed"] = len(raw) - len(df)

    before = len(df)
    df = df.drop_duplicates().copy()
    log["duplicate_rows_removed"] = before - len(df)

    for col in TEXT_COLUMNS:
        df[col] = (df[col].astype("string").str.replace("\u039c", "M", regex=False)
                   .str.replace("<U+039C>", "M", regex=False)
                   .str.replace(r"\s+", " ", regex=True).str.strip())
    df["Memory"] = df["Memory"].mask(df["Memory"].eq("?"))
    df["Ram"] = to_number(df["Ram"], "GB")
    df["Inches"] = to_number(df["Inches"])
    df["Weight"] = to_number(df["Weight"], "kg")

    df, flags = flag_impossible(df)
    log.update(flags)
    log["clean_rows"] = len(df)
    return df.astype({c: object for c in TEXT_COLUMNS}), log


def flag_impossible(df):
    df = df.copy()
    log = {}

    bad_inches = df["Inches"].notna() & ~df["Inches"].between(10, 18.4)
    log["impossible_screen_sizes"] = int(bad_inches.sum())
    df.loc[bad_inches, "Inches"] = np.nan

    typical = df.groupby("TypeName")["Weight"].transform("median")
    ratio = df["Weight"] / typical
    bad_weight = df["Weight"].notna() & ~ratio.between(0.3, 2.3)
    log["impossible_weights"] = int(bad_weight.sum())
    df.loc[bad_weight, "Weight"] = np.nan

    low_power = df["Cpu"].str.contains(LOW_POWER_CPU, regex=True, na=False)
    high_power = df["Cpu"].str.contains(HIGH_POWER_CPU, regex=True, na=False)
    bad_ram = (df["Ram"].le(2) & ~low_power) | (df["Ram"].ge(64) & ~high_power)
    log["impossible_ram"] = int(bad_ram.sum())
    df.loc[bad_ram, "Ram"] = np.nan

    log["missing_storage"] = int(df["Memory"].isna().sum())
    return df, log


def audit(df, reference_path=REFERENCE):
    ref = load_raw(reference_path).loc[df.index]
    raw = load_raw().loc[df.index]
    units = {"Inches": "", "Weight": "kg", "Ram": "GB"}
    rows = []
    for col, unit in units.items():
        truth = to_number(ref[col], unit)
        given = to_number(raw[col], unit)
        wrong = ~np.isclose(given.fillna(-1), truth)
        flagged = df[col].isna()
        rows.append({
            "column": col,
            "wrong_in_raw": int(wrong.sum()),
            "caught": int((wrong & flagged).sum()),
            "missed": int((wrong & ~flagged).sum()),
            "false_alarms": int((~wrong & flagged).sum()),
        })
    wrong = raw["Memory"].astype(str) != ref["Memory"].astype(str)
    flagged = df["Memory"].isna()
    rows.append({"column": "Memory", "wrong_in_raw": int(wrong.sum()),
                 "caught": int((wrong & flagged).sum()), "missed": int((wrong & ~flagged).sum()),
                 "false_alarms": int((~wrong & flagged).sum())})
    return pd.DataFrame(rows)

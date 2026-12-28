import numpy as np
import pandas as pd
import pytest

from src.cleaning import audit, clean, load_raw
from src.features import (LaptopFeatures, cpu_class, cpu_family, cpu_generation, os_group,
                          parse_storage, tier, GPU_TIERS)
from src.resale import used_price
from src.split import families, folds, train_test


@pytest.fixture(scope="module")
def data():
    return clean(load_raw())


def test_cleaning_counts(data):
    df, log = data
    assert log["raw_rows"] == 1303
    assert log["blank_rows_removed"] == 30
    assert log["duplicate_rows_removed"] == 29
    assert len(df) == 1244
    assert not df.duplicated().any()


def test_known_errors_are_caught_without_false_alarms(data):
    result = audit(data[0])
    assert result["caught"].sum() == 26
    assert result["missed"].sum() == 0
    assert result["false_alarms"].sum() == 0


def test_cleaning_does_not_depend_on_price():
    raw = load_raw()
    changed = raw.assign(Price=raw["Price"] * 3 + 7)
    a, b = clean(raw)[0], clean(changed)[0]
    pd.testing.assert_frame_equal(a.drop(columns="Price"), b.drop(columns="Price"))


@pytest.mark.parametrize("text,ssd,hdd,flash", [
    ("128GB SSD +  1TB HDD", 128, 1000, 0),
    ("256GB SSD +  256GB SSD", 512, 0, 0),
    ("1.0TB Hybrid", 0, 1000, 0),
    ("32GB Flash Storage", 0, 0, 32),
])
def test_storage(text, ssd, hdd, flash):
    assert parse_storage(text) == {"SSD": ssd, "HDD": hdd, "Flash": flash}


def test_processor_parsing():
    assert cpu_family("Intel Core i7 7700HQ 2.8GHz") == "Core i7"
    assert cpu_class("Intel Core i7 7700HQ 2.8GHz") == "High performance"
    assert cpu_class("Intel Core i5 8250U 1.6GHz") == "Low power"
    assert cpu_generation("Intel Core i5 8250U 1.6GHz") == 8
    assert np.isnan(cpu_generation("Intel Celeron Dual Core N3350 1.1GHz"))


def test_other_parsers():
    assert os_group("Mac OS X") == "macOS"
    assert os_group("Windows 10 S") == "Windows"
    assert tier("Nvidia GeForce GTX 1080", GPU_TIERS) > tier("Intel HD Graphics 620", GPU_TIERS)


def test_features_are_complete(data):
    df = data[0].drop(columns="Price")
    out = LaptopFeatures().fit(df).transform(df)
    assert out.shape == (1244, 20)
    assert not out.isna().any().any()


def test_no_laptop_family_is_shared(data):
    train, test = train_test(data[0])
    assert not set(families(train)) & set(families(test))
    groups = families(train)
    for a, b in folds().split(train, groups=groups):
        assert not set(groups.iloc[a]) & set(groups.iloc[b])


def test_used_price():
    assert used_price(100000, 0, "Like new") == 100000
    assert used_price(100000, 1, "Like new") == pytest.approx(70000)
    assert used_price(100000, 2, "Good") == pytest.approx(51660)
    assert used_price(100000, 40, "Fair") == pytest.approx(10000)
    with pytest.raises(ValueError):
        used_price(100000, -1, "Good")

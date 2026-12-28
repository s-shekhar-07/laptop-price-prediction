import joblib
import pandas as pd
import pytest

from src.config import CLEAN, MODEL, REPORTS
from src.features import LaptopFeatures
from src.pricing import (INPUTS, PRESETS, bigger_storage, compare_reasons, deal_check, estimate, price_many, reasons,
                         to_row, to_spec, upgrades)

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run train.py first")


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(MODEL)


@pytest.fixture(scope="module")
def listings():
    return pd.read_csv(CLEAN, index_col="row_id")


@pytest.mark.parametrize("name", PRESETS)
def test_reasons_add_up_to_the_price(bundle, name):
    row = to_row(PRESETS[name])
    start, effects = reasons(bundle, row)
    assert start + effects.sum() == pytest.approx(estimate(bundle, row)["price"], rel=1e-3)


def test_comparison_adds_up_to_the_gap(bundle):
    a, b = to_row(PRESETS["Student"]), to_row(PRESETS["Gaming"])
    gap = estimate(bundle, b)["price"] - estimate(bundle, a)["price"]
    assert compare_reasons(bundle, a, b).sum() == pytest.approx(gap, rel=1e-3)


def test_every_listing_survives_the_form(bundle, listings):
    full = listings.dropna(subset=INPUTS)
    rebuilt = pd.concat([to_row(to_spec(r)) for r in full.to_dict("records")], ignore_index=True)
    rebuilt.index = full.index
    step = LaptopFeatures().fit(full)
    pd.testing.assert_frame_equal(step.transform(rebuilt), step.transform(full), check_dtype=False)


def test_deal_check():
    answers = [deal_check(p, 100, 75, 130)[0] for p in (70, 80, 100, 120, 140)]
    assert answers == ["Unusually low", "Good price", "Fair price", "On the high side", "Too high"]


def test_bigger_storage():
    assert bigger_storage("256GB SSD + 1TB HDD") == "512GB SSD + 1TB HDD"
    assert bigger_storage("1TB HDD") == "256GB SSD + 1TB HDD"
    assert bigger_storage("32GB Flash Storage") == "256GB SSD"
    assert bigger_storage("1TB SSD") is None


def test_more_ram_and_storage_raise_the_student_price(bundle):
    assert (upgrades(bundle, PRESETS["Student"]) > 0).all()


def test_list_pricing_matches_single_pricing_and_flags_bad_rows(bundle, listings):
    table = listings[INPUTS].dropna().head(3).reset_index(drop=True).astype(object)
    table["Ram"] = ["8GB", "8 GB", "lots"]
    table["Age"] = [1, None, 2]
    table["Condition"] = ["Like new", None, "Good"]
    out = price_many(bundle, table)
    alone = estimate(bundle, listings[INPUTS].dropna().head(1))["price"]
    assert out["List price"][0] == pytest.approx(alone, abs=1)
    assert out["Used price"][0] == pytest.approx(alone * 0.7, abs=2)
    assert pd.isna(out["Used price"][1])
    assert "Ram" in out["Status"][2] and pd.isna(out["List price"][2])
    with pytest.raises(ValueError, match="Missing columns"):
        price_many(bundle, table.drop(columns="Cpu"))


def test_estimates_cover_every_listing(listings):
    saved = pd.read_csv(REPORTS / "listing_estimates.csv", index_col="row_id")
    assert saved.index.equals(listings.index)
    assert (saved["Estimate"] > 0).all()

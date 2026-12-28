"""Used-price estimate built on top of the predicted list price.

The dataset has no age or condition column, so these rates are assumptions, not learned values.
"""

FIRST_YEAR_DROP = 0.30
LATER_YEAR_DROP = 0.18
FLOOR = 0.10
CONDITION = {"Like new": 1.00, "Good": 0.90, "Fair": 0.78, "Needs repair": 0.55}


def used_price(list_price, age_years, condition,
               first_year_drop=FIRST_YEAR_DROP, later_year_drop=LATER_YEAR_DROP):
    if age_years < 0:
        raise ValueError("age_years cannot be negative")
    first = min(age_years, 1)
    later = max(age_years - 1, 0)
    retained = (1 - first_year_drop) ** first * (1 - later_year_drop) ** later
    return list_price * max(retained * CONDITION[condition], FLOOR)

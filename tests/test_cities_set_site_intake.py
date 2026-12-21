"""A site whose linked cities say how much they send it takes the sum as its intake.

Climate TRACE builds, for each Brazilian city, its waste by year and the % it sends
each of its landfills by year, and hands SWEET the tonnes that makes at each site
(``city_site_tonnes_by_year``). The site's intake is then the sum of its cities'
tonnes, and each city's virtual landfill takes exactly its own, so a city's waste at a
site and the site's intake are one set of numbers. Decided 2026-12-17 ("cities lead").
"""

import json

import numpy as np
import pandas as pd
import pytest

from SWEET_python import city_params
from SWEET_python.city_params import (
    CITY_SITE_TONNES_COLUMN,
    _city_site_tonnes,
    site_intake_years,
    site_open_and_close_years,
)
from SWEET_python.constants import MODEL_END_YEAR, MODEL_START_YEAR, NEVER_CLOSES

YEARS = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
BIG, SMALL = 3001, 3002
#: The site's own intake, which the cities' tonnes replace.
SITE_OWN_INTAKE = 999_999.0


def _tonnes(level, first=MODEL_START_YEAR):
    """A city's tonnes to the site: *level* growing 1% a year from 2000, none before *first*."""
    return {str(y): (level * 1.01 ** (y - 2000) if y >= first else 0.0) for y in YEARS}


def _rows(big=None, small=None, as_text=True):
    big = _tonnes(80_000.0) if big is None else big
    small = _tonnes(5_000.0) if small is None else small
    encode = json.dumps if as_text else (lambda value: value)
    return pd.DataFrame(
        {
            "city_id": [BIG, BIG, SMALL],
            "ctf_year": [2018, 2019, 2019],
            "ctf_percent_of_waste_sent": [60.0, 55.0, 100.0],
            "city_population": [400_000.0, 400_000.0, 10_000.0],
            "city_population_year": [2022, 2022, 2022],
            CITY_SITE_TONNES_COLUMN: [encode(big), encode(big), encode(small)],
        }
    )


def _site_row(open_year=1990.0, close_year=np.nan):
    return pd.Series(
        {
            "asset_identifier": 17521,
            "iso3_country": "BRA",
            "type": "Sanitary Landfill",
            "income_id": "UMC",
            "annual_incoming_waste": SITE_OWN_INTAKE,
            "incoming_waste_year": 2019.0,
            "site_open_year": open_year,
            "site_close_year": close_year,
            "waste_depth": 10.0,
            "landfill_gas_collection": False,
            "gas_collection_efficiency": np.nan,
            "latitude": -9.97,
            "longitude": -67.81,
            "precipitation": 2000.0,
            "temperature": 25.0,
        }
    )


def _run(rows, site_row=None):
    pop_data = pd.DataFrame(
        {"growth_rate_historic": [1.01], "growth_rate_future": [1.01]}, index=["BRA"]
    )
    city = city_params.City("17521")
    city.citysite_estimate_trace(
        _site_row() if site_row is None else site_row, citysite_rows=rows, pop_data=pop_data
    )
    return city.baseline_parameters


def _landfill_waste(baseline, city_id):
    landfill = next(lf for lf in baseline.landfills if lf.city_id == city_id)
    return landfill.waste_mass_df.sum(axis=1)


# --------------------------------------------------------------------------- #
# Reading the tonnes
# --------------------------------------------------------------------------- #


def test_no_column_means_the_site_keeps_its_own_intake_and_split():
    rows = _rows().drop(columns=[CITY_SITE_TONNES_COLUMN])
    assert _city_site_tonnes(rows, YEARS) is None


#: What a blank cell can read as: missing, or empty text from a CSV read as strings.
BLANKS = [np.nan, None, "", "   "]


@pytest.mark.parametrize("blank", BLANKS)
def test_a_blank_column_means_the_same(blank):
    rows = _rows().assign(**{CITY_SITE_TONNES_COLUMN: blank})
    assert _city_site_tonnes(rows, YEARS) is None


@pytest.mark.parametrize("as_text", [True, False])
def test_each_city_is_read_once_as_text_or_a_mapping(as_text):
    tonnes = _city_site_tonnes(_rows(as_text=as_text), YEARS)
    assert list(tonnes.columns) == [BIG, SMALL]
    assert tonnes.at[2000, BIG] == pytest.approx(80_000.0)
    assert tonnes.at[2000, SMALL] == pytest.approx(5_000.0)


def test_a_year_missing_from_a_city_is_zero():
    small = {"2019": 5_000.0}
    tonnes = _city_site_tonnes(_rows(small=small), YEARS)
    assert tonnes.at[2019, SMALL] == 5_000.0
    assert tonnes[SMALL].drop(2019).eq(0.0).all()


@pytest.mark.parametrize("blank", BLANKS)
def test_one_city_without_tonnes_beside_one_with_them_is_an_error(blank):
    rows = _rows()
    rows.loc[rows.city_id == SMALL, CITY_SITE_TONNES_COLUMN] = blank
    with pytest.raises(ValueError, match="blank for cities"):
        _city_site_tonnes(rows, YEARS)


# --------------------------------------------------------------------------- #
# The site modelled from them
# --------------------------------------------------------------------------- #


def test_each_city_deposits_exactly_its_own_tonnes():
    baseline = _run(_rows())
    for city_id, level in ((BIG, 80_000.0), (SMALL, 5_000.0)):
        waste = _landfill_waste(baseline, city_id)
        assert waste.at[2000] == pytest.approx(level)
        assert waste.at[2030] == pytest.approx(level * 1.01**30)


def test_the_site_intake_is_the_sum_of_its_cities_not_its_own_figure():
    baseline = _run(_rows())
    site = sum(lf.waste_mass_df.sum(axis=1) for lf in baseline.landfills)
    assert site.at[2019] == pytest.approx(85_000.0 * 1.01**19)
    assert site.max() < SITE_OWN_INTAKE


def test_the_split_is_each_citys_tonnes_over_the_sum():
    baseline = _run(_rows())
    shares = baseline.fraction_of_waste_df
    assert shares.at[2019, BIG] == pytest.approx(80_000.0 / 85_000.0)
    assert np.allclose(shares.loc[1990:].sum(axis=1), 1.0)


def test_years_before_the_site_opens_take_nothing():
    baseline = _run(_rows())  # opens 1990
    for city_id in (BIG, SMALL):
        waste = _landfill_waste(baseline, city_id)
        assert waste.loc[:1989].eq(0.0).all()
        assert waste.at[1990] > 0


def test_a_city_that_starts_sending_later_adds_nothing_before():
    baseline = _run(_rows(small=_tonnes(5_000.0, first=2010)))
    assert _landfill_waste(baseline, SMALL).loc[:2009].eq(0.0).all()
    assert baseline.fraction_of_waste_df.at[2005, BIG] == pytest.approx(1.0)


def test_a_site_with_one_city_takes_that_citys_tonnes():
    rows = _rows().loc[lambda r: r.city_id == SMALL]
    baseline = _run(rows)
    assert len(baseline.landfills) == 1
    assert _landfill_waste(baseline, SMALL).at[2000] == pytest.approx(5_000.0)


def test_a_single_row_takes_its_citys_tonnes_too():
    row = _rows().loc[lambda r: r.city_id == SMALL].iloc[0]
    baseline = _run(row)
    assert _landfill_waste(baseline, SMALL).at[2000] == pytest.approx(5_000.0)


# --------------------------------------------------------------------------- #
# The years a site takes waste, which Climate TRACE reads too
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "open_year, close_year, expected",
    [
        (2005.0, np.nan, (2005, NEVER_CLOSES)),
        ("2005.0", "2019.0", (2005, 2019)),
        ("NS", np.nan, (MODEL_START_YEAR, NEVER_CLOSES)),
        (np.nan, 2019, (MODEL_START_YEAR, 2019)),
        (1950, np.nan, (MODEL_START_YEAR, NEVER_CLOSES)),
        (20007, np.nan, (2007, NEVER_CLOSES)),
    ],
)
def test_open_and_close_years(open_year, close_year, expected):
    row = pd.Series({"site_open_year": open_year, "site_close_year": close_year})
    assert site_open_and_close_years(row) == expected


def test_a_site_takes_waste_from_its_open_year_through_its_close_year():
    row = pd.Series({"site_open_year": 2005.0, "site_close_year": 2019.0})
    taking = site_intake_years(row, YEARS)
    assert taking.loc[2005:2019].eq(1.0).all()
    assert taking.drop(range(2005, 2020)).eq(0.0).all()

"""Waste in place counts a deposit from the month it arrives; only its methane waits.

SWEET's methane starts half a year after waste is deposited
(``model_v2.DECAY_DELAY_YEARS``). Until 2026-12 both engines built waste in place
from the methane's own masked decay matrix, so a deposit was left out of waste in
place until its methane started: for about half a year in the monthly engine, and
for its own year in the annual one. The waste was in the landfill all along. At an
open site the monthly engine's waste in place ran about six and a half months of
degradable intake low, and Climate TRACE publishes that figure as the site's
activity.

Now a deposit counts whole from its own month (year in the annual engine), stays
whole while its methane waits, then decays exactly as before. The methane does not
change.
"""

import numpy as np
import pandas as pd
import pytest

from SWEET_python import defaults_2019
from SWEET_python.model_v2 import SWEET

TYPES = ["food", "green", "wood", "paper_cardboard", "textiles"]
K = 0.12
CITY = {"components": TYPES}
PARAMS = {"year_of_data_pop": None, "growth_rate_historic": None, "growth_rate_future": None}


def _site(waste: pd.DataFrame, k=K, mcf=1.0, capture=None):
    years = waste.index
    return {
        "open_date": int(years[0]),
        "close_date": None,
        "ks": {t: pd.Series(k, index=years) for t in TYPES},
        "waste_mass_df": waste,
        "mcf": pd.Series(mcf, index=years),
        "gas_capture_efficiency": capture if capture is not None else pd.Series(0.0, index=years),
        "oxidation_factor": pd.Series(0.1, index=years),
        "flaring": pd.Series(0.98, index=years),
    }


def _food_only(tonnes_by_year: dict, first=2001, last=2050) -> pd.DataFrame:
    years = pd.Index(range(first, last + 1))
    food = [float(tonnes_by_year.get(y, 0.0)) for y in years]
    return pd.DataFrame({t: food if t == "food" else 0.0 for t in TYPES}, index=years)


def _every_year(first=1990, last=2050, close=None) -> pd.DataFrame:
    """Each type a constant tonnage a year, through the close year if one is given."""
    years = pd.Index(range(first, last + 1))
    tonnes = {"food": 1000.0, "green": 300.0, "wood": 200.0, "paper_cardboard": 500.0, "textiles": 100.0}
    return pd.DataFrame(
        {t: [v if close is None or y <= close else 0.0 for y in years] for t, v in tonnes.items()},
        index=years,
    )


def _monthly(attrs):
    model = SWEET(CITY, PARAMS, attrs)
    wip, q, ch4, captured = model.estimate_emissions_monthly()
    return wip, q, ch4, captured, model


def _annual(attrs):
    return SWEET(CITY, PARAMS, attrs).estimate_emissions2()


def _month_starts(first_year: int):
    """Each month's start in years since the first, as the monthly engine counts time."""
    months = pd.date_range(f"{first_year}-01-01", "2050-12-01", freq="MS")
    frac = months.days_in_month.values / np.where(months.is_leap_year, 366, 365)
    return months, frac, np.concatenate(([0.0], np.cumsum(frac)))[:-1]


class TestMonthlyEngine:
    def test_a_deposit_counts_whole_from_its_own_month(self):
        """1,000 t of food arrives through 2001. January's waste starts to make
        methane on 1 August, so up to July nothing has decayed: waste in place is
        everything deposited so far, the arriving month included. It used to be 0."""
        wip, q, *_ = _monthly(_site(_food_only({2001: 1000.0})))
        months, frac, _ = _month_starts(2001)
        deposited = np.cumsum(np.where(months.year == 2001, 1000.0 * frac, 0.0))

        first_seven = slice("2001-01-01", "2001-07-01")
        np.testing.assert_allclose(wip.loc[first_seven, "food"], deposited[:7], rtol=1e-12)
        assert wip.loc["2001-01-01", "food"] == pytest.approx(1000.0 * 31 / 365, rel=1e-12)
        assert (q.loc[first_seven, "total"] == 0).all(), "the methane still waits half a year"
        assert q.loc["2001-08-01", "total"] > 0

    def test_each_deposit_stays_whole_through_the_delay_then_decays_as_before(self):
        """Every month from 2001 to 2050 against the formula: a deposit counts whole
        until it is half a year old, then exp(-k x (age - 0.5)), the decay the
        methane has always used."""
        wip, *_ = _monthly(_site(_food_only({2001: 1000.0})))
        months, frac, t = _month_starts(2001)
        deposit = np.where(months.year == 2001, 1000.0 * frac, 0.0)

        age = t[:, None] - t[None, :]  # row: the month asked about; column: the deposit month
        fraction = np.where(age < 0.5, 1.0, np.exp(-K * (age - 0.5)))
        fraction[age < 0] = 0.0  # not deposited yet
        expected = fraction @ deposit

        np.testing.assert_allclose(wip["food"].to_numpy(), expected, rtol=1e-12, atol=1e-9)

    def test_waste_in_place_is_the_waste_making_methane_plus_the_waste_waiting(self):
        """At a site taking the same waste every year, the waste making methane in a
        month is its methane over k x L0 x MCF x the month's length. Waste in place
        holds that plus the deposits still waiting to start: the arriving month and
        the five or six before it, about half a year of intake."""
        waste = _every_year()
        mcf = 0.8
        wip, _, ch4, *_ = _monthly(_site(waste, mcf=mcf))
        months, frac, _ = _month_starts(1990)
        later = months.year >= 1991
        for waste_type in TYPES:
            making_methane = ch4[waste_type].to_numpy() / (K * defaults_2019.L_0[waste_type] * mcf * frac)
            waiting = wip[waste_type].to_numpy() - making_methane
            yearly = waste[waste_type].iloc[0]
            assert waiting[later].min() > 0.48 * yearly, waste_type
            assert waiting[later].max() < 0.60 * yearly, waste_type

    def test_waste_in_place_never_exceeds_what_was_deposited(self):
        """A site that grows, then closes: waste in place never holds more than has
        arrived, and never less than nothing."""
        years = pd.Index(range(1985, 2051))
        tonnes = [0.0 if y > 2024 else 500.0 * 1.04 ** (y - 1985) for y in years]
        waste = pd.DataFrame({t: tonnes for t in TYPES}, index=years)
        wip, *_ = _monthly(_site(waste, k=0.3))
        months, frac, _ = _month_starts(1985)
        arrived = np.cumsum(waste["food"].reindex(months.year).to_numpy() * frac)

        food = wip["food"].to_numpy()
        assert (food >= 0).all()
        assert (food <= arrived * (1 + 1e-12)).all()


class TestAnnualEngine:
    def test_a_deposit_counts_whole_in_its_own_year(self):
        wip, *_ = _annual(_site(_food_only({2001: 1000.0}, first=2000)))
        assert wip.loc[2000, "food"] == 0.0
        assert wip.loc[2001, "food"] == pytest.approx(1000.0, rel=1e-12)  # was 0
        assert wip.loc[2002, "food"] == pytest.approx(1000.0 * np.exp(-0.5 * K), rel=1e-12)
        assert wip.loc[2010, "food"] == pytest.approx(1000.0 * np.exp(-8.5 * K), rel=1e-12)

    def test_waste_in_place_is_the_waste_making_methane_plus_the_years_own_deposit(self):
        waste = _every_year(close=2030)
        mcf = 0.8
        wip, _, ch4, _ = _annual(_site(waste, mcf=mcf))
        for waste_type in TYPES:
            making_methane = ch4[waste_type] / (K * defaults_2019.L_0[waste_type] * mcf)
            np.testing.assert_allclose(wip[waste_type] - making_methane, waste[waste_type], rtol=1e-9, atol=1e-6)


def test_methane_is_unchanged():
    """Pinned from sweet/2026.12.1, before waste in place changed: a site taking
    2,100 t a year from 1990 to 2030, capturing 60% from 2010. Emissions, methane
    made, methane captured and particulates, in both engines."""
    years = pd.Index(range(1990, 2051))
    capture = pd.Series([0.6 if y >= 2010 else 0.0 for y in years], index=years)
    attrs = lambda: _site(_every_year(close=2030), capture=capture)  # noqa: E731

    _, q, ch4, captured, model = _monthly(attrs())
    expected_monthly = {
        "1990-07-01": 0.0,
        "1990-08-01": 186.78592271119118,
        "2025-06-01": 7255.132454007845,
        "2031-01-01": 7626.013276426186,
        "2050-12-01": 735.2360658014223,
    }
    for month, value in expected_monthly.items():
        assert q.loc[month, "total"] == pytest.approx(value, rel=1e-12, abs=1e-12), month
    assert ch4.loc["2025-06-01"].sum() == pytest.approx(19503.044231203883, rel=1e-12)
    assert captured.loc["2025-06-01"].sum() == pytest.approx(11467.79000794788, rel=1e-12)
    assert model.pm2p5_kg_monthly.loc["2025-06-01"] == pytest.approx(2.7522696019074915, rel=1e-12)

    _, q, ch4, _ = _annual(attrs())
    expected_annual = {1990: 0.0, 1991: 24624.128906720638, 2025: 88657.47629525026, 2031: 89350.21173928761}
    for year, value in expected_annual.items():
        assert q.loc[year, "total"] == pytest.approx(value, rel=1e-12, abs=1e-12), year
    assert ch4.loc[2025].sum() == pytest.approx(238326.54918078025, rel=1e-12)

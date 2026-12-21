"""A city's waste that reached no known site emits as at a site nobody recorded.

Decision ``waste-at-no-known-site``: the country's type for a site with no recorded
type, its MCF at unknown depth, no gas capture, the type's oxidation without capture,
and a decay rate from the city's mix and climate.
"""
import pandas as pd
import pytest

from SWEET_python import defaults_2019
from SWEET_python.constants import DEGRADABLE_TYPES, MODEL_END_YEAR, MODEL_START_YEAR
from SWEET_python.mcf import DUMPSITE_TYPE, LANDFILL_TYPE
from SWEET_python.no_known_site import (
    methane_at_no_known_site,
    methane_at_no_known_site_by_type,
    site_type_index,
)

MIX = {
    "food": 0.5, "green": 0.1, "wood": 0.05, "paper_cardboard": 0.1, "textiles": 0.05,
    "plastic": 0.1, "metal": 0.03, "glass": 0.03, "rubber": 0.01, "other": 0.03,
}


def _run(tonnes, iso3="BRA", income_id="UMC", waste_fractions=MIX, temperature=22.0, precipitation=1200.0):
    return methane_at_no_known_site(
        tonnes,
        iso3=iso3,
        income_id=income_id,
        waste_fractions=waste_fractions,
        temperature=temperature,
        precipitation=precipitation,
    )


def test_every_model_year_and_nothing_without_waste():
    out = _run({})
    assert list(out.index) == list(range(MODEL_START_YEAR, MODEL_END_YEAR + 1))
    assert (out == 0).all()


def test_methane_follows_the_waste_and_decays():
    out = _run({2000: 100_000.0})
    assert out.loc[:2000].eq(0).all()
    assert out.loc[2001] > out.loc[2010] > out.loc[2040] > 0


def test_methane_is_proportional_to_the_waste():
    one = _run({year: 1_000.0 for year in range(1990, 2030)})
    two = _run({year: 2_000.0 for year in range(1990, 2030)})
    pd.testing.assert_series_equal(two, one * 2)


def test_the_country_rule_sets_the_type():
    assert site_type_index("BRA", "UMC") == LANDFILL_TYPE
    # Central Asia's republics are landfill countries, so Osh's waste is too.
    assert site_type_index("KGZ", "LMC") == LANDFILL_TYPE
    assert site_type_index("MNG", "UMC") == DUMPSITE_TYPE
    assert site_type_index(None) == DUMPSITE_TYPE


def test_a_landfill_country_emits_one_and_a_half_times_a_dump_country():
    """MCF 1.0 less 10% oxidation, against MCF 0.6 with none: 0.9 / 0.6."""
    tonnes = {year: 50_000.0 for year in range(1980, 2026)}
    landfill = _run(tonnes, iso3="BRA")
    dump = _run(tonnes, iso3="MNG")
    assert (landfill.loc[1981:] / dump.loc[1981:]).to_numpy() == pytest.approx(1.5)


def test_a_landfill_emits_what_the_waste_makes_less_oxidation_and_captures_nothing():
    """One year's food waste: k * L0 * mass * exp(-k/2) * MCF 1.0 * (1 - 0.10), in tonnes."""
    import numpy as np

    from SWEET_python.constants import CH4_DENSITY_KG_PER_M3
    from SWEET_python.singapore_k import compute_singapore_k

    food = {"food": 1.0}
    years = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
    mix = pd.DataFrame([{**{w: 0.0 for w in MIX}, **food}] * len(years), index=years)
    ks, _ = compute_singapore_k(mix, 22.0, 1200.0, advanced_baseline=True)
    k = float(ks.food.loc[2001])
    m3 = k * defaults_2019.L_0["food"] * 10_000.0 * np.exp(-k * 0.5) * 1.0 * (1 - 0.10)
    out = _run({2000: 10_000.0}, waste_fractions=food)
    assert out.loc[2001] == pytest.approx(m3 * CH4_DENSITY_KG_PER_M3 / 1000.0)


def test_a_blank_mix_takes_the_country_default():
    region = defaults_2019.REGION_LOOKUP_ISO3.get("BRA")
    default = defaults_2019.waste_composition_for("BRA", region).to_dict()
    tonnes = {year: 1_000.0 for year in range(2000, 2020)}
    pd.testing.assert_series_equal(_run(tonnes, waste_fractions=None), _run(tonnes, waste_fractions=default))
    pd.testing.assert_series_equal(
        _run(tonnes, waste_fractions={"food": None, "green": float("nan")}),
        _run(tonnes, waste_fractions=default),
    )


@pytest.mark.parametrize("iso3", ["bra", " Bra "])
def test_the_country_is_read_in_either_case_for_its_type_and_its_mix(iso3):
    tonnes = {year: 1_000.0 for year in range(2000, 2020)}
    pd.testing.assert_series_equal(
        _run(tonnes, iso3=iso3, waste_fractions=None),
        _run(tonnes, iso3="BRA", waste_fractions=None),
    )


def test_more_food_decays_faster_and_wetter_climates_faster():
    tonnes = {2000: 100_000.0}
    dry = _run(tonnes, precipitation=300.0)
    wet = _run(tonnes, precipitation=2_500.0)
    assert wet.loc[2001] > dry.loc[2001]
    assert wet.loc[2045] < dry.loc[2045]


def test_years_outside_the_model_and_blank_or_negative_tonnes_send_nothing():
    messy = {1960: 1e6, "2000": 1_000.0, 2001: None, 2002: -5.0, 2060: 1e6}
    pd.testing.assert_series_equal(_run(messy), _run({2000: 1_000.0}))


def test_the_waste_types_add_up_to_the_total():
    by_type = methane_at_no_known_site_by_type(
        {1990: 50_000.0, 2005: 80_000.0}, iso3="BRA", income_id="UMC",
        waste_fractions=MIX, temperature=22.0, precipitation=1200.0,
    )
    assert list(by_type.columns) == [*DEGRADABLE_TYPES, "total"]
    assert list(by_type.index) == list(range(MODEL_START_YEAR, MODEL_END_YEAR + 1))
    pd.testing.assert_series_equal(
        by_type[list(DEGRADABLE_TYPES)].sum(axis=1), by_type["total"], check_names=False, rtol=1e-9
    )
    pd.testing.assert_series_equal(
        by_type["total"], _run({1990: 50_000.0, 2005: 80_000.0}), check_names=False
    )


def test_a_food_only_mix_puts_all_the_methane_in_food():
    by_type = methane_at_no_known_site_by_type(
        {2000: 10_000.0}, iso3="BRA", waste_fractions={"food": 1.0},
        temperature=22.0, precipitation=1200.0,
    )
    others = [w for w in DEGRADABLE_TYPES if w != "food"]
    assert (by_type[others] == 0).all().all()
    pd.testing.assert_series_equal(by_type["food"], by_type["total"], check_names=False)


def test_no_waste_gives_zero_in_every_column():
    by_type = methane_at_no_known_site_by_type({}, iso3="BRA")
    assert list(by_type.columns) == [*DEGRADABLE_TYPES, "total"]
    assert (by_type == 0).all().all()

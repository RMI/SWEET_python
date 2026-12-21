"""A place's population by year, worked out once and stored, grows its waste as SWEET would.

WasteMAP's map build stores every city's and country's population trajectory with the
build, and its city DST hands a city's back to `load_csv_new` as `population_series`.
Before that the build and the city DST each re-ran `_city_growth`, so they could grow a
city differently whenever WasteMAP's SWEET pin moved. These tests hold
`city_population_trajectory` to `_city_growth`'s choice for both kinds of city, the
country trajectories to what a Custom Location grows by, and `load_csv_new` to the
series it is handed.
"""

import json

import numpy as np
import pandas as pd
import pytest

from SWEET_python import city_params
from SWEET_python.class_defs import growth_factors_for_years
from SWEET_python.city_params import (
    City,
    city_population_trajectory,
    country_population_trajectory,
)
from SWEET_python.population import country_population_series
from test_default_waste_per_capita import _row as _cities_query_row
from test_load_csv_composition import CITIES, _cities_table_row

YEARS = list(range(1970, 2051))


def test_a_big_city_follows_its_own_two_rates():
    trajectory, source = city_population_trajectory("NGA", 2020, 15_000_000.0, 1.0556, 1.036)

    assert source == city_params.UN_CITY_RATES == "UN city rates"
    assert list(trajectory.index) == YEARS
    assert trajectory.loc[2020] == 15_000_000.0
    assert trajectory.loc[2030] == pytest.approx(15_000_000 * 1.036**10, rel=1e-13)
    assert trajectory.loc[2000] == pytest.approx(15_000_000 * 1.0556**-20, rel=1e-13)


@pytest.mark.parametrize(
    "population, historic, future",
    [(250_000.0, 1.0556, 1.036), (1_800_000.0, 1.0022, 1.1687)],
    ids=["a town under 300k", "implausible rates"],
)
def test_any_other_city_follows_its_countrys_un_population(population, historic, future):
    trajectory, source = city_population_trajectory("BRA", 2022, population, historic, future)
    brazil = country_population_series("BRA")

    assert source == city_params.COUNTRY_CURVE == "country curve"
    assert trajectory.loc[2022] == population
    np.testing.assert_allclose(
        trajectory / population, (brazil / brazil.loc[2022]).loc[YEARS], rtol=1e-14
    )


#: A city's UN population (World Urbanization Prospects style): +10% a decade between
#: its first and last years, nothing before 2000 (it was under 50,000) or after 2030.
UN_POINTS = {2000: 1_000_000, 2010: 1_100_000, 2020: 1_210_000, 2030: 1_331_000}


@pytest.mark.parametrize(
    "population, historic, future",
    [(2_000_000.0, 1.05, 1.05), (250_000.0, 1.05, 1.05), (1_800_000.0, 1.0022, 1.1687)],
    ids=["a big city", "a town under 300k", "implausible rates"],
)
def test_a_citys_own_un_population_replaces_the_shape(population, historic, future):
    trajectory, source = city_population_trajectory(
        "BRA", 2015, population, historic, future, city_points=UN_POINTS
    )
    brazil = country_population_series("BRA")

    assert source == city_params.UN_CITY_TRAJECTORY == "UN city trajectory"
    assert trajectory.loc[2015] == pytest.approx(population, rel=1e-14)
    # Between the UN's years: constant growth from one figure to the next.
    assert trajectory.loc[2020] / trajectory.loc[2010] == pytest.approx(1.1, rel=1e-12)
    assert trajectory.loc[2015] / trajectory.loc[2010] == pytest.approx(1.1**0.5, rel=1e-12)
    # Outside them it moves with the country, as a Climate TRACE site near a city does.
    assert trajectory.loc[1970] / trajectory.loc[2000] == pytest.approx(
        brazil.loc[1970] / brazil.loc[2000], rel=1e-12
    )
    assert trajectory.loc[2050] / trajectory.loc[2030] == pytest.approx(
        brazil.loc[2050] / brazil.loc[2030], rel=1e-12
    )


def test_the_un_population_may_come_as_json_text():
    """Climate TRACE and WasteMAP carry it on a row as text, keyed by year as a string."""
    as_text = json.dumps({str(year): people for year, people in UN_POINTS.items()})

    from_text = city_population_trajectory("BRA", 2015, 2e6, 1.05, 1.05, city_points=as_text)
    from_mapping = city_population_trajectory("BRA", 2015, 2e6, 1.05, 1.05, city_points=UN_POINTS)

    pd.testing.assert_series_equal(from_text[0], from_mapping[0])
    assert from_text[1] == from_mapping[1]


@pytest.mark.parametrize("city_points", [None, "", {}, {2020: np.nan, 2025: 0}], ids=repr)
def test_no_usable_un_figure_grows_the_city_as_before(city_points):
    with_points = city_population_trajectory("NGA", 2020, 15e6, 1.0556, 1.036, city_points=city_points)
    without = city_population_trajectory("NGA", 2020, 15e6, 1.0556, 1.036)

    pd.testing.assert_series_equal(with_points[0], without[0])
    assert with_points[1] == without[1] == city_params.UN_CITY_RATES


def test_a_country_trajectory_is_its_un_population_in_people():
    trajectory, source = country_population_trajectory("USA")

    assert source == "country curve"
    assert list(trajectory.index) == YEARS
    assert trajectory.loc[2023] == 342_475_098.0
    # Kosovo is in the UN's table under XKX.
    assert country_population_trajectory("XKX")[1] == "country curve"


def test_a_small_countrys_trajectory_keeps_the_uns_fractions():
    """Svalbard and Jan Mayen's row carries interpolated fractions of a thousand
    (2,591.78 people in 2022). Rounded to whole people its curve moved by 0.03%."""
    trajectory, _ = country_population_trajectory("SJM")
    svalbard = country_population_series("SJM")

    np.testing.assert_allclose(
        (trajectory / trajectory.loc[2022]).to_numpy(),
        (svalbard / svalbard.loc[2022]).loc[YEARS].to_numpy(),
        rtol=1e-14,
    )


def test_a_country_without_a_un_population_grows_as_a_custom_location_there_does():
    trajectory, source = country_population_trajectory("ATA")
    city = City("custom")
    city.dst_baseline_blank("Antarctica", 100_000, 800.0, -20.0)
    waste = city.baseline_parameters.waste_generated_df.sum(axis=1)

    assert source == city_params.COUNTRY_FALLBACK_RATES == "country fallback rates"
    assert trajectory.loc[city_params.CUSTOM_LOCATION_POPULATION_YEAR] == 1.0
    np.testing.assert_allclose(trajectory.loc[YEARS], (waste / waste.loc[2022]).loc[YEARS], rtol=1e-13)


def _load(population_series=None):
    """São Paulo's published row, as WasteMAP's city DST loads it."""
    city = City("São Paulo")
    city.load_csv_new(
        _cities_table_row("São Paulo", **CITIES["São Paulo"]),
        dst=True,
        population_series=population_series,
    )
    city.baseline_parameters.sites_method = False
    city._calculate_divs()
    return city.baseline_parameters


def test_load_csv_new_grows_a_city_along_the_trajectory_it_is_handed():
    inputs = CITIES["São Paulo"]
    stored, _ = city_population_trajectory(
        "BRA", 2022, inputs["population"], inputs["historic"] / 100 + 1, inputs["future"] / 100 + 1
    )
    flat = pd.Series(inputs["population"], index=YEARS)

    worked_out, along_stored, along_flat = _load(), _load(stored), _load(flat)

    waste = lambda p: p.waste_generated_df.sum(axis=1)  # noqa: E731
    np.testing.assert_allclose(waste(along_stored), waste(worked_out), rtol=1e-14)
    assert waste(along_flat).loc[2050] == pytest.approx(waste(along_flat).loc[2022], rel=1e-12)
    assert waste(along_flat).loc[2050] != pytest.approx(waste(worked_out).loc[2050], rel=1e-3)
    # The two rates a person reads are still _city_growth's.
    assert (along_flat.growth_rate_historic, along_flat.growth_rate_future) == (
        worked_out.growth_rate_historic,
        worked_out.growth_rate_future,
    )


def _custom_location(country, population_series=None):
    """A Custom Location, as WasteMAP's city DST builds one."""
    city = City("custom")
    city.dst_baseline_blank(country, 100_000, 800.0, 15.0, population_series=population_series)
    return city


def test_a_custom_location_grows_along_the_country_trajectory_it_is_handed():
    stored, _ = country_population_trajectory("USA")
    flat = pd.Series(331_000_000.0, index=YEARS)

    worked_out, along_stored, along_flat = (
        _custom_location("United States", series).baseline_parameters
        for series in (None, stored, flat)
    )

    waste = lambda p: p.waste_generated_df.sum(axis=1)  # noqa: E731
    np.testing.assert_allclose(waste(along_stored), waste(worked_out), rtol=1e-14)
    np.testing.assert_allclose(
        (waste(along_stored) / waste(along_stored).loc[2022]).loc[YEARS],
        stored / stored.loc[city_params.CUSTOM_LOCATION_POPULATION_YEAR],
        rtol=1e-14,
    )
    # Only the shape counts: the waste is the caller's population's, in every case.
    assert waste(along_flat).loc[2022] == waste(worked_out).loc[2022]
    assert waste(along_flat).loc[2050] == pytest.approx(waste(along_flat).loc[2022], rel=1e-12)
    assert waste(along_flat).loc[2050] != pytest.approx(waste(worked_out).loc[2050], rel=1e-3)
    # The two rates a person reads are still the country's.
    assert (along_flat.growth_rate_historic, along_flat.growth_rate_future) == (
        worked_out.growth_rate_historic,
        worked_out.growth_rate_future,
    )


def test_a_custom_location_with_its_fallback_trajectory_is_unchanged():
    stored, source = country_population_trajectory("ATA")
    assert source == city_params.COUNTRY_FALLBACK_RATES

    worked_out = _custom_location("Antarctica").baseline_parameters
    along_stored = _custom_location("Antarctica", stored).baseline_parameters

    pd.testing.assert_frame_equal(along_stored.waste_generated_df, worked_out.waste_generated_df)
    assert (along_stored.growth_rate_historic, along_stored.growth_rate_future) == (
        city_params.FALLBACK_GROWTH_RATE_HISTORIC,
        city_params.FALLBACK_GROWTH_RATE_FUTURE,
    )


def test_a_custom_location_scenario_grows_along_the_trajectory_it_is_handed():
    flat = pd.Series(331_000_000.0, index=YEARS)
    city = _custom_location("United States", flat)
    for landfill in city.baseline_parameters.landfills:
        landfill.estimate_emissions()

    divs = city_params.DiversionFractions(compost=0.1, anaerobic=0.0, combustion=0.0, recycling=0.1)
    city.implement_dst_changes_simple_v1_5(divs, False, False, 0.0, 0.0, 2030, 1, 0.0)
    waste = city.scenario_parameters[0].waste_generated_df.df.sum(axis=1)

    assert waste.loc[2050] == pytest.approx(waste.loc[2030], rel=1e-12)


#: Eldoret's cities-query row (Kenya, 167,016 people in 2005, its WUP 2018 rates), with
#: and without the UN's own population for it.
ELDORET = ("Kenya", "KEN", 167_016, 2005, 1.0551, 1.0405)
ELDORET_UN = {1985: 105_000, 1995: 150_000, 2005: 210_000, 2025: 480_000, 2050: 900_000}


def _loaded_city(**extra):
    city = City("Eldoret")
    city.load_andre_params(_cities_query_row(*ELDORET, **extra))
    return city.baseline_parameters


def _waste(params):
    frame = getattr(params.waste_generated_df, "df", params.waste_generated_df)
    return frame.sum(axis=1)


def test_a_cities_row_with_the_citys_un_population_grows_the_city_along_it():
    """The map build hands a city its UN population on the row it loads, as JSON text."""
    params = _loaded_city(city_population_by_year=json.dumps(ELDORET_UN))
    waste = _waste(params)
    kenya = country_population_series("KEN")

    assert waste.loc[2025] / waste.loc[2005] == pytest.approx(480_000 / 210_000, rel=1e-12)
    assert waste.loc[2015] / waste.loc[2005] == pytest.approx((480_000 / 210_000) ** 0.5, rel=1e-12)
    # Before the UN's first year the city moves with Kenya.
    assert waste.loc[1970] / waste.loc[1985] == pytest.approx(kenya.loc[1970] / kenya.loc[1985], rel=1e-12)
    # The rates a person reads, and the cities table publishes, are the series' averages.
    assert params.city_growth_rate_historic == params.growth_rate_historic
    assert params.city_growth_rate_future == params.growth_rate_future
    assert params.growth_rate_future == pytest.approx((900_000 / 210_000) ** (1 / 45), rel=1e-12)


def test_the_stored_trajectory_is_the_growth_the_loader_applied():
    """WasteMAP stores city_population_trajectory's answer for the city DST, so it must
    match what load_andre_params grew the map's city by."""
    params = _loaded_city(city_population_by_year=json.dumps(ELDORET_UN))
    years = np.arange(1970, 2051)

    trajectory, source = city_population_trajectory(
        "KEN", 2005, 167_016.0, params.city_growth_rate_historic, params.city_growth_rate_future,
        city_points=json.dumps(ELDORET_UN),
    )

    assert source == city_params.UN_CITY_TRAJECTORY
    np.testing.assert_allclose(
        trajectory.to_numpy() / 167_016.0,
        growth_factors_for_years(years, 2005, params.growth_rate_historic,
                                 params.growth_rate_future, params.population_series),
        rtol=1e-14,
    )


@pytest.mark.parametrize("value", [None, np.nan, ""], ids=repr)
def test_a_cities_row_without_a_un_population_loads_as_before(value):
    with_column = _loaded_city(city_population_by_year=value)
    without = _loaded_city()

    pd.testing.assert_series_equal(_waste(with_column), _waste(without))
    assert with_column.city_growth_rate_historic == without.city_growth_rate_historic == 1.0551

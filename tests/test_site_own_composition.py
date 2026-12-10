"""A site whose row reports its own waste composition is modelled with it.

`City.import_basics_site` gave every site its country's mix, else its region's, and never
looked at the row. It now reads the row's ``composition_*_percent`` columns by the city
model's rule: a blank among reported values counts as 0, and the shares must add up to
0.98-1.02. Otherwise the site falls back to the default as before, and the defaults
flag says so.

Kyrgyzstan's default is CAREC's national row. Uzbekistan's IPCC row has no plastic, so it
is skipped and an Uzbek site takes the Central Asia average.

Climate TRACE issue #146. The landfills frame carries no composition columns yet, so no
current site's numbers move.
"""

import sys
import types

import numpy as np
import pandas as pd
import pytest

import SWEET_python.defaults_2019 as d
from SWEET_python import city_params
from SWEET_python.city_params import COMPOSITION_PERCENT_COLUMNS, City

YEARS = list(range(city_params.MODEL_START_YEAR, city_params.MODEL_END_YEAR + 1))

# A site's own mix, in percent.
OWN = {
    "food": 40.0, "green": 10.0, "wood": 5.0, "paper_cardboard": 15.0, "textiles": 3.0,
    "plastic": 12.0, "metal": 3.0, "glass": 4.0, "rubber": 1.0, "other": 7.0,
}
CAREC_KYRGYZSTAN = {"food": 0.20, "plastic": 0.21, "glass": 0.10, "other": 0.35}
COUNTRY = {"KGZ": "Kyrgyzstan", "UZB": "Uzbekistan"}


def _percent_columns(mix):
    return {COMPOSITION_PERCENT_COLUMNS[t]: v for t, v in mix.items()}


def _trace_row(iso3="KGZ", mix=None):
    """A Climate TRACE site row, as `site_only_estimate_trace` receives it."""
    return pd.Series({
        "asset_identifier": 999146, "iso3_country": iso3, "type": "Sanitary Landfill",
        "income_id": "LMC", "annual_incoming_waste": 100_000.0, "incoming_waste_year": 2023.0,
        "site_open_year": 1990.0, "site_close_year": np.nan, "waste_depth": 10.0,
        "landfill_gas_collection": False, "gas_collection_efficiency": np.nan,
        "latitude": 42.8, "longitude": 74.6, "precipitation": 450.0, "temperature": 11.0,
        **_percent_columns(mix or {}),
    })


def _pop_data(iso3="KGZ"):
    return pd.DataFrame(
        {"growth_rate_historic": [1.015], "growth_rate_future": [1.01]}, index=[iso3]
    )


class _FakeWeatherDB:
    """Stands in for the weather database the non-trace branch always queries."""

    def connect(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *args, **kwargs):
        return self

    def mappings(self):
        return self

    def fetchone(self):
        return {"avg_total_precip": 450.0, "avg_temperature": 11.0}

    def dispose(self):
        pass


@pytest.fixture
def fake_weather_db(monkeypatch):
    # The branch imports python-dotenv, which SWEET does not declare.
    monkeypatch.setitem(sys.modules, "dotenv", types.SimpleNamespace(load_dotenv=lambda *a, **k: False))
    monkeypatch.setenv("DB_HOST", "localhost")
    monkeypatch.setenv("DB_USER", "test")
    monkeypatch.setenv("DB_PASSWORD", "test")
    monkeypatch.setattr(city_params, "create_engine", lambda *a, **k: _FakeWeatherDB())


def _basics(branch, iso3="KGZ", mix=None, request=None):
    """Run `import_basics_site` down one of its branches; return its dict."""
    city = City("999146")
    city.years_range = range(city_params.MODEL_START_YEAR, city_params.MODEL_END_YEAR + 1)
    if branch == "trace":
        return city.import_basics_site(_trace_row(iso3, mix), _pop_data(iso3), usecase="trace")
    if branch == "trace, yearly rows":
        rows = pd.DataFrame({
            "incoming_waste_year": [2021.0, 2022.0, 2023.0],
            "annual_incoming_waste": [95_000.0, 98_000.0, 100_000.0],
        })
        return city.import_basics_site(
            _trace_row(iso3, mix), _pop_data(iso3), usecase="trace", time_series_rows=rows
        )
    # The non-trace branch takes a one-row frame of WasteMAP's site columns.
    request.getfixturevalue("fake_weather_db")
    row = pd.DataFrame([{
        "Data Source: Waste": "test", "Country": COUNTRY[iso3], "Country ISO3": iso3,
        "Waste in Place Year": 2023, "Longitude": 74.6, "Latitude": 42.8,
        "Waste Accepted (tons/year)": 100_000.0, **_percent_columns(mix or {}),
    }])
    return city.import_basics_site(row, _pop_data(iso3))


BRANCHES = ["trace", "trace, yearly rows", "wastemap"]


def _mix_by_year(basics):
    fractions = basics["waste_fractions"].loc[YEARS]
    assert np.allclose(fractions.sum(axis=1), 1.0)
    first = fractions.iloc[0]
    assert np.allclose(fractions.to_numpy(), first.to_numpy()), "the mix is the same every year"
    return first


def _default(iso3):
    mix = d.waste_composition_for(iso3, "Central Asia")
    return mix / mix.sum()


# --------------------------------------------------------------------------- #
# A usable mix of its own
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("branch", BRANCHES)
def test_a_site_with_its_own_mix_is_modelled_with_it(branch, request):
    basics = _basics(branch, mix=OWN, request=request)
    mix = _mix_by_year(basics)
    for waste_type, percent in OWN.items():
        assert mix[waste_type] == pytest.approx(percent / 100), waste_type
    assert basics["waste_fractions_defaults"] is False
    masses = basics["waste_masses"].loc[2023]
    assert masses["food"] / masses.sum() == pytest.approx(0.40)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_mix_within_two_points_of_100_is_scaled_to_sum_to_one(branch, request):
    mix = _mix_by_year(_basics(branch, mix={**OWN, "other": 8.5}, request=request))
    assert mix["food"] == pytest.approx(40 / 101.5)


def test_blanks_in_a_mix_that_adds_up_count_as_zero():
    basics = _basics("trace", mix={"food": 55.0, "plastic": np.nan, "other": 45.0})
    mix = _mix_by_year(basics)
    assert mix["food"] == pytest.approx(0.55)
    assert mix["plastic"] == 0
    assert basics["waste_fractions_defaults"] is False


def test_a_nullable_column_is_read_like_a_plain_one():
    """A Float64 column holds pd.NA for a blank."""
    row = _trace_row(mix=OWN)
    row[COMPOSITION_PERCENT_COLUMNS["rubber"]] = pd.NA
    row = row.astype(object)
    city = City("999146")
    city.years_range = range(city_params.MODEL_START_YEAR, city_params.MODEL_END_YEAR + 1)
    basics = city.import_basics_site(row, _pop_data(), usecase="trace")
    assert basics["waste_fractions_defaults"] is False
    assert _mix_by_year(basics)["food"] == pytest.approx(40 / 99)


# --------------------------------------------------------------------------- #
# No mix of its own: the country's, else the region's
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("columns", ["absent", "all blank"])
def test_a_kyrgyz_site_without_a_mix_takes_carecs(branch, columns, request):
    blank = {t: np.nan for t in OWN} if columns == "all blank" else None
    basics = _basics(branch, "KGZ", mix=blank, request=request)
    mix = _mix_by_year(basics)
    for waste_type, share in CAREC_KYRGYZSTAN.items():
        assert mix[waste_type] == pytest.approx(share), waste_type
    assert basics["waste_fractions_defaults"] is True


@pytest.mark.parametrize("branch", BRANCHES)
def test_an_uzbek_site_without_a_mix_takes_the_central_asia_average(branch, request):
    """Uzbekistan's IPCC row has no plastic, so it is skipped for the region's."""
    assert d.WASTE_FRACTIONS_COUNTRY.loc["UZB", "plastic"] == 0
    basics = _basics(branch, "UZB", request=request)
    region = d.WASTE_FRACTION_DEFAULTS.loc["Central Asia"]
    expected = region / region.sum()
    mix = _mix_by_year(basics)
    for waste_type in expected.index:
        assert mix[waste_type] == pytest.approx(expected[waste_type]), waste_type
    assert basics["waste_fractions_defaults"] is True


# --------------------------------------------------------------------------- #
# A mix that does not add up falls back
# --------------------------------------------------------------------------- #

NOT_ADDING_UP = {
    "partial": {"food": 60.0, "plastic": 20.0},  # 80%, the rest blank
    "over": {**OWN, "other": 17.0},  # 110%
    "under": {**OWN, "food": 37.0},  # 97%
    "fractions, not percents": {t: v / 100 for t, v in OWN.items()},
    "all zero": {t: 0.0 for t in OWN},
}


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("case", NOT_ADDING_UP)
def test_a_mix_that_does_not_add_up_falls_back_to_the_default(branch, case, request):
    basics = _basics(branch, "KGZ", mix=NOT_ADDING_UP[case], request=request)
    mix = _mix_by_year(basics)
    expected = _default("KGZ")
    for waste_type in expected.index:
        assert mix[waste_type] == pytest.approx(expected[waste_type]), waste_type
    assert basics["waste_fractions_defaults"] is True


# --------------------------------------------------------------------------- #
# Through Climate TRACE's entry points
# --------------------------------------------------------------------------- #

def test_a_trace_site_with_its_own_mix_reports_no_composition_default():
    city = City("999146")
    city.site_only_estimate_trace(_trace_row(mix=OWN), pop_data=_pop_data())
    baseline = city.baseline_parameters
    assert baseline.defaults_used["Waste Fractions"] is False
    assert baseline.waste_fractions.loc[2023, "food"] == pytest.approx(0.40)


def test_a_trace_site_without_one_still_reports_the_default():
    city = City("999146")
    city.site_only_estimate_trace(_trace_row(), pop_data=_pop_data())
    baseline = city.baseline_parameters
    assert baseline.defaults_used["Waste Fractions"] is True
    assert baseline.waste_fractions.loc[2023, "food"] == pytest.approx(0.20)


def test_a_city_linked_site_with_its_own_mix_is_modelled_with_it():
    city_rows = pd.DataFrame({
        "city_id": [1, 2], "ctf_year": [2023, 2023],
        "ctf_percent_of_waste_sent": [100.0, 100.0],
        "city_population": [1_000_000.0, 300_000.0], "city_population_year": [2023, 2023],
    })
    city = City("999146")
    city.citysite_estimate_trace(_trace_row(mix=OWN), citysite_rows=city_rows, pop_data=_pop_data())
    baseline = city.baseline_parameters
    assert baseline.defaults_used["Waste Fractions"] is False
    assert baseline.waste_fractions.loc[2023, "food"] == pytest.approx(0.40)

"""A Climate TRACE site's monthly total covers every month of 2050.

Climate TRACE runs its sites on SWEET's monthly engine (``trace_monthly=True``), and
``City.sum_landfill_emissions`` adds each year's diversion emissions to the landfills'
monthly emissions, a twelfth a month. It spread them by resampling the annual rows,
which are dated 1 January, to month starts. That resample ends at January 2050, so
February to December 2050 came out NaN, and then 0 in ``total_emissions``, while the
landfills were still emitting. Climate TRACE splits ``total_emissions`` between the
cities that send waste to a site, so every Brazilian city's 2050 in the 12/09 run's
``city_year`` was about 8.5% of its 2049: January alone.
"""

import numpy as np
import pandas as pd
import pytest

from SWEET_python.city_params import City
from SWEET_python.constants import GWP100_CH4, MODEL_END_YEAR

MONTHS_OF_2050 = pd.date_range(f"{MODEL_END_YEAR}-01-01", periods=12, freq="MS")
MONTHS_OF_2049 = pd.date_range(f"{MODEL_END_YEAR - 1}-01-01", periods=12, freq="MS")


def _site_row(iso3, asset_id):
    return pd.Series({
        "asset_identifier": asset_id, "iso3_country": iso3, "type": "Sanitary Landfill",
        "income_id": "UMC", "annual_incoming_waste": 100_000.0, "incoming_waste_year": 2019.0,
        "site_open_year": 2005.0, "site_close_year": np.nan, "waste_depth": 10.0,
        "landfill_gas_collection": False, "gas_collection_efficiency": np.nan,
        "latitude": -9.97, "longitude": -67.81, "precipitation": 2000.0, "temperature": 25.0,
    })


def _pop_data(iso3):
    return pd.DataFrame(
        {"growth_rate_historic": [1.01], "growth_rate_future": [1.01]}, index=[iso3]
    )


def _site_only():
    """A site with no city links: ``site_only_estimate_trace``."""
    city = City("999802")
    city.site_only_estimate_trace(_site_row("BRA", 999802), pop_data=_pop_data("BRA"))
    return city


def _shared_by_two_cities():
    """A site two cities send waste to: ``citysite_estimate_trace``, one landfill per city."""
    rows = pd.DataFrame({
        "city_id": [1001, 1002],
        "ctf_year": [2019, 2019],
        "ctf_percent_of_waste_sent": [100.0, 57.11],
        "city_population": [10_266.0, 407_319.0],
        "city_population_year": [2022, 2022],
        "city_waste_tonnes": [684.0, 133_475.0],
        "city_waste_year": [2019, 2019],
    })
    city = City("999803")
    city.citysite_estimate_trace(
        _site_row("BRA", 999803), citysite_rows=rows, pop_data=_pop_data("BRA")
    )
    return city


@pytest.mark.parametrize("build", [_site_only, _shared_by_two_cities])
def test_the_monthly_total_covers_2050_and_equals_its_landfills(build):
    city = build()
    params = city.baseline_parameters
    total = params.total_emissions
    # After the run each landfill's emissions are t CH4 a month, as total_emissions is.
    landfills = sum(
        lf.emissions.reindex(total.index, fill_value=0.0) for lf in params.landfills
    )

    assert MONTHS_OF_2050.isin(total.index).all()
    assert (total.loc[MONTHS_OF_2050, "total"] > 0).all()
    # These sites divert nothing, so the total is the landfills' alone, in every month.
    pd.testing.assert_frame_equal(total, landfills[total.columns], rtol=1e-12)


def test_each_month_adds_a_twelfth_of_its_own_years_diversion_emissions(monkeypatch):
    without_diversion = _site_only().baseline_parameters.total_emissions

    def diversion_rising_by_year(self, scenario):
        # (year - 1900) t CH4 a month for each decaying waste type, given as
        # t CO2e a year as estimate_diversion_emissions gives it.
        years = pd.Index(self.years_range)
        a_year = (years - 1900).to_numpy(dtype=float) * 12 * GWP100_CH4
        self.baseline_parameters.organic_emissions = pd.DataFrame(
            {waste: a_year for waste in self.components}, index=years
        )

    monkeypatch.setattr(City, "estimate_diversion_emissions", diversion_rising_by_year)
    with_diversion = _site_only().baseline_parameters.total_emissions

    added = with_diversion - without_diversion
    components = [c for c in added.columns if c != "total"]
    assert np.allclose(added.loc[MONTHS_OF_2050, components], 150.0, rtol=0, atol=1e-6)
    assert np.allclose(added.loc[MONTHS_OF_2049, components], 149.0, rtol=0, atol=1e-6)
    assert np.allclose(added.loc[MONTHS_OF_2050, "total"], 150.0 * len(components), rtol=0, atol=1e-6)

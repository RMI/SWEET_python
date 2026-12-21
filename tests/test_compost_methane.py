"""A city's composting methane is WARM v16's factor times what it composts.

`mef_compost` is carried in t CO2e per tonne at `GWP100_CH4`, because WasteMAP's
cities table stores it, and `City.sum_landfill_emissions` divides diversion
emissions by the same GWP. So the methane that comes out does not depend on the GWP.
"""

import numpy as np
import pytest

from SWEET_python import defaults_2019
from SWEET_python.city_params import City
from SWEET_python.class_defs import DiversionFractions
from SWEET_python.constants import GWP100_CH4


@pytest.fixture(scope="module")
def composting_city():
    city = City("custom")
    city.dst_baseline_blank("United States", 100_000, 800.0, 15.0)
    for landfill in city.baseline_parameters.landfills:
        landfill.estimate_emissions()
    divs = DiversionFractions(compost=0.2, anaerobic=0.0, combustion=0.0, recycling=0.0)
    city.implement_dst_changes_simple_v1_5(divs, False, False, 0.0, 0.0, 2030, 1, 0.0)
    return city


def test_the_carried_factor_is_the_methane_factor_at_sweets_gwp(composting_city):
    params = composting_city.scenario_parameters[0]
    fractions = params.waste_fractions
    food = float(np.asarray(fractions["food"]).ravel()[0])
    green = float(np.asarray(fractions["green"]).ravel()[0])
    assert params.mef_compost / GWP100_CH4 == pytest.approx(
        defaults_2019.compost_methane_factor(food, green)
    )


def test_composting_methane_is_the_composted_mass_times_the_factor(composting_city):
    params = composting_city.scenario_parameters[0]
    composted = params.divs_df.compost.loc[2035].sum()
    assert composted > 0
    methane = params.organic_emissions.loc[2035].sum() / GWP100_CH4
    assert methane == pytest.approx(composted * params.mef_compost / GWP100_CH4)
    # Between WARM v16's food (3.09 kg/t) and green (4.41 kg/t) factors.
    assert 0.0030 < methane / composted < 0.0045

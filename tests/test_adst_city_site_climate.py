"""A landfill in the city-level advanced DST can have its own climate.

``CityLandfillSpec.temperature`` and ``precipitation`` say what the climate is where the
site is. The site's decay rate is then worked out from them and the city's waste mix, as
Climate TRACE works out each site's, instead of from the city's climate.
"""

import pandas as pd
import pytest
from pydantic import ValidationError

from SWEET_python.advanced_dst_city import (
    AdvancedDSTCityRequest,
    run_advanced_dst_city,
    run_advanced_dst_city_defaults,
)
from SWEET_python.constants import WASTE_TYPES
from SWEET_python.singapore_k import compute_singapore_k

YEARS = range(2000, 2051)
MIX = dict(
    food=0.5, green=0.1, wood=0.05, paper_cardboard=0.1, textiles=0.05,
    plastic=0.1, metal=0.02, glass=0.03, rubber=0.0, other=0.05,
)
ORDER = [
    "food", "green", "wood", "paper_cardboard", "textiles",
    "plastic", "metal", "glass", "rubber", "other",
]
CITY = dict(temperature=15.0, precipitation=600.0)
#: Warmer and wetter than the city, so waste there decays faster.
WET = dict(temperature=26.0, precipitation=2200.0)


def _constant(value):
    return {year: value for year in YEARS}


def _both(value):
    return {"baseline": value, "scenario": value}


def _landfill(**overrides):
    return {
        "landfill_type": _both(0),
        "landfill_open_close": _both([2000, 2050]),
        "gas_capture_efficiency": _both(_constant(0.0)),
        **overrides,
    }


def _request(landfills, *, climate=CITY, other_landfills=None, prevention=None):
    """A city that splits its waste evenly across *landfills*, and other landfills if given."""
    share = 1.0 / (len(landfills) + (other_landfills is not None))
    body = dict(
        city_name="Climateville",
        implement_year=2025,
        waste_mass=_both(_constant(20_000.0)),
        waste_fractions=_both(_constant([MIX[name] for name in ORDER])),
        landfills=landfills,
        landfill_split_timeline=_both(_constant([share] * len(landfills))),
        country="USA",
        **climate,
    )
    if other_landfills is not None:
        body["other_landfills"] = other_landfills
    if prevention is not None:
        body["food_waste_prevention"] = {
            "baseline": _constant(0.0), "scenario": _constant(prevention),
        }
    return AdvancedDSTCityRequest(**body)


def _sites(request, half="baseline"):
    result = run_advanced_dst_city(request, with_site_emissions=True)
    return [site.city["total"] for site in result["site_emissions"][half]]


def _ks(request, half="baseline"):
    return [site["k"].iloc[0] for site in run_advanced_dst_city_defaults(request)[half]]


def test_a_site_that_states_no_climate_has_the_city_s():
    for half in ("baseline", "scenario"):
        silent = _sites(_request([_landfill(), _landfill()]), half)
        stated = _sites(_request([_landfill(**CITY), _landfill()]), half)
        for index in range(2):
            pd.testing.assert_series_equal(stated[index], silent[index])


@pytest.mark.parametrize("half", ["baseline", "scenario"])
def test_a_site_decays_as_it_would_in_a_city_with_its_climate(half):
    """The scenario prevents food waste, which moves the mix and so the rate, in both."""
    [own] = _sites(_request([_landfill(**WET)], prevention=0.8), half)
    [there] = _sites(_request([_landfill()], climate=WET, prevention=0.8), half)
    pd.testing.assert_series_equal(own, there)


def test_a_site_s_climate_moves_only_that_site():
    plain = _sites(_request([_landfill(), _landfill()]))
    warmed = _sites(_request([_landfill(**WET), _landfill()]))
    assert warmed[0].loc[2010] > plain[0].loc[2010] * 1.2
    pd.testing.assert_series_equal(warmed[1], plain[1])


@pytest.mark.parametrize("stated", ["temperature", "precipitation"])
def test_the_half_a_site_leaves_out_is_the_city_s(stated):
    other = "precipitation" if stated == "temperature" else "temperature"
    [k] = _ks(_request([_landfill(**{stated: WET[stated]})]))
    [expected] = _ks(
        _request([_landfill()], climate={stated: WET[stated], other: CITY[other]})
    )
    [city] = _ks(_request([_landfill()]))
    assert k == expected
    assert k != city


def test_the_rate_is_the_one_climate_trace_gives_a_site():
    """Climate TRACE's sites take ``compute_singapore_k(advanced_baseline=True)``."""
    assert set(ORDER) == set(WASTE_TYPES)
    mix = pd.DataFrame({name: MIX[name] for name in ORDER}, index=range(1970, 2051))
    ks, _ = compute_singapore_k(
        mix, WET["temperature"], WET["precipitation"], advanced_baseline=True
    )
    [k] = _ks(_request([_landfill(**WET)]))
    assert k == pytest.approx(ks.food.loc[2025], rel=1e-12)


def test_the_defaults_report_each_site_s_own_rate_and_the_run_uses_it():
    landfills = [_landfill(**WET), _landfill()]
    request = _request(landfills, prevention=0.8)
    defaults = run_advanced_dst_city_defaults(request)
    assert defaults["baseline"][0]["k"].iloc[0] > defaults["baseline"][1]["k"].iloc[0]
    fed_back = _request(
        [
            {
                **spec,
                "k_override": {
                    half: {int(y): float(k) for y, k in defaults[half][index]["k"].items()}
                    for half in ("baseline", "scenario")
                },
            }
            for index, spec in enumerate(landfills)
        ],
        prevention=0.8,
    )
    for half in ("baseline", "scenario"):
        for own, again in zip(_sites(request, half), _sites(fed_back, half)):
            pd.testing.assert_series_equal(own, again)


def test_a_typed_rate_still_wins():
    typed = {"k_override": {"baseline": _constant(0.09)}}
    [with_climate] = _sites(_request([_landfill(**WET, **typed)]))
    [without] = _sites(_request([_landfill(**typed)]))
    pd.testing.assert_series_equal(with_climate, without)


def test_other_landfills_can_have_a_climate_too():
    remainder = {"landfill_type": _both(0), "gas_capture_efficiency": _both(_constant(0.0))}
    plain = _ks(_request([_landfill()], other_landfills=remainder))
    warmed = _ks(_request([_landfill()], other_landfills={**remainder, **WET}))
    assert warmed[0] == plain[0]
    assert warmed[1] > plain[1]


@pytest.mark.parametrize(
    "climate",
    [
        {"precipitation": -1.0},
        {"precipitation": float("nan")},
        {"precipitation": float("inf")},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
    ],
)
def test_a_climate_that_is_not_a_number_is_refused(climate):
    with pytest.raises(ValidationError):
        _request([_landfill(**climate)])

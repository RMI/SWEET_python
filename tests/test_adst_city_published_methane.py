"""A city's landfill can be held to the methane a published run gives it.

WasteMAP opens a city that Climate TRACE models from the run's own numbers: the
tonnes the city sent each site, and what the city's waste emits at each site after
the satellite step. The advanced DST models the city again with its own parameters,
so its baseline would differ from the run. ``published_methane`` scales each site's
methane to the run, year by year, and scales the scenario by the same factors, as
Climate TRACE's satellite step scales a site. These tests pin that:

* the baseline's methane at each site, and so the city's total, is the run's;
* a scenario moves each site by as much as it moves the model there;
* every methane figure at the site moves together: the budget still adds up, other
  waste at the site and the committed emissions are scaled by the same factors;
* the first year of a site's waste, which this yearly model gives no methane, still
  gets the run's;
* without the field nothing changes, and a negative value is refused.
"""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from SWEET_python.advanced_dst_city import AdvancedDSTCityRequest, run_advanced_dst_city

YEARS = range(2000, 2051)
FRACTIONS = [0.5, 0.1, 0.05, 0.1, 0.05, 0.1, 0.02, 0.03, 0.0, 0.05]  # sums to 1.0
IMPLEMENT_YEAR = 2030
TOTAL_WASTE = 20_000.0
LANDFILL, OPEN_DUMP = 0, 2


def _constant(value):
    return {y: value for y in YEARS}


def _landfill(site_type, *, gas=0.0, scenario_gas=None, published=None, accepted=None):
    scenario_gas = gas if scenario_gas is None else scenario_gas
    spec = dict(
        landfill_type={"baseline": site_type, "scenario": site_type},
        landfill_open_close={"baseline": [2000, 2050], "scenario": [2000, 2050]},
        gas_capture_efficiency={
            "baseline": _constant(gas),
            "scenario": {y: (scenario_gas if y >= IMPLEMENT_YEAR else gas) for y in YEARS},
        },
    )
    if published is not None:
        spec["published_methane"] = published
    if accepted is not None:
        spec["accepted_waste_mass"] = {"baseline": accepted, "scenario": accepted}
    return spec


def _request(landfills) -> AdvancedDSTCityRequest:
    share = 1.0 / len(landfills)
    mass = _constant(TOTAL_WASTE)
    return AdvancedDSTCityRequest(
        city_name="Publishedville",
        precipitation=1200.0,
        temperature=20.0,
        implement_year=IMPLEMENT_YEAR,
        waste_mass={"baseline": mass, "scenario": mass},
        waste_fractions={"baseline": _constant(FRACTIONS), "scenario": _constant(FRACTIONS)},
        landfills=landfills,
        landfill_split_timeline={
            "baseline": _constant([share] * len(landfills)),
            "scenario": _constant([share] * len(landfills)),
        },
        country="USA",
    )


def _run(landfills, **kwargs):
    return run_advanced_dst_city(_request(landfills), with_site_emissions=True, **kwargs)


def _city_at(result, half, index) -> pd.Series:
    return result["site_emissions"][half][index].city["total"]


def _plain_sites():
    return [
        _landfill(LANDFILL, gas=0.0, scenario_gas=0.6),
        _landfill(OPEN_DUMP),
    ]


def _published_like(modelled: pd.Series, factor) -> dict:
    """The modelled series times *factor* (a number, or a function of the year)."""
    f = factor if callable(factor) else (lambda _year: factor)
    return {int(y): float(v) * f(int(y)) for y, v in modelled.items()}


@pytest.fixture(scope="module")
def plain():
    return _run(_plain_sites(), with_methane_budget=True, committed_before=2035)


def _published_sites(plain):
    """Site 0 runs 30% above the model, site 1 from 0.5x to 1.5x of it over the years."""
    first = _published_like(_city_at(plain, "baseline", 0), 1.3)
    second = _published_like(
        _city_at(plain, "baseline", 1), lambda y: 0.5 + (y - 2000) / 50
    )
    return [
        _landfill(LANDFILL, gas=0.0, scenario_gas=0.6, published=first),
        _landfill(OPEN_DUMP, published=second),
    ], (first, second)


@pytest.fixture(scope="module")
def held(plain):
    sites, published = _published_sites(plain)
    return _run(sites, with_methane_budget=True, committed_before=2035), published


# --------------------------------------------------------------------- the baseline


def test_the_baseline_is_the_published_methane_at_each_site(held):
    result, published = held
    for index, target in enumerate(published):
        city = _city_at(result, "baseline", index)
        expected = pd.Series(target).reindex(city.index)
        # The first year of waste emits nothing in this yearly model, nor here: the
        # published series is the model times a factor, so it is 0 there too.
        np.testing.assert_allclose(city.to_numpy(), expected.to_numpy(), rtol=1e-12, atol=1e-12)


def test_the_city_total_is_the_published_methane_summed(held):
    result, published = held
    total = result["baseline"]["total"]
    expected = sum(pd.Series(target) for target in published).reindex(total.index, fill_value=0.0)
    np.testing.assert_allclose(total.to_numpy(), expected.to_numpy(), rtol=1e-12, atol=1e-9)


# --------------------------------------------------------------------- the scenario


def test_a_scenario_moves_each_site_as_much_as_it_moves_the_model(plain, held):
    result, _published = held
    for index in (0, 1):
        model_base = _city_at(plain, "baseline", index)
        model_scen = _city_at(plain, "scenario", index)
        base = _city_at(result, "baseline", index)
        scen = _city_at(result, "scenario", index)
        live = model_base > 0
        np.testing.assert_allclose(
            (scen / base)[live].to_numpy(),
            (model_scen / model_base)[live].to_numpy(),
            rtol=1e-9,
        )
    # The capture the scenario adds at site 0 still cuts its methane.
    assert _city_at(result, "scenario", 0).loc[2040] < _city_at(result, "baseline", 0).loc[2040]


def test_before_the_change_the_scenario_is_the_baseline(held):
    result, _published = held
    before = result["baseline"].index < IMPLEMENT_YEAR
    np.testing.assert_allclose(
        result["scenario"]["total"][before].to_numpy(),
        result["baseline"]["total"][before].to_numpy(),
        rtol=1e-12,
    )


# ------------------------------------------------------- every figure moves together


@pytest.mark.parametrize("half", ["baseline", "scenario"])
def test_the_methane_budget_still_adds_up(held, half):
    result, _published = held
    budget = result["methane_budget"][half]
    parts = budget.captured + budget.oxidised + budget.emitted
    np.testing.assert_allclose(budget.generated, parts, rtol=0, atol=1e-9)
    np.testing.assert_allclose(budget.emitted + budget.diversion, budget.total, rtol=1e-12)


def test_the_budget_is_scaled_with_the_emissions(plain, held):
    """Capture and generation move by the site's factor too, not only what is emitted."""
    result, _published = held
    model = plain["methane_budget"]["baseline"]
    scaled = result["methane_budget"]["baseline"]
    # Site 0 is the only capturing site; 30% above the model.
    np.testing.assert_allclose(
        scaled.captured.loc[IMPLEMENT_YEAR:], model.captured.loc[IMPLEMENT_YEAR:] * 1.3, rtol=1e-9
    )


def test_committed_emissions_are_scaled_as_the_site_is(held):
    """Before the year, what is already buried is everything the sites emit."""
    result, _published = held
    committed = result["committed"]["baseline"]["total"]
    total = result["baseline"]["total"]
    before = committed.index < 2035
    np.testing.assert_allclose(committed[before].to_numpy(), total[before].to_numpy(), rtol=1e-12)
    assert (committed.loc[2036:] < total.loc[2036:]).all()


def test_other_waste_at_the_site_is_scaled_by_the_same_factor():
    """A site that takes twice the city's waste: the other half moves with the city's."""
    accepted = _constant(2 * TOTAL_WASTE)
    plain = _run([_landfill(LANDFILL, accepted=accepted)])
    published = _published_like(_city_at(plain, "baseline", 0), 1.25)
    held = _run([_landfill(LANDFILL, accepted=accepted, published=published)])

    model_other = plain["site_emissions"]["baseline"][0].other["total"]
    held_other = held["site_emissions"]["baseline"][0].other["total"]
    assert model_other.max() > 0
    np.testing.assert_allclose(held_other.to_numpy(), (model_other * 1.25).to_numpy(), rtol=1e-12)
    # The city's own total answers only for the city's waste.
    np.testing.assert_allclose(
        held["baseline"]["total"].to_numpy(),
        pd.Series(published).reindex(held["baseline"].index, fill_value=0.0).to_numpy(),
        rtol=1e-12,
        atol=1e-9,
    )


# ---------------------------------------------------------------- edges of the map


def test_the_first_year_of_waste_still_gets_the_published_methane():
    """A monthly model gives the first year's waste methane that year; this one does not."""
    plain = _run([_landfill(LANDFILL)])
    modelled = _city_at(plain, "baseline", 0)
    assert modelled.loc[2000] == 0 and modelled.loc[2001] > 0
    published = _published_like(modelled, 1.0)
    published[2000] = 0.1 * published[2001]

    held = _run([_landfill(LANDFILL, published=published)])
    city = _city_at(held, "baseline", 0)
    assert city.loc[2000] == pytest.approx(published[2000], rel=1e-12)
    np.testing.assert_allclose(city.loc[2001:].to_numpy(), modelled.loc[2001:].to_numpy(), rtol=1e-12)
    # Every waste type gets that year's methane in the next year's proportions.
    frame = held["site_emissions"]["baseline"][0].city
    shape = frame.drop(columns="total")
    np.testing.assert_allclose(
        (shape.loc[2000] / shape.loc[2000].sum()).to_numpy(),
        (shape.loc[2001] / shape.loc[2001].sum()).to_numpy(),
        rtol=1e-9,
    )


def test_a_site_the_run_gives_no_methane_has_none():
    held = _run([_landfill(LANDFILL, gas=0.0, scenario_gas=0.6, published=_constant(0.0))])
    assert (_city_at(held, "baseline", 0) == 0).all()
    assert (_city_at(held, "scenario", 0) == 0).all()


def test_a_year_missing_from_the_map_takes_the_latest_earlier_factor():
    plain = _run([_landfill(LANDFILL)])
    modelled = _city_at(plain, "baseline", 0)
    published = {y: v for y, v in _published_like(modelled, 2.0).items() if y <= 2040}

    held = _run([_landfill(LANDFILL, published=published)])
    city = _city_at(held, "baseline", 0)
    np.testing.assert_allclose(
        city.loc[2041:].to_numpy(), (modelled.loc[2041:] * 2.0).to_numpy(), rtol=1e-12
    )


def test_a_site_without_published_methane_keeps_its_model(plain):
    sites, _published = _published_sites(plain)
    sites[1].pop("published_methane")
    result = _run(sites)
    for half in ("baseline", "scenario"):
        pd.testing.assert_frame_equal(
            result["site_emissions"][half][1].city, plain["site_emissions"][half][1].city
        )


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_a_published_value_that_is_not_a_tonnage_is_refused(bad):
    with pytest.raises(ValidationError, match="published_methane"):
        _request([_landfill(LANDFILL, published={2020: bad})])

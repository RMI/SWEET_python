"""A site takes no more than its stated total; the city's excess goes to other landfills.

A site's ``accepted_waste_mass`` is what crosses its weighbridge, from every
source. Where the city's shares send it more than that, the site used to bury
the city's whole allocation anyway, so a chart drew the site's total under the
tonnage the model buried there. Now the site takes what its total has room for
and other landfills take the rest, which moves the city's emissions as burying
waste somewhere else should.

Pinned here: the cap and where its excess goes, that a year stating no total
caps nothing, that a request without other landfills keeps the old behaviour,
that each variant reads its own total, so a plan that diverts empties room
at a full site only after its excess is gone, and that waste a caller states
comes from elsewhere keeps its place when a plan sends the site more.
"""

import numpy as np
import pandas as pd
import pytest

from pydantic import ValidationError

from SWEET_python.advanced_dst_city import (
    AdvancedDSTCityRequest,
    run_advanced_dst_city,
)
from SWEET_python.constants import MODEL_START_YEAR
from SWEET_python.dst_common import MODEL_YEAR_MAX, NEVER_CLOSES

YEARS = range(MODEL_START_YEAR, MODEL_YEAR_MAX + 1)
FRACTIONS = [0.5, 0.1, 0.05, 0.1, 0.05, 0.1, 0.02, 0.03, 0.0, 0.05]
IMPLEMENT_YEAR = 2025
GENERATED = 100_000.0

LANDFILL, OPEN_DUMP = 0, 2
ALWAYS_OPEN = (MODEL_START_YEAR, NEVER_CLOSES)


def _constant(value):
    return {y: value for y in YEARS}


def _site(accepted=None, accepted_scenario=None, *, dates=ALWAYS_OPEN, other=None):
    spec = dict(
        landfill_type={"baseline": LANDFILL, "scenario": LANDFILL},
        landfill_open_close={"baseline": list(dates), "scenario": list(dates)},
        gas_capture_efficiency={"baseline": _constant(0.5), "scenario": _constant(0.5)},
    )
    if accepted is not None or accepted_scenario is not None:
        spec["accepted_waste_mass"] = {
            "baseline": accepted,
            "scenario": accepted_scenario if accepted_scenario is not None else accepted,
        }
    if other is not None:
        spec["other_waste_mass"] = {"baseline": other, "scenario": other}
    return spec


OTHER = dict(
    landfill_type={"baseline": OPEN_DUMP, "scenario": OPEN_DUMP},
    gas_capture_efficiency={"baseline": _constant(0.0), "scenario": _constant(0.0)},
)


def _request(sites, shares, *, other=True, scenario_compost=0.0):
    body = dict(
        city_name="Testville",
        precipitation=1200.0,
        temperature=20.0,
        implement_year=IMPLEMENT_YEAR,
        waste_mass={"baseline": _constant(GENERATED), "scenario": _constant(GENERATED)},
        waste_fractions={"baseline": _constant(FRACTIONS), "scenario": _constant(FRACTIONS)},
        diversion_fractions={
            "baseline": {"compost": _constant(0.0)},
            "scenario": {"compost": _constant(scenario_compost)},
        },
        landfills=sites,
        landfill_split_timeline={
            "baseline": _constant(list(shares)),
            "scenario": _constant(list(shares)),
        },
        country="USA",
    )
    if other:
        body["other_landfills"] = OTHER
    return AdvancedDSTCityRequest(**body)


def _run(request, **options):
    return run_advanced_dst_city(request, with_mass_flow=True, **options)


def _flow(result, variant="baseline"):
    return result["mass_flow"][variant]


def _landfilled(flow):
    return flow["landfilled"].sum(axis=1)


def test_a_site_takes_only_its_total_and_other_landfills_take_the_rest():
    result = _run(_request([_site(_constant(30_000.0))], [1.0]))
    flow = _flow(result)
    landfilled = _landfilled(flow)
    assert landfilled.loc[2020] == pytest.approx(GENERATED)

    received = flow["sites_received"]
    np.testing.assert_allclose(received[0], 30_000.0, rtol=1e-12)
    np.testing.assert_allclose(received[-1], landfilled - 30_000.0, rtol=1e-12)
    np.testing.assert_allclose(flow["sites_overflow"][0], landfilled - 30_000.0, rtol=1e-12)
    np.testing.assert_allclose(flow["sites_other"][0], 0.0, atol=1e-9)
    # Nothing is lost: the sites still receive everything the city landfills.
    np.testing.assert_allclose(sum(received), landfilled, rtol=1e-12)


def test_the_excess_moves_the_city_s_emissions():
    capped = _run(_request([_site(_constant(30_000.0))], [1.0]))["baseline"]["total"]
    uncapped = _run(_request([_site()], [1.0]))["baseline"]["total"]
    # Other landfills are an open dump capturing nothing, so moving 70% of
    # the waste there from a site capturing half its gas raises the total.
    assert capped.loc[2040] > uncapped.loc[2040] * 1.2


def test_the_cap_is_the_same_run_as_stating_the_shares_it_leaves():
    """Capping is a change of shares, so it equals the shares stated outright."""
    capped = _run(_request([_site(_constant(30_000.0))], [1.0]))
    stated = _run(_request([_site()], [0.3]))
    pd.testing.assert_frame_equal(capped["baseline"], stated["baseline"], rtol=1e-12)
    pd.testing.assert_frame_equal(capped["scenario"], stated["scenario"], rtol=1e-12)


def test_a_total_above_the_allocation_caps_nothing():
    flow = _flow(_run(_request([_site(_constant(150_000.0))], [1.0])))
    np.testing.assert_allclose(flow["sites_received"][0], _landfilled(flow), rtol=1e-12)
    np.testing.assert_allclose(flow["sites_overflow"][0], 0.0, atol=1e-9)
    np.testing.assert_allclose(flow["sites_other"][0], 150_000.0 - _landfilled(flow), rtol=1e-9)


def test_a_year_stating_no_total_caps_nothing():
    accepted = {y: (30_000.0 if y <= 2010 else None) for y in YEARS}
    flow = _flow(_run(_request([_site(accepted)], [1.0])))
    received, landfilled = flow["sites_received"][0], _landfilled(flow)
    assert received.loc[2010] == pytest.approx(30_000.0)
    assert received.loc[2011] == pytest.approx(landfilled.loc[2011])
    assert flow["sites_overflow"][0].loc[2011:].eq(0.0).all()
    assert flow["sites_other"][0].loc[2011:].eq(0.0).all()


def test_without_other_landfills_the_site_takes_the_city_s_whole_share():
    """Nowhere else to send it, so the old behaviour: the city's total is unmoved."""
    capped = _run(_request([_site(_constant(30_000.0))], [1.0], other=False))
    uncapped = _run(_request([_site()], [1.0], other=False))
    pd.testing.assert_frame_equal(capped["baseline"], uncapped["baseline"])
    np.testing.assert_allclose(
        _flow(capped)["sites_received"][0], _landfilled(_flow(capped)), rtol=1e-12
    )


def test_a_closed_year_sends_nothing_over():
    flow = _flow(_run(_request([_site(_constant(30_000.0), dates=(2000, 2030))], [1.0])))
    assert flow["sites_received"][0].loc[1999] == 0.0
    assert flow["sites_overflow"][0].loc[1999] == 0.0
    assert flow["sites_other"][0].loc[2031:].eq(0.0).all()


def test_a_full_site_stays_full_when_the_plan_diverts():
    """A plan composting a fifth of a 100,000 t city still overfills a 30,000 t site."""
    result = _run(_request([_site(_constant(30_000.0))], [1.0], scenario_compost=0.2))
    flow = _flow(result, "scenario")
    after = flow["sites_received"][0].loc[IMPLEMENT_YEAR:]
    np.testing.assert_allclose(after, 30_000.0, rtol=1e-12)
    # What the plan diverts comes out of the excess, not out of the site.
    overflow = flow["sites_overflow"][0]
    landfilled = _landfilled(flow)
    np.testing.assert_allclose(
        overflow.loc[IMPLEMENT_YEAR:], (landfilled - 30_000.0).loc[IMPLEMENT_YEAR:], rtol=1e-12
    )
    assert overflow.loc[IMPLEMENT_YEAR] < _flow(result)["sites_overflow"][0].loc[IMPLEMENT_YEAR]


def test_each_variant_reads_its_own_total():
    """A plan that diverts and states the total moved by it keeps its neighbours.

    150,000 t at a site the city sends 100,000 t: 50,000 t is someone else's. A
    plan composting a fifth sends the site 80,000 t, and a caller holding other
    cities fixed states 130,000 t for it, as WasteMAP does.
    """
    moved = {y: (130_000.0 if y >= IMPLEMENT_YEAR else 150_000.0) for y in YEARS}
    result = _run(
        _request([_site(_constant(150_000.0), moved)], [1.0], scenario_compost=0.2)
    )
    baseline, scenario = _flow(result), _flow(result, "scenario")
    np.testing.assert_allclose(baseline["sites_other"][0], 50_000.0, rtol=1e-9)
    landfilled = _landfilled(scenario)
    np.testing.assert_allclose(
        scenario["sites_other"][0].loc[IMPLEMENT_YEAR:],
        (130_000.0 - landfilled).loc[IMPLEMENT_YEAR:],
        rtol=1e-9,
    )
    np.testing.assert_allclose(scenario["sites_overflow"][0], 0.0, atol=1e-9)


def test_a_plan_sending_more_than_the_total_overflows():
    accepted = _constant(120_000.0)
    request = _request([_site(accepted)], [1.0])
    # The plan raises the city's waste by a quarter; the site's total stays.
    request.waste_mass.scenario = {
        y: (GENERATED * 1.25 if y >= IMPLEMENT_YEAR else GENERATED) for y in YEARS
    }
    scenario = _flow(_run(request), "scenario")
    after = slice(IMPLEMENT_YEAR, None)
    np.testing.assert_allclose(scenario["sites_received"][0].loc[after], 120_000.0, rtol=1e-9)
    np.testing.assert_allclose(scenario["sites_other"][0].loc[after], 0.0, atol=1e-9)
    np.testing.assert_allclose(scenario["sites_overflow"][0].loc[after], 5_000.0, rtol=1e-9)
    assert scenario["sites_other"][0].loc[2000] == pytest.approx(20_000.0)


def test_a_total_only_the_plan_states_takes_effect_from_the_implement_year():
    accepted = {y: None for y in YEARS}
    planned = {y: 120_000.0 for y in YEARS}
    scenario = _flow(_run(_request([_site(accepted, planned)], [1.0])), "scenario")
    assert scenario["sites_other"][0].loc[2040] == pytest.approx(20_000.0)
    assert scenario["sites_other"][0].loc[2000] == 0.0


def test_other_landfills_say_the_excess_is_over_a_site_total():
    result = _run(
        _request([_site(_constant(30_000.0))], [1.0]),
        with_other_landfills_reasons=True,
        with_site_emissions=True,
    )
    for variant in ("baseline", "scenario"):
        share = result["other_landfills"][variant]["share"]
        np.testing.assert_allclose(share["over_site_total"].loc[2020], 0.7, rtol=1e-12)
        np.testing.assert_allclose(share["named"].loc[2020], 0.3, rtol=1e-12)
        np.testing.assert_allclose(share.sum(axis=1), 1.0, atol=1e-12)
        own = result["site_emissions"][variant][-1].city["total"]
        by_reason = result["other_landfills"][variant]["emissions"]
        np.testing.assert_allclose(
            by_reason.sum(axis=1).reindex(own.index), own, rtol=1e-9, atol=1e-9
        )


def _raised(request):
    """``request`` once a plan raises the city's waste by a quarter."""
    request.waste_mass.scenario = {
        y: (GENERATED * 1.25 if y >= IMPLEMENT_YEAR else GENERATED) for y in YEARS
    }
    return request


def test_stated_other_waste_keeps_its_place_when_the_plan_sends_more():
    """150,000 t at a site, 50,000 t of it from other cities, held there.

    The city's 100,000 t fills the rest. A plan sending 125,000 t finds room
    for 100,000 t: the other 25,000 t go on, and the neighbours keep theirs.
    Unstated, the city's extra would take 25,000 t of the neighbours' room.
    """
    held = _flow(
        _run(_raised(_request([_site(_constant(150_000.0), other=_constant(50_000.0))], [1.0]))),
        "scenario",
    )
    after = slice(IMPLEMENT_YEAR, None)
    np.testing.assert_allclose(held["sites_other"][0].loc[after], 50_000.0, rtol=1e-12)
    np.testing.assert_allclose(held["sites_received"][0].loc[after], 100_000.0, rtol=1e-12)
    np.testing.assert_allclose(held["sites_overflow"][0].loc[after], 25_000.0, rtol=1e-9)

    unstated = _flow(_run(_raised(_request([_site(_constant(150_000.0))], [1.0]))), "scenario")
    np.testing.assert_allclose(unstated["sites_other"][0].loc[after], 25_000.0, rtol=1e-9)
    np.testing.assert_allclose(unstated["sites_received"][0].loc[after], 125_000.0, rtol=1e-12)


def test_stated_other_waste_changes_nothing_where_it_is_the_difference():
    """Stating what the total exceeds the allocation by is the same run."""
    stated = _run(
        _request([_site(_constant(150_000.0), other=_constant(50_000.0))], [1.0]),
        with_site_emissions=True,
    )
    unstated = _run(_request([_site(_constant(150_000.0))], [1.0]), with_site_emissions=True)
    for variant in ("baseline", "scenario"):
        pd.testing.assert_frame_equal(stated[variant], unstated[variant])
        pd.testing.assert_frame_equal(
            stated["site_emissions"][variant][0].other,
            unstated["site_emissions"][variant][0].other,
        )


def test_a_plan_that_diverts_keeps_stated_other_waste():
    """As WasteMAP sends it: the total moved by the plan, other cities held."""
    moved = {y: (130_000.0 if y >= IMPLEMENT_YEAR else 150_000.0) for y in YEARS}
    scenario = _flow(
        _run(
            _request(
                [_site(_constant(150_000.0), moved, other=_constant(50_000.0))],
                [1.0],
                scenario_compost=0.2,
            )
        ),
        "scenario",
    )
    after = slice(IMPLEMENT_YEAR, None)
    np.testing.assert_allclose(scenario["sites_other"][0].loc[after], 50_000.0, rtol=1e-12)
    np.testing.assert_allclose(scenario["sites_overflow"][0], 0.0, atol=1e-9)
    np.testing.assert_allclose(
        scenario["sites_received"][0].loc[after], _landfilled(scenario).loc[after], rtol=1e-12
    )


def test_a_null_year_of_other_waste_falls_back_to_the_difference():
    other = {y: (50_000.0 if y < IMPLEMENT_YEAR else None) for y in YEARS}
    scenario = _flow(
        _run(_raised(_request([_site(_constant(150_000.0), other=other)], [1.0]))), "scenario"
    )
    assert scenario["sites_other"][0].loc[IMPLEMENT_YEAR] == pytest.approx(25_000.0)
    assert scenario["sites_overflow"][0].loc[IMPLEMENT_YEAR] == pytest.approx(0.0, abs=1e-9)


def test_other_waste_above_the_total_leaves_the_city_no_room():
    flow = _flow(
        _run(_request([_site(_constant(150_000.0), other=_constant(200_000.0))], [1.0]))
    )
    np.testing.assert_allclose(flow["sites_other"][0], 150_000.0, rtol=1e-12)
    np.testing.assert_allclose(flow["sites_received"][0], 0.0, atol=1e-9)
    np.testing.assert_allclose(flow["sites_overflow"][0], _landfilled(flow), rtol=1e-12)


def test_other_waste_needs_a_total():
    with pytest.raises(ValidationError, match="other_waste_mass is part of accepted_waste_mass"):
        _request([_site(other=_constant(50_000.0))], [1.0])


def test_other_landfills_take_no_other_waste():
    body = dict(OTHER, other_waste_mass={"baseline": _constant(1.0), "scenario": _constant(1.0)})
    with pytest.raises(ValidationError, match="other_landfills take no other_waste_mass"):
        AdvancedDSTCityRequest(
            **{
                **_request([_site()], [1.0], other=False).model_dump(),
                "other_landfills": body,
            }
        )


@pytest.mark.parametrize(
    "site",
    [
        _site({**_constant(30_000.0), 2030: -1.0}),
        _site(_constant(30_000.0), {**_constant(30_000.0), 2030: -1.0}),
        _site(_constant(30_000.0), other={**_constant(1_000.0), 2030: -1.0}),
        _site({**_constant(30_000.0), 2030: float("inf")}),
    ],
    ids=["total", "plan's total", "other waste", "infinite total"],
)
def test_a_negative_or_infinite_tonnage_is_refused(site):
    # A negative total would leave the city no room and send its whole share
    # on to other landfills: a site the caller did not describe.
    with pytest.raises(ValidationError, match="for 2030 is .*; it must be 0 or more"):
        _request([site], [1.0])


def test_a_null_year_and_a_zero_total_are_allowed():
    site = _site({**_constant(30_000.0), 2030: None, 2031: 0.0})
    flow = _flow(_run(_request([site], [1.0])))
    assert flow["sites_received"][0].loc[2031] == 0.0

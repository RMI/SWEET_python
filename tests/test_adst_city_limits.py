"""``run_advanced_dst_city_limits`` bounds both variants the model runs.

The bounds exist so a caller enforcing them cannot build a request the model
refuses on mass balance. That promise is only kept if the bounds are computed
from the same inputs the model uses — and the model runs *two* variants,
enforcing ``over_diversion`` on each, with the scenario's composition, tonnage,
prevention and diversion all taking effect from ``implement_year``. Bounds taken
from the baseline alone leave every scenario year unbounded, which is what these
tests pin.
"""

import pandas as pd
import pytest

from SWEET_python import dst_common as common
from SWEET_python.advanced_dst_city import (
    DIVERSION_PATHWAYS,
    AdvancedDSTCityRequest,
    run_advanced_dst_city,
    run_advanced_dst_city_limits,
)
from SWEET_python.city_params import CustomError

YEARS = range(2000, 2051)
IMPLEMENT_YEAR = 2025
TOTAL_TONS = 100_000.0

# food 20, plastic 50, metal 30
FOOD_PLASTIC_METAL = [0.2, 0.0, 0.0, 0.0, 0.0, 0.5, 0.3, 0.0, 0.0, 0.0]
# the same city with most of its food gone
LEAN_ON_FOOD = [0.05, 0.0, 0.0, 0.0, 0.0, 0.65, 0.30, 0.0, 0.0, 0.0]
NO_ORGANICS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.4, 0.0, 0.0, 0.0]


def _landfill():
    return dict(
        landfill_type={"baseline": 2, "scenario": 2},
        landfill_open_close={
            "baseline": [2000, common.NEVER_CLOSES],
            "scenario": [2000, common.NEVER_CLOSES],
        },
        gas_capture_efficiency={
            "baseline": {y: 0.0 for y in YEARS},
            "scenario": {y: 0.0 for y in YEARS},
        },
    )


def _request(baseline_fractions=None, scenario_fractions=None,
             baseline_diversion=None, scenario_diversion=None,
             prevention=None, tons=None):
    """``prevention`` and ``tons`` map a year to a value, and like the ADST
    send one series on both halves."""
    baseline_fractions = baseline_fractions or FOOD_PLASTIC_METAL
    tons = tons or (lambda year: TOTAL_TONS)
    payload = dict(
        city_name="Limitsville",
        country="USA",
        precipitation=1200.0,
        temperature=20.0,
        implement_year=IMPLEMENT_YEAR,
        waste_mass={
            "baseline": {y: tons(y) for y in YEARS},
            "scenario": {y: tons(y) for y in YEARS},
        },
        waste_fractions={
            "baseline": {y: baseline_fractions for y in YEARS},
            "scenario": {y: (scenario_fractions or baseline_fractions) for y in YEARS},
        },
        landfills=[_landfill()],
        landfill_split_timeline={
            "baseline": {y: [1.0] for y in YEARS},
            "scenario": {y: [1.0] for y in YEARS},
        },
    )
    if baseline_diversion or scenario_diversion:
        payload["diversion_fractions"] = {
            "baseline": {
                p: {y: v for y in YEARS} for p, v in (baseline_diversion or {}).items()
            },
            "scenario": {
                p: {y: v for y in YEARS}
                for p, v in (scenario_diversion or baseline_diversion or {}).items()
            },
        }
    if prevention:
        series = {y: prevention(y) for y in YEARS}
        payload["food_waste_prevention"] = {"baseline": series, "scenario": series}
    return AdvancedDSTCityRequest(**payload)


# --------------------------------------------------------------------------- #
# Shape
# --------------------------------------------------------------------------- #
def test_bounds_are_reported_per_variant():
    limits = run_advanced_dst_city_limits(_request(baseline_diversion={"compost": 0.1}))

    assert set(limits) == {"baseline", "scenario"}
    for variant in ("baseline", "scenario"):
        assert set(limits[variant]) == {
            "component_use",
            "limiting_component",
            "max_diversion",
            "max_food_waste_prevention",
            "starved_pathways",
        }


def test_the_variants_agree_when_the_request_states_no_scenario_of_its_own():
    limits = run_advanced_dst_city_limits(_request(baseline_diversion={"compost": 0.1}))

    for key in ("component_use", "max_diversion"):
        pd.testing.assert_frame_equal(limits["baseline"][key], limits["scenario"][key])


# --------------------------------------------------------------------------- #
# The scenario is bounded on its own inputs
# --------------------------------------------------------------------------- #
def test_a_scenario_composition_moves_the_scenario_bounds_only():
    """Baseline is 20% food; the scenario drops it to 5%.

    Organics are food alone here, so compost can take 20% of the baseline stream
    and 5% of the scenario's. Reporting the baseline's 20% for the scenario years
    is what let a caller build a request the model then refused.
    """
    limits = run_advanced_dst_city_limits(
        _request(baseline_fractions=FOOD_PLASTIC_METAL, scenario_fractions=LEAN_ON_FOOD)
    )

    baseline = limits["baseline"]["max_diversion"]
    scenario = limits["scenario"]["max_diversion"]

    assert float(baseline.loc[2030, "compost"]) == pytest.approx(0.2)
    assert float(scenario.loc[2030, "compost"]) == pytest.approx(0.05)


def test_the_scenario_bounds_track_baseline_before_the_implement_year():
    """Scenario inputs take effect at `implement_year`, and so do its bounds."""
    limits = run_advanced_dst_city_limits(
        _request(baseline_fractions=FOOD_PLASTIC_METAL, scenario_fractions=LEAN_ON_FOOD)
    )
    scenario = limits["scenario"]["max_diversion"]

    assert float(scenario.loc[IMPLEMENT_YEAR - 1, "compost"]) == pytest.approx(0.2)
    assert float(scenario.loc[IMPLEMENT_YEAR, "compost"]) == pytest.approx(0.05)


def test_a_scenario_only_diversion_is_bounded_too():
    """The pathway the caller is actually editing lives in the scenario half."""
    limits = run_advanced_dst_city_limits(
        _request(
            baseline_diversion={"compost": 0.04},
            scenario_diversion={"compost": 0.04, "recycling": 0.5},
        )
    )
    baseline = limits["baseline"]["component_use"]
    scenario = limits["scenario"]["component_use"]

    # Recycling only exists in the scenario, so only its rows claim recyclables.
    assert float(baseline.loc[2030, "plastic"]) == pytest.approx(0.0)
    assert float(scenario.loc[2030, "plastic"]) > 0.0


def test_a_request_the_model_refuses_is_visible_in_the_scenario_bounds():
    """The parity promise, on the half that used to be unbounded.

    The scenario composts 15% of a stream whose scenario food share is 5%, which
    `run_advanced_dst_city` refuses. Before the bounds were per variant they
    described the baseline's roomier 20% food and reported this as fine.
    """
    request = _request(
        baseline_fractions=FOOD_PLASTIC_METAL,
        scenario_fractions=LEAN_ON_FOOD,
        baseline_diversion={"compost": 0.04},
        scenario_diversion={"compost": 0.15},
    )

    limits = run_advanced_dst_city_limits(request)
    assert float(limits["baseline"]["component_use"].max(axis=1).loc[2030]) <= 1.0
    assert float(limits["scenario"]["component_use"].max(axis=1).loc[2030]) > 1.0

    with pytest.raises(CustomError) as excinfo:
        run_advanced_dst_city(request)
    assert excinfo.value.code == "over_diversion"
    # Only the scenario overreaches, and the message still does not say
    # "scenario": the ADST sends one series on both halves, so a variant name
    # there would only ever read "baseline", whatever the user changed.
    assert excinfo.value.message == (
        "More food would be sent to diversion in 2025 than the city generates."
    )


# --------------------------------------------------------------------------- #
# The refusal names the waste type as the ADST's legend does
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "fractions, name",
    [
        # Paper is the only recyclable, 30% of the stream, against recycling 35%.
        ([0.7, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "paper and cardboard"),
        # Likewise "other", which needs "waste" to be a noun.
        ([0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3], "other waste"),
    ],
)
def test_over_diversion_names_the_waste_type_in_words(fractions, name):
    """The message reaches the ADST's user verbatim, after "Could not run the
    model: ". It used to read "baseline: the diversion pathways are sent more
    other in 2010 ...", with SWEET's internal key for the waste type."""
    with pytest.raises(CustomError) as excinfo:
        run_advanced_dst_city(
            _request(baseline_fractions=fractions, baseline_diversion={"recycling": 0.35})
        )
    assert excinfo.value.code == "over_diversion"
    assert excinfo.value.message == (
        f"More {name} would be sent to diversion in 2000 than the city generates."
    )


def _over_diversion_message(request) -> str:
    with pytest.raises(CustomError) as excinfo:
        run_advanced_dst_city(request)
    assert excinfo.value.code == "over_diversion"
    return excinfo.value.message


def test_the_refusal_names_the_first_year_that_overruns():
    """Not the year of the largest shortfall, which for a growing city is 2050
    whatever the user changed. Compost takes all of the food from 2030."""
    message = _over_diversion_message(
        _request(
            baseline_diversion={"compost": 0.1},
            scenario_diversion={"compost": 0.25},
            tons=lambda year: TOTAL_TONS * (1.0 + 0.02 * (year - 2000)),
        ).model_copy(update={"implement_year": 2030})
    )
    assert message == (
        "More food would be sent to diversion in 2030 than the city generates."
    )


# --------------------------------------------------------------------------- #
# Food waste prevention that leaves the diversions too little food
# --------------------------------------------------------------------------- #
def _prevent_from_2030(share):
    return lambda year: share if year >= 2030 else 0.0


def test_prevention_that_starves_composting_says_to_divert_less():
    """Composting at its maximum (all of the food, 20% of the stream), then a
    quarter of the food prevented from 2030. The 20% now asks 19,000 t of the
    15,000 t of food left. The user's way out is to lower composting first."""
    message = _over_diversion_message(
        _request(baseline_diversion={"compost": 0.2}, prevention=_prevent_from_2030(0.25))
    )
    assert message == (
        "More food would be sent to diversion in 2030 than the city generates "
        "after food waste prevention. To prevent this much food waste, divert "
        "less to composting."
    )


def test_prevention_names_every_diversion_taking_the_food():
    message = _over_diversion_message(
        _request(
            baseline_diversion={"compost": 0.1, "anaerobic": 0.1, "recycling": 0.5},
            prevention=_prevent_from_2030(0.25),
        )
    )
    assert message.endswith(
        "To prevent this much food waste, divert less to composting or anaerobic digestion."
    )


def test_prevention_is_not_blamed_for_diversions_that_never_fitted():
    """Composting 30% of a stream that is 20% food fails with or without
    prevention, so the message is the plain one, prevention or not."""
    message = _over_diversion_message(
        _request(baseline_diversion={"compost": 0.3}, prevention=lambda year: 0.1)
    )
    assert message == (
        "More food would be sent to diversion in 2000 than the city generates."
    )


def test_prevention_below_the_cap_still_runs():
    """Composting 15% of a 20%-food stream leaves room to prevent a quarter of
    the food: 15,000 t of food, 14,250 t composted."""
    run_advanced_dst_city(
        _request(baseline_diversion={"compost": 0.15}, prevention=_prevent_from_2030(0.25))
    )


def test_every_waste_component_has_a_name():
    """The guard can name any component, so a new one without a name would turn
    the over-diversion refusal into a KeyError."""
    assert set(common.WASTE_COMPONENT_NAMES) == set(common.WASTE_COMPONENTS)


# --------------------------------------------------------------------------- #
# An empty pool is infeasible, not free
# --------------------------------------------------------------------------- #
def test_a_pathway_with_no_material_is_named_rather_than_read_as_zero():
    """`component_use` cannot express this case, so it is reported beside it.

    With no organics at all, compost's denominator is zero and its claim is
    0/0 — which `_component_use` reads as zero, so the row looks comfortably
    under 1. A caller reading only `component_use` would call this request fine,
    when in fact the pathway can process none of the stream: `_diverted_masses`
    splits its mass by 0/0 and diverts nothing at all.
    """
    request = _request(baseline_fractions=NO_ORGANICS, baseline_diversion={"compost": 0.15})
    limits = run_advanced_dst_city_limits(request)

    assert float(limits["baseline"]["component_use"].max(axis=1).loc[2030]) == pytest.approx(0.0)
    assert bool(limits["baseline"]["starved_pathways"].loc[2030, "compost"]) is True
    # And the headroom is nil, so a caller enforcing `max_diversion` never
    # arrives here in the first place.
    assert float(limits["baseline"]["max_diversion"].loc[2030, "compost"]) == pytest.approx(0.0)


def test_a_pathway_with_material_is_not_flagged():
    limits = run_advanced_dst_city_limits(
        _request(baseline_diversion={"compost": 0.1, "recycling": 0.2})
    )
    starved = limits["baseline"]["starved_pathways"]

    assert set(starved.columns) == set(DIVERSION_PATHWAYS)
    assert not bool(starved.loc[2030].any())


def test_an_unrequested_pathway_is_not_starved():
    """Starvation is about a demand that cannot be met, not an empty pool."""
    limits = run_advanced_dst_city_limits(
        _request(baseline_fractions=NO_ORGANICS, baseline_diversion={"recycling": 0.2})
    )
    # Compost draws on nothing, but nothing is asked of it either.
    assert not bool(limits["baseline"]["starved_pathways"].loc[2030, "compost"])


def test_the_model_refuses_the_starved_request_the_bounds_flag():
    """`starved_pathways` and `diversion_without_material` are one boundary.

    The mask exists so a caller can see, before it runs anything, the request
    the model will refuse — the same reason the diversion bounds and
    `over_diversion` are measured on one basis.
    """
    request = _request(baseline_fractions=NO_ORGANICS, baseline_diversion={"compost": 0.15})

    assert bool(run_advanced_dst_city_limits(request)["baseline"]["starved_pathways"].loc[2030, "compost"])

    with pytest.raises(CustomError) as excinfo:
        run_advanced_dst_city(request)
    assert excinfo.value.code == "diversion_without_material"
    assert "compost" in excinfo.value.message

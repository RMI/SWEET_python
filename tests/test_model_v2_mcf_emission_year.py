"""MCF applies by the year the methane is made, not the year the waste was buried.

Decision ``mcf-by-emission-year``. A dump upgraded to a landfill compacts and
covers the waste already in it, so from the upgrade year all of that waste
decays at the landfill's MCF. The annual engine used to index MCF by deposit
year, which kept decades of legacy waste at the dump's 0.6: in WasteMAP's
advanced DST, Bishkek's site upgraded in 2027 came out 10% *below* its dump
baseline that year (the landfill's cover oxidation acting on all the gas, its MCF
on none of the old waste) and only +21% over 2026-2050.
"""

import pandas as pd
import pytest

from SWEET_python.advanced_dst_city import AdvancedDSTCityRequest, run_advanced_dst_city
from SWEET_python.city_params import City
from SWEET_python.class_defs import Variant
from SWEET_python.dst_common import OX_NOCAP
from SWEET_python.mcf import (
    MCF_MANAGED_ANAEROBIC,
    MCF_UNCATEGORISED,
    MCF_UNMANAGED_DEEP,
    MCF_UNMANAGED_SHALLOW,
)
from SWEET_python.model_v2 import SWEET

COMPONENTS = ["food", "green", "wood", "paper_cardboard", "textiles"]


def _run(open_date, close_date, mcf, monthly=False):
    """One landfill with a given MCF (scalar or series), by year.

    ``monthly`` runs the monthly engine (Climate TRACE's) and sums its months.
    """
    years = pd.Index(range(open_date, 2051))
    if not isinstance(mcf, pd.Series):
        mcf = pd.Series(mcf, index=years)
    waste = pd.DataFrame(0.0, index=years, columns=COMPONENTS)
    waste.loc[open_date:close_date, :] = 1000.0
    model = SWEET(
        city_instance_attrs={"components": COMPONENTS},
        city_params_dict={
            "year_of_data_pop": 2025,
            "growth_rate_historic": 1.0,
            "growth_rate_future": 1.0,
        },
        landfill_instance_attrs={
            "open_date": open_date,
            "close_date": close_date,
            "ks": {c: pd.Series(0.2, index=years) for c in COMPONENTS},
            "waste_mass_df": waste,
            "mcf": mcf,
            "gas_capture_efficiency": pd.Series(0.0, index=years),
            "oxidation_factor": pd.Series(0.1, index=years),
            "flaring": pd.Series(0.98, index=years),
        },
    )
    if monthly:
        _, emissions, _, _ = model.estimate_emissions_monthly()
        return emissions["total"].groupby(emissions.index.year).sum()
    _, emissions, _, _ = model.estimate_emissions2()
    return emissions["total"]


def _step(open_date, before, after, year):
    series = pd.Series(before, index=pd.Index(range(open_date, 2051)))
    series.loc[year:] = after
    return series


def test_an_upgrade_reaches_waste_buried_before_it():
    """A site that took its last waste in 2011 and is upgraded in 2025 still
    emits at the new MCF from 2025: there is no newer waste for it to act on."""
    dump = _run(1990, 2011, MCF_UNCATEGORISED)
    upgraded = _run(1990, 2011, _step(1990, MCF_UNCATEGORISED, MCF_MANAGED_ANAEROBIC, 2025))

    assert upgraded.loc[2024] == pytest.approx(dump.loc[2024])
    assert dump.loc[2030] > 0
    assert upgraded.loc[2030] == pytest.approx(
        dump.loc[2030] * MCF_MANAGED_ANAEROBIC / MCF_UNCATEGORISED
    )


def test_mcf_is_keyed_on_emission_year():
    """Each year matches a run held at that year's MCF throughout."""
    stepped = _run(1990, 2050, _step(1990, MCF_UNCATEGORISED, MCF_MANAGED_ANAEROBIC, 2025))
    low = _run(1990, 2050, MCF_UNCATEGORISED)
    high = _run(1990, 2050, MCF_MANAGED_ANAEROBIC)

    assert stepped.loc[2024] == pytest.approx(low.loc[2024])
    assert stepped.loc[2025] == pytest.approx(high.loc[2025])
    assert stepped.loc[2040] == pytest.approx(high.loc[2040])


@pytest.mark.parametrize("monthly", [False, True], ids=["annual", "monthly"])
def test_both_engines_read_mcf_the_same_way(monthly):
    """The annual engine now reads MCF as the monthly one always has. In each, a
    year at or after the step matches the run held at the new MCF, and the step
    scales the whole site by the ratio of the two MCFs."""
    stepped = _run(1990, 2050, _step(1990, MCF_UNCATEGORISED, MCF_MANAGED_ANAEROBIC, 2025), monthly)
    low = _run(1990, 2050, MCF_UNCATEGORISED, monthly)
    high = _run(1990, 2050, MCF_MANAGED_ANAEROBIC, monthly)

    assert stepped.loc[2024] == pytest.approx(low.loc[2024])
    for year in (2025, 2030, 2050):
        assert stepped.loc[year] == pytest.approx(high.loc[year])
        assert stepped.loc[year] == pytest.approx(
            low.loc[year] * MCF_MANAGED_ANAEROBIC / MCF_UNCATEGORISED
        )


def test_a_constant_mcf_is_unchanged():
    """Every path that holds a site's MCF constant gets the same numbers as before.
    Same inputs, and the same pinned value, as the oxidation guard in
    ``test_model_v2_oxidation_emission_year``."""
    assert _run(1990, 2050, 1.0).loc[1991] == pytest.approx(107657.55599791845)


# --------------------------------------------------------------------------- #
# Through the advanced DST
# --------------------------------------------------------------------------- #
YEARS = range(2000, 2051)
FRACTIONS = [0.5, 0.1, 0.05, 0.1, 0.05, 0.1, 0.02, 0.03, 0.0, 0.05]  # sums to 1.0
IMPLEMENT_YEAR = 2025
LANDFILL, OPEN_DUMP = 0, 2


def _constant(value):
    return {y: value for y in YEARS}


def _request(scenario_type=LANDFILL, depth=None) -> AdvancedDSTCityRequest:
    """One open dump, no capture, changed in the scenario from IMPLEMENT_YEAR."""
    site = dict(
        landfill_type={"baseline": OPEN_DUMP, "scenario": scenario_type},
        landfill_open_close={"baseline": [2000, 2050], "scenario": [2000, 2050]},
        gas_capture_efficiency={"baseline": _constant(0.0), "scenario": _constant(0.0)},
    )
    if depth is not None:
        site["depth"] = depth
    return AdvancedDSTCityRequest(
        city_name="Upgradeville",
        precipitation=1200.0,
        temperature=20.0,
        implement_year=IMPLEMENT_YEAR,
        waste_mass={"baseline": _constant(20_000.0), "scenario": _constant(20_000.0)},
        waste_fractions={"baseline": _constant(FRACTIONS), "scenario": _constant(FRACTIONS)},
        landfills=[site],
        landfill_split_timeline={"baseline": _constant([1.0]), "scenario": _constant([1.0])},
        country="USA",
    )


def _site_halves(request):
    """The site's baseline and scenario totals. The city has one site and diverts
    nothing, so its total is the site's (this branch's ``run_advanced_dst_city``
    has no per-site output)."""
    result = run_advanced_dst_city(request)
    return result["baseline"]["total"], result["scenario"]["total"]


def test_a_dump_upgraded_to_a_landfill_upgrades_the_waste_in_it():
    """From the upgrade year the whole site runs at the landfill's MCF and cover
    oxidation, so it emits 1.0 / 0.6 x (1 - 0.1) = 1.5 times the dump, at once."""
    dump, upgraded = _site_halves(_request())

    expected = (
        MCF_MANAGED_ANAEROBIC * (1 - OX_NOCAP["landfill"])
        / (MCF_UNCATEGORISED * (1 - OX_NOCAP["dumpsite"]))
    )
    assert expected == pytest.approx(1.5)
    assert upgraded.loc[2024] == pytest.approx(dump.loc[2024])
    for year in (IMPLEMENT_YEAR, 2030, 2050):
        assert upgraded.loc[year] == pytest.approx(dump.loc[year] * expected)


def test_a_dump_made_deeper_takes_the_deeper_mcf_for_all_its_waste():
    """A change of depth is a change of MCF like any other: a 3 m dump (shallow,
    0.4) at 10 m (deep, 0.8) from IMPLEMENT_YEAR emits 0.8 / 0.4 times as much
    from then on. The type, and so the oxidation, is unchanged."""
    shallow_then_deep = {"baseline": 3.0, "scenario": 10.0}
    shallow, deep = _site_halves(_request(scenario_type=OPEN_DUMP, depth=shallow_then_deep))

    assert deep.loc[2024] == pytest.approx(shallow.loc[2024])
    for year in (IMPLEMENT_YEAR, 2030, 2050):
        assert deep.loc[year] == pytest.approx(
            shallow.loc[year] * MCF_UNMANAGED_DEEP / MCF_UNMANAGED_SHALLOW
        )


# --------------------------------------------------------------------------- #
# Through the site tool
# --------------------------------------------------------------------------- #
COMPONENT_ORDER = [
    "food", "green", "wood", "paper_cardboard", "textiles",
    "plastic", "metal", "glass", "rubber", "other",
]


def _sdst_upgrade():
    """``City.sdst_v1_5`` for a custom site: a 3 m dump (shallow, MCF 0.4) upgraded
    to a landfill in IMPLEMENT_YEAR, no capture, same waste in both halves."""
    years = pd.Index(range(2000, 2051))
    mix = pd.DataFrame([FRACTIONS] * len(years), index=years, columns=COMPONENT_ORDER, dtype=float)
    waste_mass_year = Variant[int](baseline=2025, scenario=2025)
    city = City("mcf_upgrade_site_tool")
    city.cityparams_obj_for_blank_site(
        country="BRA",
        population=None,
        precipitation=500.0,
        temperature=10.0,
        waste_fractions=Variant(baseline=list(FRACTIONS), scenario=list(FRACTIONS)),
        waste_mass_year=waste_mass_year,
        growth_rate_override=0.0,
    )
    city.sdst_v1_5(
        precipitation=500.0,
        new_waste_fractions={"baseline": mix, "scenario": mix.copy()},
        new_landfill_types=Variant(baseline=[OPEN_DUMP], scenario=[LANDFILL]),
        new_gas_efficiency=Variant(baseline=[0.0], scenario=[0.0]),
        new_landfill_open_close_dates=Variant(baseline=[(2000, 2050)], scenario=[(2000, 2050)]),
        scenario=1,
        landfill_split_timeline=Variant(
            baseline={year: [1.0] for year in years}, scenario={year: [1.0] for year in years}
        ),
        new_landfill_latlons=None,
        new_landfill_areas=None,
        new_covertypes=None,
        new_coverthicknesses=None,
        waste_burning=Variant(baseline=0.0, scenario=0.0),
        new_landfill_flaring=Variant(baseline=[0.98], scenario=[0.98]),
        fancy_ox=None,
        new_waste_mass=Variant(baseline=10000.0, scenario=10000.0),
        waste_mass_year=waste_mass_year,
        depths=Variant(baseline=[3.0], scenario=[3.0]),
        ks_overrides=Variant(baseline=0.2, scenario=0.2),
        biocover={"baseline": 0.0, "scenario": 0.0},
        oxidation_override=None,
        baseline_data=None,
        implement_year=IMPLEMENT_YEAR,
        growth_rate_override=0.0,
        country_growth_defaults=[1.0, 1.0],
    )
    return (
        city.baseline_parameters.total_emissions["total"],
        city.scenario_parameters[0].total_emissions["total"],
    )


def test_the_site_tool_upgrades_the_waste_in_the_dump_too():
    """The same rule in ``sdst_v1_5``: from the upgrade year the site emits at the
    landfill's MCF and cover oxidation for all its waste, 1.0 / 0.4 x 0.9 = 2.25
    times the shallow dump."""
    dump, upgraded = _sdst_upgrade()
    expected = (
        MCF_MANAGED_ANAEROBIC * (1 - OX_NOCAP["landfill"])
        / (MCF_UNMANAGED_SHALLOW * (1 - OX_NOCAP["dumpsite"]))
    )
    assert expected == pytest.approx(2.25)
    assert upgraded.loc[2024] == pytest.approx(dump.loc[2024])
    for year in (IMPLEMENT_YEAR, 2030, 2050):
        assert upgraded.loc[year] == pytest.approx(dump.loc[year] * expected)

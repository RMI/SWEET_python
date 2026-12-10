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
from SWEET_python.dst_common import OX_NOCAP
from SWEET_python.mcf import MCF_MANAGED_ANAEROBIC, MCF_UNCATEGORISED
from SWEET_python.model_v2 import SWEET

COMPONENTS = ["food", "green", "wood", "paper_cardboard", "textiles"]


def _run(open_date, close_date, mcf):
    """estimate_emissions2 for one landfill with a given MCF (scalar or series)."""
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


def _upgrade_request() -> AdvancedDSTCityRequest:
    """One open dump, no capture, upgraded to a landfill in the scenario."""
    return AdvancedDSTCityRequest(
        city_name="Upgradeville",
        precipitation=1200.0,
        temperature=20.0,
        implement_year=IMPLEMENT_YEAR,
        waste_mass={"baseline": _constant(20_000.0), "scenario": _constant(20_000.0)},
        waste_fractions={"baseline": _constant(FRACTIONS), "scenario": _constant(FRACTIONS)},
        landfills=[
            dict(
                landfill_type={"baseline": OPEN_DUMP, "scenario": LANDFILL},
                landfill_open_close={"baseline": [2000, 2050], "scenario": [2000, 2050]},
                gas_capture_efficiency={"baseline": _constant(0.0), "scenario": _constant(0.0)},
            )
        ],
        landfill_split_timeline={"baseline": _constant([1.0]), "scenario": _constant([1.0])},
        country="USA",
    )


def test_a_dump_upgraded_to_a_landfill_upgrades_the_waste_in_it():
    """From the upgrade year the whole site runs at the landfill's MCF and cover
    oxidation, so it emits 1.0 / 0.6 x (1 - 0.1) = 1.5 times the dump, at once."""
    result = run_advanced_dst_city(_upgrade_request(), with_site_emissions=True)
    dump = result["site_emissions"]["baseline"][0].total["total"]
    upgraded = result["site_emissions"]["scenario"][0].total["total"]

    expected = (
        MCF_MANAGED_ANAEROBIC * (1 - OX_NOCAP["landfill"])
        / (MCF_UNCATEGORISED * (1 - OX_NOCAP["dumpsite"]))
    )
    assert expected == pytest.approx(1.5)
    assert upgraded.loc[2024] == pytest.approx(dump.loc[2024])
    for year in (IMPLEMENT_YEAR, 2030, 2050):
        assert upgraded.loc[year] == pytest.approx(dump.loc[year] * expected)

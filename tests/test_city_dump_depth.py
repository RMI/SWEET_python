"""A city can say how deep its dump is, and its dump shares take that depth's MCF.

The generic city model sends its dump shares to two buckets, a dumpsite and a
controlled dumpsite, that had no depth: both took the uncategorised MCF (0.6). A site
with a recorded depth takes 0.4 if 5 m deep or less and 0.8 if deeper
(``mcf.mcf_for_site``). So a city whose waste all goes to one recorded site came out
at 0.6/0.4 = 1.5 times that site if the site is shallow, which is what Climate TRACE
records at most Kyrgyz dumps (2 m).

A caller who knows the depth now gives it: ``dump_depth_m`` on a cities-table row,
``Dumpsite Depth (m)`` in the published table. Both dump buckets go through
``mcf_for_site`` with it. A city without one is modelled as before.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from SWEET_python import mcf as mcf_defaults
from SWEET_python.city_params import (
    CONTROLLED_DUMPSITE_LANDFILL,
    DUMP_DEPTH_M,
    PUBLISHED_DUMP_DEPTH_M,
    City,
    DiversionFractions,
    _published_dump_depth,
    _row_dump_depth,
)
from SWEET_python.class_defs import SplitFractions
from test_city_controlled_dumpsite import _diverts_nothing, _loaded
from test_load_csv_composition import CITIES, _cities_table_row

_COUNTRY, _POP, _PRECIP, _TEMP = "Kyrgyzstan", 50_000, 450.0, 9.0
_IMPLEMENT_YEAR, _SCENARIO = 2026, 1
_DUMPSITE = 2

DEPTHS = pytest.mark.parametrize(
    "depth, mcf",
    [(None, 0.6), (2.0, 0.4), (5.0, 0.4), (10.0, 0.8)],
    ids=["unknown", "2m-shallow", "5m-shallow", "10m-deep"],
)


# --- reading it ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "row, expected",
    [
        ({}, None),
        ({DUMP_DEPTH_M: np.nan}, None),
        ({DUMP_DEPTH_M: None}, None),
        ({DUMP_DEPTH_M: ""}, None),
        ({DUMP_DEPTH_M: 2}, 2.0),
        ({DUMP_DEPTH_M: 0.0}, 0.0),
    ],
    ids=["no-column", "nan", "none", "empty", "2m", "zero-is-a-depth"],
)
def test_a_row_depth_is_a_number_or_unknown(row, expected):
    """A blank is unknown, never shallow; a number is taken as given, as mcf_for_site does."""
    assert _row_dump_depth(pd.Series({"other": 1.0, **row})) == expected


@pytest.mark.parametrize(
    "columns, expected",
    [
        ({}, None),
        ({PUBLISHED_DUMP_DEPTH_M: [np.nan]}, None),
        ({PUBLISHED_DUMP_DEPTH_M: [""]}, None),
        ({PUBLISHED_DUMP_DEPTH_M: [10.0]}, 10.0),
    ],
    ids=["published-before-the-column", "blank", "empty-string", "10m"],
)
def test_a_published_depth_is_a_number_or_unknown(columns, expected):
    city_data = pd.DataFrame({"City": ["Kara-Balta"], **columns})
    assert _published_dump_depth(city_data) == expected


# --- the model ---------------------------------------------------------------------------


def _city(depth, **split) -> City:
    """A city with the generic split given and its dump at ``depth``, run to emissions."""
    city = City("dump_depth")
    city.dst_baseline_blank(_COUNTRY, _POP, _PRECIP, _TEMP)
    baseline = city.baseline_parameters
    baseline.split_fractions = SplitFractions(
        **{"landfill_w_capture": 0.0, "landfill_wo_capture": 0.0, "dumpsite": 0.0, **split}
    )
    baseline.dump_depth = depth
    city._calculate_divs()
    baseline.repopulate_attr_dicts()
    for landfill in baseline.landfills:
        landfill.estimate_emissions()
    city.estimate_diversion_emissions(scenario=0)
    city.sum_landfill_emissions(scenario=0)
    return city


def _implement(city: City, add_gas=0):
    """Run the city DST on a copy of ``city``, keeping its diversion as it is."""
    city = copy.deepcopy(city)
    unchanged = DiversionFractions(**city.baseline_parameters.div_fractions.iloc[0].to_dict())
    city.implement_dst_changes_simple_v1_5(unchanged, add_gas, 0, 0.0, 0.0, _IMPLEMENT_YEAR, _SCENARIO)
    return city.scenario_parameters[_SCENARIO - 1]


@DEPTHS
def test_both_dump_buckets_take_the_depths_mcf_and_the_landfills_do_not(depth, mcf):
    landfills = _city(depth, dumpsite=0.5, controlled_dumpsite=0.5).baseline_parameters.landfills

    assert (landfills[_DUMPSITE].mcf == mcf).all()
    assert (landfills[CONTROLLED_DUMPSITE_LANDFILL].mcf == mcf).all()
    assert (landfills[0].mcf == mcf_defaults.MCF_MANAGED_ANAEROBIC).all()
    assert (landfills[1].mcf == mcf_defaults.MCF_MANAGED_ANAEROBIC).all()


def test_a_city_without_a_depth_is_modelled_as_before():
    """None is the default, and it gives the uncategorised MCF the buckets always had."""
    city = City("dump_depth")
    city.dst_baseline_blank(_COUNTRY, _POP, _PRECIP, _TEMP)
    assert city.baseline_parameters.dump_depth is None
    assert (city.baseline_parameters.landfills[_DUMPSITE].mcf == mcf_defaults.MCF_UNCATEGORISED).all()


@DEPTHS
def test_a_dump_emits_in_proportion_to_its_mcf(depth, mcf):
    """A shallow dump emits 0.4/0.6 of what the same dump of unknown depth did."""
    unknown = _city(None, dumpsite=1.0).baseline_parameters.landfills[_DUMPSITE].emissions["total"]
    given = _city(depth, dumpsite=1.0).baseline_parameters.landfills[_DUMPSITE].emissions["total"]

    assert unknown.sum() > 0
    pd.testing.assert_series_equal(given, unknown * mcf / 0.6, rtol=1e-12, check_names=False)


@DEPTHS
def test_the_city_dst_keeps_the_depth(depth, mcf):
    """A scenario copies the baseline, depth and all, so changing nothing changes nothing;
    adding gas capture converts the dump to a controlled dump at the same depth."""
    city = _city(depth, landfill_wo_capture=0.5, dumpsite=0.3, controlled_dumpsite=0.2)

    unchanged = _implement(city)
    pd.testing.assert_series_equal(
        unchanged.total_emissions["total"], city.baseline_parameters.total_emissions["total"], rtol=1e-9
    )

    added = _implement(city, add_gas=1)
    assert (added.landfills[_DUMPSITE].mcf == mcf).all()
    assert (added.landfills[CONTROLLED_DUMPSITE_LANDFILL].mcf == mcf).all()


# --- the loaders --------------------------------------------------------------------------


@DEPTHS
def test_the_cities_table_row_carries_the_depth(depth, mcf):
    reported = {} if depth is None else {DUMP_DEPTH_M: depth}
    city = _loaded(_diverts_nothing(waste_treatment_open_dump_percent=100.0, **reported))

    assert city.baseline_parameters.dump_depth == depth
    assert (city.baseline_parameters.landfills[_DUMPSITE].mcf == mcf).all()


@DEPTHS
def test_the_published_table_carries_the_depth(depth, mcf):
    """What WasteMAP's ``load_city`` does with a published row, for the city DST."""
    inputs = dict(CITIES["Brasília"])
    city_data = _cities_table_row("Brasília", **inputs)
    if depth is not None:
        city_data[PUBLISHED_DUMP_DEPTH_M] = depth
    city = City("Brasília")
    city.load_csv_new(city_data, dst=True)
    city._calculate_divs()

    assert city.baseline_parameters.dump_depth == depth
    assert (city.baseline_parameters.landfills[_DUMPSITE].mcf == mcf).all()

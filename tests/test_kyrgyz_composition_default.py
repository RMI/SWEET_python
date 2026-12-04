"""Kyrgyzstan's default waste mix is CAREC's national composition.

The IPCC country table has no Kyrgyzstan row, so a Kyrgyz site or city with no mix of its
own took the Central Asia average. WASTE_FRACTIONS_COUNTRY_ADDED gives it CAREC's.
"""

import pytest

import SWEET_python.defaults_2019 as d

CAREC_KYRGYZSTAN = {
    "food": 0.20,
    "green": 0.06,
    "wood": 0.06,
    "paper_cardboard": 0.01,
    "textiles": 0.005,
    "plastic": 0.21,
    "metal": 0.005,
    "glass": 0.10,
    "rubber": 0.0,
    "other": 0.35,
}


def test_a_kyrgyz_place_without_a_mix_takes_carecs():
    mix = d.waste_composition_for("KGZ", d.REGION_LOOKUP["Kyrgyzstan"])
    assert mix.sum() == pytest.approx(1)
    for waste_type, share in CAREC_KYRGYZSTAN.items():
        assert mix[waste_type] == pytest.approx(share), waste_type


def test_it_no_longer_takes_the_central_asia_average():
    mix = d.waste_composition_for("KGZ", "Central Asia")
    region = d.WASTE_FRACTION_DEFAULTS.loc["Central Asia"]
    assert mix["food"] != pytest.approx(region["food"] / region.sum())


def test_every_added_row_names_its_source_and_leaves_the_ipcc_rows_alone():
    added = {d.COUNTRY_TO_ISO3[country] for country in d.WASTE_FRACTIONS_COUNTRY_ADDED}
    assert added == set(d.WASTE_FRACTIONS_COUNTRY_ADDED_SOURCES)
    assert added <= set(d.WASTE_FRACTIONS_COUNTRY.index)
    # Kazakhstan, the IPCC row nearest Kyrgyzstan, is as printed.
    assert d.WASTE_FRACTIONS_COUNTRY.loc["KAZ", "food"] == pytest.approx(21.5)


def test_its_basis_is_unknown_so_it_is_in_neither_basis_table():
    assert d.waste_composition_by_basis("KGZ", "generated") is None
    assert d.waste_composition_by_basis("KGZ", "disposed") is None

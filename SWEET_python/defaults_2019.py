# %%
import pandas as pd
import numpy as np
import pycountry
import os
from pathlib import Path

import SWEET_python.gas_capture as gas_capture
import SWEET_python.landfill_capture as landfill_capture
import SWEET_python.oxidation as oxidation
from SWEET_python.constants import GWP100_CH4, SHORT_TONS_PER_TONNE, WASTE_TYPES

# The path to the current module's directory
current_dir = Path(__file__).parent


def _find_iso3_csv() -> Path:
    """Locate iso3.csv, checking package dir, static data cache, and env var."""
    # 1. Co-located with this module (editable install / local dev)
    pkg_path = current_dir / "iso3.csv"
    if pkg_path.exists():
        return pkg_path
    # 2. Static data cache used by the Climate TRACE pipeline
    cache_path = Path(os.environ.get("STATIC_DATA_CACHE_DIR", "/tmp/static_data_cache")) / "iso3.csv"
    if cache_path.exists():
        return cache_path
    # 3. Explicit override via environment variable
    env_path = os.environ.get("ISO3_CSV_PATH", "")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    # Fallback: return the package path (will raise FileNotFoundError downstream)
    return pkg_path


COUNTRY_TO_ISO3 = pd.read_csv(_find_iso3_csv())
COUNTRY_TO_ISO3 = COUNTRY_TO_ISO3.set_index("name")["iso3"].to_dict()
# %%
WASTE_FRACTION_DEFAULTS = {
    "Australia and New Zealand": [
        0.259,
        0.122,
        0.065,
        0.12,
        0.029,
        0.083,
        0.018,
        0.028,
        0.0,
        0.276,
        1.0000001,
    ],
    "Caribbean": [
        0.469,
        0.0000001,
        0.024,
        0.17,
        0.051,
        0.099,
        0.05,
        0.057,
        0.019,
        0.035,
        0.9740001,
    ],
    "Central America": [
        0.627,
        0,
        0.003,
        0.126,
        0.022,
        0.103,
        0.027,
        0.033,
        0,
        0.06,
        1.001,
    ],
    "Eastern Africa": [
        0.444,
        0.069,
        0.005,
        0.104,
        0.03,
        0.08,
        0.026,
        0.021,
        0.004,
        0.217,
        1,
    ],
    "Eastern Asia": [
        0.403,
        0,
        0.021,
        0.204,
        0.01,
        0.065,
        0.027,
        0.043,
        0,
        0.229,
        1.002,
    ],
    "Eastern Europe": [
        0.318,
        0.024,
        0.025,
        0.171,
        0.031,
        0.046,
        0.007,
        0.018,
        0.005,
        0.354,
        0.999,
    ],
    "Middle Africa": [
        0.284,
        0,
        0,
        0.08,
        0.013,
        0.071,
        0.014,
        0.011,
        0.0000001,
        0.527,
        1.0000001,
    ],
    "North America": [
        0.202,
        0.068,
        0.041,
        0.233,
        0.039,
        0.158,
        0.064,
        0.042,
        0.016,
        0.14,
        1.003,
    ],
    "Northern Africa": [
        0.504,
        0,
        0,
        0.121,
        0.058,
        0.138,
        0.044,
        0.033,
        0.0000001,
        0.105,
        1.0030001,
    ],
    "Northern Europe": [
        0.303,
        0.052,
        0.018,
        0.138,
        0.032,
        0.049,
        0.014,
        0.043,
        0,
        0.352,
        1.001,
    ],
    "Rest of Oceania": [
        0.675,
        0.0,
        0.025,
        0.06,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.7600007,
    ],
    "South America": [
        0.541,
        0.033,
        0,
        0.124,
        0.017,
        0.137,
        0.02,
        0.03,
        0.006,
        0.091,
        0.999,
    ],
    "Central Asia": [
        0.3,
        0.014,
        0.025,
        0.247,
        0.035,
        0.084,
        0.008,
        0.059,
        0,
        0.23,
        1.002,
    ],
    "South-Eastern Asia": [
        0.499,
        0.01,
        0.008,
        0.112,
        0.004,
        0.102,
        0.042,
        0.037,
        0,
        0.186,
        1,
    ],
    "Southern Africa": [0.24, 0, 0, 0.145, 0.055, 0.265, 0.065, 0.09, 0, 0.14, 1],
    "Southern Europe": [
        0.358,
        0.014,
        0.012,
        0.214,
        0.028,
        0.141,
        0.02,
        0.035,
        0.002,
        0.178,
        1.002,
    ],
    "Western Africa": [0.539, 0, 0, 0.075, 0.019, 0.064, 0.027, 0.013, 0, 0.265, 1.002],
    "Western Asia": [
        0.422,
        0.032,
        0.008,
        0.153,
        0.03,
        0.172,
        0.025,
        0.034,
        0.003,
        0.122,
        1.001,
    ],
    "Western Europe": [
        0.332,
        0.027,
        0.023,
        0.172,
        0.059,
        0.205,
        0.015,
        0.014,
        0,
        0.153,
        1,
    ],
    "Southern Asia": [
        0.661,
        0,
        0,
        0.092,
        0.012,
        0.07,
        0.009,
        0.015,
        0.004,
        0.139,
        1.002,
    ],
}
WASTE_FRACTION_DEFAULTS = pd.DataFrame(WASTE_FRACTION_DEFAULTS).T
WASTE_FRACTION_DEFAULTS.columns = [
    "food",
    "green",
    "wood",
    "paper_cardboard",
    "textiles",
    "plastic",
    "metal",
    "glass",
    "rubber",
    "other",
    "total",
]
WASTE_FRACTION_DEFAULTS = WASTE_FRACTION_DEFAULTS.drop("total", axis=1)
# WASTE_FRACTION_DEFAULTS.head()
# WASTE_FRACTION_DEFAULTS = WASTE_FRACTION_DEFAULTS.T.to_dict()
WASTE_FRACTIONS_COUNTRY = {
    "Kazakhstan": [21.5, 2.8, 26.5, 0.0, 7.0, 0.0, 0.0, 16.8, 1.5, 11.8, 11.9],
    "Uzbekistan": [38.4, 0.0, 22.8, 4.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 34.0],
    "China": [59.1, 0.0, 8.5, 1.6, 4.1, 0.0, 0.0, 13.0, 1.1, 4.1, 8.5],
    "Japan": [26.0, 0.0, 46.0, 0.0, 0.0, 0.0, 0.0, 9.0, 8.0, 7.0, 4.0],
    "Mongolia": [70.8, 0.0, 4.3, 0.0, 0.0, 0.0, 0.0, 3.8, 0.1, 3.7, 17.3],
    "South Korea": [5.2, 0.0, 22.6, 6.6, 0.0, 0.0, 0.0, 0.0, 1.7, 2.3, 61.7],
    "Cambodia": [65.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 13.0, 1.0, 5.0, 12.0],
    "Indonesia": [74.0, 0.0, 10.0, 0.0, 2.0, 0.0, 0.0, 8.0, 2.0, 2.0, 2.0],
    "Laos": [54.3, 0.0, 3.3, 0.0, 0.0, 0.0, 0.0, 7.8, 3.8, 8.5, 22.3],
    "Malaysia": [32.4, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 9.8, 2.5, 3.3, 32.0],
    "Myanmar": [80.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 14.0],
    "Philippines": [41.6, 0.0, 19.5, 0.0, 0.0, 0.0, 0.0, 13.8, 4.8, 2.5, 17.8],
    "Singapore": [10.1, 4.1, 15.1, 6.8, 1.9, 0.0, 0.4, 10.5, 18.6, 0.9, 31.4],
    "Thailand": [48.6, 0.0, 14.6, 0.0, 0.0, 0.0, 0.0, 13.9, 3.6, 5.1, 14.2],
    "Vietnam": [42.7, 5.0, 10.7, 0.0, 0.0, 0.0, 0.0, 12.9, 1.1, 5.8, 21.9],
    "Bangladesh": [54.9, 0.0, 12.6, 0.0, 4.7, 0.0, 1.5, 14.7, 1.6, 1.1, 8.8],
    "India": [53.0, 0.0, 6.4, 0.0, 0.0, 0.0, 0.0, 5.1, 0.2, 0.4, 35.0],
    "Nepal": [80.0, 0.0, 7.0, 0.0, 0.0, 0.0, 0.0, 2.5, 0.5, 3.0, 7.0],
    "Sri Lanka": [76.4, 0.0, 10.6, 0.0, 0.0, 0.0, 0.0, 5.7, 1.3, 1.3, 4.7],
    "Cyprus": [34.2, 13.1, 22.5, 0.0, 0.0, 0.0, 0.0, 6.7, 0.8, 5.3, 17.4],
    "Iraq": [54.8, 0.0, 7.0, 2.6, 3.5, 0.0, 0.5, 25.2, 3.0, 2.9, 0.4],
    "Jordan": [52.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, 17.0, 1.0, 3.0, 14.0],
    "Oman": [8.2, 6.1, 19.4, 1.4, 14.3, 0.0, 0.0, 31.3, 2.6, 2.9, 13.8],
    "Saudi Arabia": [48.0, 0.0, 21.0, 1.0, 0.0, 0.0, 0.0, 13.0, 6.0, 4.0, 7.0],
    "Palestine": [56.6, 0.0, 7.3, 0.0, 0.0, 0.0, 0.0, 14.0, 2.4, 2.0, 17.7],
    "Turkiye": [48.7, 6.8, 8.1, 0.0, 2.9, 2.9, 0.0, 5.9, 1.4, 3.4, 19.9],
    "United Arab Emirates": [35.4, 0.0, 24.3, 1.0, 3.2, 0.0, 1.7, 24.2, 2.4, 3.4, 4.4],
    "Libya": [36.3, 0.0, 15.3, 0.0, 11.5, 0.0, 0.0, 18.6, 6.7, 3.5, 8.0],
    "Tunisia": [64.4, 0.0, 8.9, 0.0, 0.0, 0.0, 0.0, 8.9, 2.0, 3.0, 12.9],
    "Kenya": [64.4, 0.0, 5.9, 0.0, 0.0, 0.0, 0.0, 11.9, 1.0, 2.0, 14.9],
    "Mauritius": [29.4, 34.7, 14.1, 0.0, 2.4, 0.0, 0.0, 11.7, 2.0, 1.2, 4.4],
    "Tanzania": [57.1, 0.0, 10.9, 2.4, 6.7, 0.0, 0.0, 9.3, 1.9, 3.2, 8.4],
    "Zambia": [39.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 7.0, 1.0, 2.0, 48.0],
    "Zimbabwe": [32.0, 0.0, 18.0, 0.0, 6.0, 0.0, 2.0, 0.0, 7.0, 2.0, 33.0],
    "Cameroon": [28.4, 0.0, 8.0, 0.0, 1.3, 0.0, 0.0, 7.1, 1.4, 1.1, 52.7],
    "South Africa": [24.0, 0.0, 14.5, 0.0, 5.5, 0.0, 0.0, 26.5, 6.5, 9.0, 14.0],
    "Ghana": [73.0, 0.0, 8.0, 0.0, 4.0, 0.0, 0.0, 8.0, 0.0, 0.0, 7.0],
    "Mali": [25.0, 0.0, 4.8, 0.0, 0.0, 0.0, 0.0, 2.4, 4.8, 1.2, 61.9],
    "Nigeria": [63.6, 0.0, 9.7, 0.0, 1.6, 0.0, 0.0, 8.7, 3.2, 2.6, 10.6],
    "Bulgaria": [18.7, 10.0, 13.4, 1.7, 3.6, 0.0, 1.9, 0.0, 0.0, 0.0, 50.8],
    "Czechia": [35.0, 0.0, 16.0, 13.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 28.0],
    "Hungary": [29.0, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0, 17.0, 2.0, 2.0, 35.0],
    "Poland": [35.9, 0.3, 14.7, 0.6, 3.7, 0.0, 0.0, 0.0, 0.0, 0.0, 44.8],
    "Moldova": [29.2, 0.0, 10.1, 0.0, 1.6, 0.0, 0.0, 12.8, 1.5, 5.7, 39.0],
    "Romania": [43.5, 5.3, 10.3, 1.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 39.2],
    "Russia": [30.2, 0, 42.5, 1.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 21.8],
    "Ukraine": [33.1, 3.8, 14.6, 1.7, 4.0, 1.1, 1.7, 6.9, 2.0, 6.9, 24.2],
    "Denmark": [41.0, 4.1, 23.2, 0.0, 0.0, 0.0, 0.0, 9.2, 3.3, 2.9, 16.3],
    "Estonia": [26.0, 12.0, 20.0, 3.0, 2.0, 0.0, 0.0, 9.0, 4.0, 6.0, 18.0],
    "Finland": [35.1, 8.8, 20.8, 2.2, 1.7, 0.0, 0.0, 7.9, 0.0, 0.5, 23.0],
    "Iceland": [41.2, 1.4, 10.3, 3.0, 3.5, 5.1, 0.0, 0.0, 0.0, 0.0, 35.4],
    "Latvia": [0.0, 0.0, 6.4, 2.1, 0.0, 0.0, 0.0, 8.5, 2.4, 20.6, 60.0],
    "Lithuania": [25.5, 0.0, 5.7, 1.2, 7.2, 0.0, 0.0, 0.0, 0.0, 0.0, 60.4],
    "Sweden": [43.0, 10.0, 10.0, 1.0, 8.0, 3.0, 0.0, 0.0, 0.0, 0.0, 25.0],
    "Croatia": [30.9, 5.7, 23.2, 1.0, 3.7, 4.0, 0.7, 22.9, 2.1, 3.7, 2.3],
    "Greece": [43.1, 0.0, 22.6, 1.0, 3.3, 0.0, 0.0, 11.1, 3.2, 4.2, 11.5],
    "Italy": [12.6, 0.0, 39.2, 0.0, 0.0, 0.0, 0.0, 27.6, 2.4, 5.9, 12.3],
    "Portugal": [31.8, 0.0, 10.0, 0.7, 8.1, 0.0, 0.0, 12.5, 1.6, 3.2, 32.2],
    "Serbia": [44.3, 0.0, 13.0, 0.0, 4.5, 4.0, 0.4, 13.9, 1.4, 4.2, 14.4],
    "Slovenia": [31.8, 2.0, 22.6, 5.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 38.0],
    "Spain": [56.2, 1.8, 19.0, 0.0, 0.0, 0.0, 0.0, 10.7, 3.0, 3.3, 6.0],
    "United Kingdom": [21.3, 3.5, 18.3, 5.3, 5.6, 3.1, 0.0, 18.0, 3.7, 3.0, 18.2],
    "Ireland": [17.0, 4.5, 19.8, 0.0, 23.4, 6.3, 0.0, 0.0, 0.0, 0.0, 29.1],
    "France": [18.8, 4.0, 14.9, 4.0, 3.0, 6.9, 0.0, 21.8, 0.0, 0.0, 26.7],
    "Germany": [63.2, 0.0, 15.5, 0.0, 5.0, 0.0, 0.0, 10.4, 2.8, 3.1, 0.0],
    "Luxembourg": [45.5, 5.0, 8.9, 5.0, 1.0, 5.0, 0.0, 29.7, 0.0, 0.0, 0.0],
    "Netherlands": [35.0, 0.0, 26.0, 0.0, 0.0, 0.0, 0.0, 19.0, 4.0, 4.0, 12.0],
    "Switzerland": [31.5, 1.7, 17.2, 1.8, 3.2, 0.0, 0.0, 44.6, 0.0, 0.0, 0.0],
    "Jamaica": [62.0, 0.0, 15.0, 1.0, 5.0, 0.0, 0.0, 12.0, 2.0, 3.0, 0.0],
    "Mexico": [51.4, 0.0, 13.6, 0.0, 1.5, 0.0, 0.0, 10.7, 5.1, 5.8, 12.0],
    "Nicaragua": [74.8, 0.0, 9.1, 0.0, 0.0, 0.0, 0.0, 8.1, 1.0, 1.0, 6.1],
    "Brazil": [53.5, 0.0, 17.6, 0.0, 0.0, 0.0, 0.0, 17.5, 2.2, 4.0, 5.3],
    "Argentina": [38.8, 10.0, 13.7, 0.0, 5.0, 5.7, 1.9, 14.6, 1.8, 3.1, 5.3],
    "Peru": [70.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 9.0, 2.0, 2.0, 11.0],
    "Canada": [18.8, 5.6, 32.3, 0.0, 0.0, 0.0, 0.0, 13.1, 3.4, 3.1, 23.7],
    "United States": [21.6, 7.9, 14.3, 8.1, 7.7, 0.0, 3.1, 18.5, 9.4, 5.2, 4.2],
    "Australia": [35.0, 16.5, 13.0, 1.0, 0.0, 4.0, 0.0, 16.7, 3.6, 5.6, 4.6],
    "New Zealand": [16.8, 7.9, 10.9, 11.9, 5.9, 3.0, 0.0, 0.0, 0.0, 0.0, 43.6],
}
# #%%
# for country, fractions in WASTE_FRACTIONS_COUNTRY.items():
#     assert len(fractions) == 11
#     assert country in lut['country'].values, country
# #%%
# Countries the IPCC table lacks, from national sources, in the same order and on the
# same scale. waste_composition_for() reads them as it reads the IPCC rows; the table
# above stays as IPCC printed it.
WASTE_FRACTIONS_COUNTRY_ADDED = {
    # CAREC Institute, for "Empowering Methane Action in the Solid Waste Sector of
    # Kyrgyzstan and Tajikistan" (2026): Kyrgyzstan's national waste composition, sent on
    # WasteMAP's data collection form ("National Waste Composition - Kyrgyzstan.xlsx",
    # received 2026-12-02). The form doesn't say whether it is waste generated, collected
    # or landfilled, so the row is in neither basis table below. No rubber or leather is
    # given; the shares sum to 100.
    "Kyrgyzstan": [20.0, 6.0, 1.0, 6.0, 0.5, 0.0, 0.0, 21.0, 0.5, 10.0, 35.0],
}
WASTE_FRACTIONS_COUNTRY_ADDED_SOURCES = {
    "KGZ": "CAREC Institute 2026, Kyrgyzstan national waste composition (WasteMAP data collection form)",
}
WASTE_FRACTIONS_COUNTRY = {
    COUNTRY_TO_ISO3[country]: value
    for country, value in {**WASTE_FRACTIONS_COUNTRY, **WASTE_FRACTIONS_COUNTRY_ADDED}.items()
}
WASTE_FRACTIONS_COUNTRY = pd.DataFrame(WASTE_FRACTIONS_COUNTRY).T
WASTE_FRACTIONS_COUNTRY.columns = [
    "food",
    "green",
    "paper_cardboard",
    "wood",
    "textiles",
    "nappies",
    "rubber",
    "plastic",  # singular to match WASTE_FRACTION_DEFAULTS and the model components
    "metal",
    "glass",
    "other",
]
# decision: inert-waste-types
WASTE_FRACTIONS_COUNTRY["other"] += WASTE_FRACTIONS_COUNTRY["nappies"]
WASTE_FRACTIONS_COUNTRY = WASTE_FRACTIONS_COUNTRY.drop("nappies", axis=1)


def waste_composition_for(iso3, region):
    """Default waste-fraction Series (normalized to sum 1) for a site.

    Prefer the country-specific table, but fall back to the regional default
    when the country is absent OR its plastic fraction is missing/zero. Several
    country rows carry no plastic data; a zero plastic share is the tell-tale
    of an incomplete row that would otherwise model an implausible no-plastic
    waste stream (metal/glass are small and not worth rejecting a row over).

    The country table is on a 0-100 (percent) scale and the regional table on a
    0-1 (fraction) scale, so we normalize before returning to make the two
    interchangeable for callers (some of which feed the result straight into the
    model without their own normalization step).
    """
    row = None
    if iso3 in WASTE_FRACTIONS_COUNTRY.index:
        candidate = WASTE_FRACTIONS_COUNTRY.loc[iso3, :]
        plastic = candidate.get("plastic")
        if pd.notna(plastic) and plastic > 0:
            row = candidate
    # decision: waste-composition
    if row is None:
        row = WASTE_FRACTION_DEFAULTS.loc[region, :]
    total = row.sum()
    return row / total if total else row


# --------------------------------------------------------------------------- #
# Generated and disposed country mixes, kept apart
# --------------------------------------------------------------------------- #
# A country's waste mix describes one of two different wastes:
#   generated: all the municipal waste the country produces, before any of it is
#     recycled, composted or burned;
#   disposed: the waste that reaches a landfill or dump.
# The city model starts from generated tonnes and takes diversion out itself, so a
# generated mix suits it. A Climate TRACE site, the site tool and a national landfill
# total start from the tonnes disposed, so a disposed mix suits them.
#
# WASTE_FRACTIONS_COUNTRY above is IPCC 2019 Table 2A.2 as first printed (November
# 2019). IPCC reissued the chapter at the same address in July 2023 with a corrected
# Italy row, which also moves the Southern Europe average; WASTE_FRACTIONS_COUNTRY and
# WASTE_FRACTION_DEFAULTS keep the 2019 printing. The country rows are of both kinds,
# whatever their label: many European rows are inventory mixes of the waste sent to
# landfill, most others are surveys of the waste generated or collected, often in one
# city, and for some the source is unknown. waste_composition_for() still reads the
# table for every path.
#
# The two tables below keep the kinds apart and name a source for every row. No path
# reads them yet; waste_composition_by_basis() returns one of their rows. Both are in
# percent, in WASTE_TYPES order, with nappies inside "other" as in the table above.
# docs/WASTE_COMPOSITION_DEFAULTS.md lists every row's source and why rows were left out.

# European Reference Model on Municipal Waste, 2018 update (ETC/WMGE for the European
# Environment Agency), Annex 2, Appendix 1, p.125: the composition of total municipal
# waste fed into the model for 2015, in percent, as printed. Each country supplied its
# own figures; some sent a residual-waste mix that the authors combined with separate
# collection, and the Annex's country notes say which.
# https://www.eionet.europa.eu/etcs/etc-wmge/products/etc-wmge-reports/scenarios-for-municipal-waste-recycling-based-on-the-european-reference-model-on-municipal-wast/support_to_early-warning_-annex_2_final.pdf/@@download/file/support_to_early-warning_-annex_2_final.pdf
ERM_2015_SOURCE = "European Reference Model on Municipal Waste, 2018 update, Annex 2, Appendix 1 (2015)"
ERM_2015_COLUMNS = (
    "food", "garden", "other_biowaste", "wood", "paper_cardboard", "textiles", "glass",
    "metals", "plastics", "weee", "rubble_soil", "batteries", "hazardous", "fines",
    "inerts", "other",
)
ERM_2015_COMPOSITION = {
    "AUT": [18.2, 18.6, 0.0, 5.1, 17.3, 3.2, 5.9, 3.8, 9.6, 1.6, 0.0, 0.1, 0.6, 2.7, 1.8, 11.5],  # Austria
    "BEL": [9.3, 15.6, 5.4, 6.4, 18.1, 3.4, 8.0, 2.9, 7.4, 2.0, 0.0, 0.2, 0.7, 0.4, 2.8, 17.6],  # Belgium
    "BGR": [23.0, 17.5, 0.0, 2.2, 18.6, 2.0, 6.0, 2.8, 10.7, 3.1, 0.1, 0.0, 0.8, 0.0, 9.8, 3.3],  # Bulgaria
    "HRV": [20.9, 7.0, 0.5, 1.1, 28.0, 2.5, 5.9, 2.3, 17.5, 1.4, 2.4, 0.0, 0.1, 0.0, 0.0, 10.5],  # Croatia
    "CYP": [29.6, 11.8, 0.0, 2.1, 24.2, 6.0, 3.9, 3.2, 14.6, 0.5, 0.0, 0.0, 0.0, 0.0, 1.3, 2.7],  # Cyprus
    "CZE": [23.9, 13.0, 0.0, 5.0, 18.4, 4.0, 7.8, 3.6, 14.8, 0.5, 0.0, 0.0, 0.0, 0.0, 3.0, 6.0],  # Czech Republic
    "DNK": [24.6, 22.4, 0.0, 3.5, 20.0, 0.0, 5.7, 4.9, 7.3, 1.7, 0.0, 0.3, 0.0, 0.0, 1.1, 8.4],  # Denmark
    "EST": [21.0, 3.0, 0.9, 1.7, 22.8, 3.7, 9.5, 5.6, 15.4, 2.2, 0.0, 0.0, 1.2, 0.0, 2.5, 10.5],  # Estonia
    "FIN": [27.1, 3.3, 2.1, 2.2, 29.6, 2.4, 4.3, 5.6, 11.9, 2.8, 1.3, 0.1, 0.2, 0.0, 1.2, 5.8],  # Finland
    "FRA": [19.9, 16.6, 0.0, 2.7, 19.9, 2.1, 12.6, 5.5, 10.7, 3.9, 0.0, 0.0, 0.5, 1.9, 2.3, 1.1],  # France
    "DEU": [19.4, 12.4, 0.0, 3.3, 20.9, 2.7, 6.7, 2.2, 16.6, 1.5, 0.0, 0.0, 0.2, 4.7, 1.7, 7.7],  # Germany
    "GRC": [41.3, 3.0, 0.0, 0.0, 22.2, 0.0, 4.3, 3.9, 13.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 11.4],  # Greece
    "HUN": [20.9, 5.7, 0.0, 0.6, 18.6, 2.9, 3.3, 5.7, 15.5, 0.7, 0.0, 0.0, 0.6, 11.9, 4.4, 9.2],  # Hungary
    "IRL": [16.2, 5.9, 0.0, 3.4, 24.3, 5.5, 8.3, 3.6, 12.1, 2.8, 0.0, 0.0, 0.9, 7.7, 0.0, 9.4],  # Ireland
    "ITA": [21.0, 11.4, 2.5, 3.0, 22.9, 3.8, 7.5, 2.7, 12.9, 0.8, 0.0, 0.0, 0.0, 0.0, 0.8, 10.7],  # Italy
    "LVA": [15.1, 4.3, 7.1, 2.8, 28.7, 2.4, 9.2, 1.9, 8.4, 0.4, 1.7, 0.0, 0.0, 12.4, 2.6, 3.3],  # Latvia
    "LTU": [9.8, 9.4, 8.0, 1.2, 13.1, 5.1, 7.4, 6.8, 10.7, 1.6, 0.0, 0.0, 0.2, 0.0, 9.7, 16.8],  # Lithuania
    "LUX": [22.1, 12.7, 0.0, 3.6, 18.9, 2.6, 7.0, 2.1, 10.0, 1.8, 0.3, 0.5, 0.7, 3.7, 2.6, 11.5],  # Luxembourg
    "MLT": [39.9, 1.8, 0.0, 0.6, 20.3, 3.2, 5.4, 4.2, 12.0, 1.0, 0.0, 0.0, 0.1, 1.6, 0.0, 9.9],  # Malta
    "NLD": [12.8, 19.4, 11.4, 5.0, 19.1, 2.9, 6.1, 2.7, 7.8, 0.8, 0.9, 0.0, 0.2, 0.0, 0.0, 10.7],  # Netherlands
    "POL": [20.7, 11.7, 0.0, 0.4, 11.4, 2.6, 10.0, 2.3, 12.3, 0.0, 0.0, 0.0, 0.8, 9.8, 4.2, 13.8],  # Poland
    "PRT": [28.5, 6.5, 4.9, 0.9, 13.6, 3.5, 6.7, 1.9, 10.8, 0.2, 0.0, 0.0, 0.3, 11.1, 0.0, 11.1],  # Portugal
    "ROU": [44.8, 14.9, 0.0, 2.0, 12.5, 0.8, 5.0, 3.2, 13.1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.8],  # Romania
    "SVK": [23.6, 21.0, 0.1, 2.7, 12.8, 2.9, 8.1, 3.8, 10.3, 0.5, 3.1, 0.0, 0.8, 0.0, 1.1, 9.2],  # Slovakia
    "SVN": [12.9, 7.8, 1.2, 7.1, 26.0, 1.1, 7.8, 4.7, 7.9, 1.3, 0.0, 0.0, 0.7, 0.0, 0.0, 21.6],  # Slovenia
    "ESP": [40.1, 8.7, 0.0, 1.8, 15.5, 4.7, 7.7, 3.4, 9.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0],  # Spain
    "SWE": [23.7, 8.5, 0.0, 5.0, 25.2, 1.7, 5.3, 5.4, 9.5, 3.6, 0.0, 0.2, 0.1, 0.0, 0.0, 11.8],  # Sweden
    "GBR": [16.8, 16.2, 2.2, 3.6, 19.3, 3.0, 6.9, 3.7, 10.4, 2.4, 2.1, 0.1, 0.6, 1.3, 0.0, 11.5],  # United Kingdom
}
# Where each Reference Model category goes among the ten waste types. "Other
# biowaste" is biodegradable waste a country did not call food or garden; the IPCC
# groups other organic putrescible waste with garden waste (2006 Guidelines, Vol.5
# Ch.3, Table 3.3), so it goes to green. The model has no rubber category; any rubber
# sits in its "other".
ERM_TO_WASTE_TYPE = {
    "food": "food",
    "garden": "green",
    "other_biowaste": "green",
    "wood": "wood",
    "paper_cardboard": "paper_cardboard",
    "textiles": "textiles",
    "glass": "glass",
    "metals": "metal",
    "plastics": "plastic",
    "weee": "other",
    "rubble_soil": "other",
    "batteries": "other",
    "hazardous": "other",
    "fines": "other",
    "inerts": "other",
    "other": "other",
}
# Rows of WASTE_FRACTIONS_COUNTRY whose cited source says they describe waste
# generated (checked 2026-11-11), for countries the Reference Model does not cover.
# They are read from that table, not copied. Bulgaria and Sweden are generated rows
# too, but the Reference Model covers them. Left out: Moldova (IPCC mixed columns
# from two surveys) and Russia (plastics dropped, and its inventory does not say what
# waste the mix describes). Most other rows are surveys of waste generated or
# collected, often one city's, and were not checked.
GENERATED_ROWS_FROM_IPCC_TABLE = {
    "GHA": "Ghana NIR 2015: composition of the municipal waste generated in 2012",
    "ZWE": "Zimbabwe Third National Communication 2018: solid waste generated in 2007, mean of 11 cities",
}
# Brazil's national mix serves both tables: Brazil recycles and composts little, so the
# waste collected is close to the waste landfilled. Abrelpe 2020, as printed in the
# national plan (Planares 2022, annex to Decreto 11.043, pp.18-19, Grafico 3): about
# 200 municipal studies of the waste collected, weighted by income band. Its organic
# 45.3 (food, green waste and wood) is split 85.9/12.2/1.9 as measured in Minas Gerais
# in 2015 (FEAM, 170 municipalities, Tabela 7); its textiles 5.6 include leather and
# rubber; other is multilayer packaging 1.4 and rejects 15.5, mostly sanitary waste.
BRAZIL_ABRELPE_2020 = [38.90, 5.53, 0.87, 10.4, 5.6, 16.8, 2.3, 2.7, 0.0, 16.9]
BRAZIL_ABRELPE_2020_SOURCE = (
    "Abrelpe 2020 via Planares 2022 (Decreto 11.043 annex, Grafico 3): waste collected, "
    "about 200 municipal studies; organics split by FEAM Minas Gerais 2015"
)

# Generated mixes from national sources, in percent and WASTE_TYPES order, each
# checked against its source (2026-11-11). Where a source lumps organics, the lump
# is in food unless the source or a named study splits it.
WASTE_FRACTIONS_GENERATED_OWN = {
    "BRA": (BRAZIL_ABRELPE_2020, BRAZIL_ABRELPE_2020_SOURCE),
    "CHE": (
        [22.5, 17.2, 0.0, 26.2, 2.3, 7.0, 1.9, 7.3, 0.0, 15.6],
        "BAFU waste-bag survey 2022 (Table 8) applied to the 321 kg a person burned, plus "
        "the 350 kg separately collected (BAFU, Abfallmengen und Recycling 2022). The 159 kg "
        "of separately collected biogenic waste is split 26.9/69.8 food/garden as in BAFU's "
        "green-waste study 2022/23.",
    ),
    "DZA": (
        [53.6, 0.0, 0.0, 6.8, 4.5, 15.3, 1.7, 1.0, 0.9, 16.2],
        "Algeria National Waste Agency, household waste characterisation 2018/2019 "
        "(Figure 14): collected household waste in four wilayas, four seasons. Organic is "
        "lumped; nappies (11.8) are other.",
    ),
    "HKG": (
        [21.4, 1.4, 1.5, 23.5, 2.7, 16.5, 18.6, 1.6, 0.2, 12.8],
        "Hong Kong EPD, Waste Statistics for 2022: MSW landfilled (Plates 2.8-2.9) plus "
        "recovered (Plates 3.1, 3.3). Metal is mostly 885 kt of recovered ferrous scrap.",
    ),
    "PER": (
        [52.4, 3.6, 0.0, 8.2, 1.1, 11.5, 3.1, 2.9, 0.5, 16.5],
        "Peru MINAM SIGERSOL 2023, composition of household waste generated (open data, "
        "1,891 districts by tonnage). Sanitary waste, toilet paper included, is other.",
    ),
    "USA": (
        [21.6, 12.1, 6.2, 23.1, 5.8, 12.2, 8.8, 4.2, 3.1, 2.9],
        "US EPA, Advancing Sustainable Materials Management: 2018 Tables and Figures, "
        "Table 1: generation before recycling, composting, combustion or landfill.",
    ),
    "ZMB": (
        [51.0, 0.0, 0.0, 6.0, 4.0, 14.0, 9.0, 4.0, 0.0, 12.0],
        "TNO for CTCN 2022, circular-economy roadmap for Zambia, baseline (Figure 5): 90 "
        "household samples in Lusaka, Kitwe and Livingstone, 2021. Organic is lumped.",
    ),
}
WASTE_FRACTIONS_GENERATED_COUNTRY = pd.concat(
    [
        pd.DataFrame.from_dict(ERM_2015_COMPOSITION, orient="index", columns=list(ERM_2015_COLUMNS))
        .T.groupby(ERM_TO_WASTE_TYPE).sum().T
        .reindex(columns=list(WASTE_TYPES), fill_value=0.0),
        WASTE_FRACTIONS_COUNTRY.loc[list(GENERATED_ROWS_FROM_IPCC_TABLE)].reindex(columns=list(WASTE_TYPES)),
        pd.DataFrame.from_dict(
            {iso3: shares for iso3, (shares, _) in WASTE_FRACTIONS_GENERATED_OWN.items()},
            orient="index",
            columns=list(WASTE_TYPES),
        ),
    ]
).sort_index()
WASTE_FRACTIONS_GENERATED_SOURCES = {
    **{iso3: ERM_2015_SOURCE for iso3 in ERM_2015_COMPOSITION},
    **{iso3: f"IPCC 2019 Table 2A.2, from the {source}" for iso3, source in GENERATED_ROWS_FROM_IPCC_TABLE.items()},
    **{iso3: source for iso3, (_, source) in WASTE_FRACTIONS_GENERATED_OWN.items()},
}

# Rows of WASTE_FRACTIONS_COUNTRY whose cited source says they describe waste sent to
# landfill (checked 2026-11-11). They are read from that table, not copied. Left out:
# inventory rows that their inventory calls generated (Bulgaria, Moldova, Russia,
# Sweden, Zimbabwe), whose numbers are not in the inventory cited (Germany, the
# Netherlands), or whose inventory could not be read (Turkiye, Lithuania, Slovenia);
# rows only inferred to be disposed (Australia, Portugal, Denmark); and three rows
# replaced below by their sources read again: New Zealand (MfE 2020), Latvia (IPCC put
# its inventory's 47.9% organic waste into "other", so food shows 0) and Italy
# (corrected in the 2023 reissue).
DISPOSED_ROWS_FROM_IPCC_TABLE = {
    "CHE": "Switzerland NIR: municipal waste going to landfill, 2010 onward; its plastic includes other inert waste",
    "CZE": "Czechia NIR: municipal waste in landfills, from landfill surveys in 2001 and 2005-09",
    "FRA": "France NIR (2019 edition): waste stored in non-hazardous landfills, 2010",
    "GBR": (
        "UK NIR 2018: mixed municipal waste (EWC 20 03 01) sorted at landfills in England "
        "and Wales in 2010-11 (Resource Futures WR1003); unchanged in the UK NID 2026, "
        "Annex Table A 5.1.61"
    ),
    "HRV": "Croatia NIR: mixed municipal waste (EWC 20 03 01) sent to landfill, 2015-16",
    "IRL": "Ireland NIR 2018: waste landfilled, 2016",
    "ISL": "Iceland NIR: waste landfilled at Alfsnes (Sorpa samples); plastic, metal and glass are in other",
    "LUX": "Luxembourg NIR: mixed residual municipal waste sent to landfill",
    "POL": "Poland NIR: municipal waste landfilled, from facility reports",
    "USA": "US NIR 2018: EPA Facts and Figures 2014, municipal waste landfilled by material",
}
# Disposed mixes from national sources and inventories, in percent and WASTE_TYPES
# order, each checked against its source (2026-11-11).
WASTE_FRACTIONS_DISPOSED_OWN = {
    "BRA": (BRAZIL_ABRELPE_2020, BRAZIL_ABRELPE_2020_SOURCE + "; collected waste, little diverted"),
    "CHL": (
        [57.6, 0.0, 0.0, 10.3, 0.0, 10.8, 2.0, 3.2, 0.0, 16.2],
        "ImplementaSur for MMA 2019, Grafico 2 (from SUBDERE 2018): household and similar "
        "waste collected, 2017; about 1% is diverted. Organic is lumped. Built from a "
        "survey of municipalities, not a sort.",
    ),
    "HKG": (
        [29.7, 1.7, 1.9, 20.2, 3.5, 21.3, 2.2, 1.9, 0.0, 17.7],
        "Hong Kong EPD, Waste Statistics for 2022, Plates 2.8-2.9: MSW disposed of at landfills.",
    ),
    "LVA": (
        [47.90, 0.0, 2.11, 6.40, 3.35, 8.54, 2.36, 20.64, 0.0, 8.69],
        "Latvia NIR 2017, Table 7.7 (from Virsma 2011): waste sampled at the four largest "
        "landfills. Organic 47.9 includes hygiene waste and is not split; textiles include "
        "rubber. Glass 20.64 rests on Daibe samples of 35-62% glass, which look doubtful. "
        "IPCC put the organic into other.",
    ),
    "NZL": (
        [9.0, 5.7, 12.6, 5.9, 5.0, 8.3, 3.5, 1.8, 2.1, 46.1],
        "NZ Ministry for the Environment 2020, national average composition of waste "
        "disposed of to Class 1 landfills, 2018 (Table 3.1). Includes construction waste; "
        "other holds rubble 20.1, sanitary paper 2.5 and sewage sludge 1.9.",
    ),
    "PAN": (
        [33.0, 0.0, 2.1, 13.7, 6.3, 17.2, 4.5, 3.0, 0.1, 20.1],
        "Panama AAUD, national waste plan 2017-2027, Tabla 8: household waste sampled at 31 "
        "disposal sites, 2016-17. Organic is lumped; tissue and nappies (9.4) are other.",
    ),
    "TTO": (
        [20.6, 11.8, 0.0, 18.0, 6.4, 17.4, 2.8, 5.5, 0.0, 17.6],
        "SWMCOL 2023, Trinidad waste characterisation, final results: unsorted waste at the "
        "four landfills, 2022-23. Beverage containers split by weight; sanitary textiles, "
        "construction waste and composites are other.",
    ),
    "AUT": (
        [35.2, 4.8, 0.0, 12.0, 6.0, 10.0, 3.0, 4.0, 0.0, 24.0],
        "Austria NID 2025 (Umweltbundesamt REP-0964), Table 319, 2008 column: residual "
        "waste landfilled untreated, in its last year. The printed shares sum to 99. "
        "Biogenic components (40) are split 88.1/11.9 food/garden, as measured in the "
        "Upper Austria residual-waste analysis 2018/19; composites (10), hygiene "
        "products (8), minerals (3), residual fraction (2) and hazardous waste (1) are other.",
    ),
    "ESP": (
        [37.27, 7.07, 2.02, 16.68, 10.62, 13.95, 3.43, 4.95, 0.0, 4.01],
        "Spain NID 2026, Annex V, Tabla AV.18, 2012-2024: mixed waste not collected "
        "separately (residuos masa) that goes to landfill. Metal is ferrous 2.86 plus "
        "non-ferrous 0.57; textiles include sanitary textiles.",
    ),
    "ITA": (
        [21.9, 5.6, 1.6, 23.9, 3.0, 11.8, 2.3, 6.4, 0.0, 23.5],
        "IPCC 2019 Table 2A.2 as reissued in July 2023, Italy, from the Italy NIR 2018. "
        "The 2019 printing, which WASTE_FRACTIONS_COUNTRY keeps, had food 12.6, paper "
        "39.2 and plastic 27.6.",
    ),
}
WASTE_FRACTIONS_DISPOSED_COUNTRY = pd.concat(
    [
        WASTE_FRACTIONS_COUNTRY.loc[list(DISPOSED_ROWS_FROM_IPCC_TABLE)].reindex(columns=list(WASTE_TYPES)),
        pd.DataFrame.from_dict(
            {iso3: shares for iso3, (shares, _) in WASTE_FRACTIONS_DISPOSED_OWN.items()},
            orient="index",
            columns=list(WASTE_TYPES),
        ),
    ]
).sort_index()
WASTE_FRACTIONS_DISPOSED_SOURCES = {
    **{iso3: f"IPCC 2019 Table 2A.2, from the {source}" for iso3, source in DISPOSED_ROWS_FROM_IPCC_TABLE.items()},
    **{iso3: source for iso3, (_, source) in WASTE_FRACTIONS_DISPOSED_OWN.items()},
}


def waste_composition_by_basis(iso3, basis):
    """A country's generated or disposed mix, as fractions summing to 1, or None.

    ``basis`` is "generated" (all municipal waste, before recycling, composting or
    burning) or "disposed" (the waste that reaches a landfill or dump). Returns None
    when the country has no row of that kind, so the caller chooses its own fallback.
    The row's source is in WASTE_FRACTIONS_GENERATED_SOURCES or
    WASTE_FRACTIONS_DISPOSED_SOURCES.

    Nothing in SWEET calls this yet: waste_composition_for() serves every path.
    """
    tables = {
        "generated": WASTE_FRACTIONS_GENERATED_COUNTRY,
        "disposed": WASTE_FRACTIONS_DISPOSED_COUNTRY,
    }
    if basis not in tables:
        raise ValueError(f"basis must be 'generated' or 'disposed', not {basis!r}")
    table = tables[basis]
    if iso3 not in table.index:
        return None
    row = table.loc[iso3, :]
    return row / row.sum()


REGION_LOOKUP = {
    "China": "Eastern Asia",
    "Japan": "Eastern Asia",
    "South Korea": "Eastern Asia",
    "Mongolia": "Central Asia",
    "North Korea": "Eastern Asia",
    "Bangladesh": "Southern Asia",
    "India": "Southern Asia",
    "Nepal": "Southern Asia",
    "Sri Lanka": "Southern Asia",
    "Pakistan": "Southern Asia",
    "Brunei Darussalam": "South-Eastern Asia",
    "Cambodia": "South-Eastern Asia",
    "Indonesia": "South-Eastern Asia",
    "Laos": "South-Eastern Asia",
    "Malaysia": "South-Eastern Asia",
    "Myanmar": "South-Eastern Asia",
    "Philippines": "South-Eastern Asia",
    "Singapore": "South-Eastern Asia",
    "Thailand": "South-Eastern Asia",
    "Afghanistan": "Central Asia",
    "Kazakhstan": "Central Asia",
    "Tajikistan": "Central Asia",
    "Turkmenistan": "Central Asia",
    "Kyrgyzstan": "Central Asia",
    "Uzbekistan": "Central Asia",
    "Turkiye": "Western Asia",
    "Armenia": "Western Asia",
    "Georgia": "Western Asia",
    "Azerbaijan": "Western Asia",
    "Saudi Arabia": "Western Asia",
    "Iran": "Southern Asia",
    "Iraq": "Western Asia",
    "Syria": "Western Asia",
    "Lebanon": "Western Asia",
    "Israel": "Western Asia",
    "Kuwait": "Western Asia",
    "Jordan": "Western Asia",
    "Yemen": "Western Asia",
    "Oman": "Western Asia",
    "United Arab Emirates": "Western Asia",
    "Qatar": "Western Asia",
    "Bahrain": "Western Asia",
    "Egypt": "Northern Africa",
    "Libya": "Northern Africa",
    "Tunisia": "Northern Africa",
    "Algeria": "Northern Africa",
    "Morocco": "Northern Africa",
    "Sudan": "Northern Africa",
    "South Sudan": "Northern Africa",
    "Western Sahara": "Northern Africa",
    "Eritrea": "Eastern Africa",
    "Ethiopia": "Eastern Africa",
    "Somalia": "Eastern Africa",
    "Djibouti": "Eastern Africa",
    "Uganda": "Eastern Africa",
    "Kenya": "Eastern Africa",
    "Rwanda": "Eastern Africa",
    "Burundi": "Eastern Africa",
    "Senegal": "Western Africa",
    "The Gambia": "Western Africa",
    "Guinea-Bissau": "Western Africa",
    "Guinea": "Western Africa",
    "Sierra Leone": "Western Africa",
    "Liberia": "Western Africa",
    "Cote d'Ivoire": "Western Africa",
    "Ghana": "Western Africa",
    "Togo": "Western Africa",
    "Benin": "Western Africa",
    "Nigeria": "Western Africa",
    "Mali": "Western Africa",
    "Burkina Faso": "Western Africa",
    "Niger": "Western Africa",
    "Chad": "Middle Africa",
    "Central African Republic": "Middle Africa",
    "Cameroon": "Middle Africa",
    "Congo": "Middle Africa",
    "Angola": "Middle Africa",
    "Zambia": "Middle Africa",
    "Gabon": "Middle Africa",
    "Malawi": "Eastern Africa",
    "Namibia": "Southern Africa",
    "Botswana": "Southern Africa",
    "Zimbabwe": "Southern Africa",
    "Mozambique": "Southern Africa",
    "Madagascar": "Southern Africa",
    "South Africa": "Southern Africa",
    "Lesotho": "Southern Africa",
    "Eswatini": "Southern Africa",
    "Comoros": "Eastern Africa",
    "Bulgaria": "Eastern Europe",
    "Croatia": "Southern Europe",
    "Serbia": "Southern Europe",
    "Montenegro": "Southern Europe",
    "Kosovo": "Southern Europe",
    "Bosnia and Herzegovina": "Southern Europe",
    "Albania": "Southern Europe",
    "Czechia": "Eastern Europe",
    "Slovakia": "Eastern Europe",
    "Slovenia": "Southern Europe",
    "Romania": "Eastern Europe",
    "Russia": "Eastern Europe",
    "Ukraine": "Eastern Europe",
    "Belarus": "Eastern Europe",
    "Latvia": "Eastern Europe",
    "Lithuania": "Eastern Europe",
    "Estonia": "Eastern Europe",
    "Poland": "Eastern Europe",
    "Hungary": "Eastern Europe",
    "Moldova": "Eastern Europe",
    "Denmark": "Northern Europe",
    "Finland": "Northern Europe",
    "Sweden": "Northern Europe",
    "Norway": "Northern Europe",
    "Iceland": "Northern Europe",
    "Cyprus": "Western Asia",
    "Greece": "Southern Europe",
    "Italy": "Southern Europe",
    "Malta": "Southern Europe",
    "Spain": "Southern Europe",
    "Portugal": "Southern Europe",
    "Austria": "Western Europe",
    "Belgium": "Western Europe",
    "Netherlands": "Western Europe",
    "France": "Western Europe",
    "Germany": "Western Europe",
    "Ireland": "Western Europe",
    "Luxembourg": "Western Europe",
    "Switzerland": "Western Europe",
    "United Kingdom": "Western Europe",
    "The Bahamas": "Caribbean",
    "Cuba": "Caribbean",
    "Dominican Republic": "Caribbean",
    "Saint Lucia": "Caribbean",
    "Costa Rica": "Central America",
    "Guatemala": "Central America",
    "Belize": "Central America",
    "Panama": "Central America",
    "El Salvador": "Central America",
    "Argentina": "South America",
    "Bolivia": "South America",
    "Brazil": "South America",
    "Chile": "South America",
    "Colombia": "South America",
    "Ecuador": "South America",
    "Paraguay": "South America",
    "Peru": "South America",
    "Uruguay": "South America",
    "Venezuela": "South America",
    "Canada": "North America",
    "Mexico": "Central America",
    "United States": "North America",
    "American Samoa": "Rest of Oceania",
    "Australia": "Australia and New Zealand",
    "New Zealand": "Australia and New Zealand",
    "Fiji": "Rest of Oceania",
    "Papua New Guinea": "Rest of Oceania",
    "Bhutan": "Southern Asia",
    "Egypt": "Northern Africa",
    "Equatorial Guinea": "Middle Africa",
    "Honduras": "Central America",
    "Croatia": "Southern Europe",
    "Haiti": "Caribbean",
    "Isle of Man": "Western Europe",
    "Iran": "Southern Asia",
    "Kyrgyzstan": "Central Asia",
    "Kiribati": "Rest of Oceania",
    "Moldova": "Eastern Europe",
    "Maldives": "Southern Asia",
    "Marshall Islands": "Rest of Oceania",
    "North Macedonia": "Southern Europe",
    "Northern Mariana Islands": "Rest of Oceania",
    "Mauritania": "Western Africa",
    "Nicaragua": "Central America",
    "Palau": "Rest of Oceania",
    "Palestine": "Western Asia",
    "Solomon Islands": "Rest of Oceania",
    "Slovakia": "Eastern Europe",
    "Timor-Leste": "South-Eastern Asia",
    "Tonga": "Rest of Oceania",
    "Tuvalu": "Rest of Oceania",
    "Tanzania": "Eastern Africa",
    "United States": "North America",
    "Venezuela": "South America",
    "Vietnam": "South-Eastern Asia",
    "Vanuatu": "Rest of Oceania",
    "Samoa": "Rest of Oceania",
    "Yemen": "Western Asia",
    "Congo, The Democratic Republic of the": "Middle Africa",
    "Micronesia": "Rest of Oceania",
    "Guernsey": "Western Europe",
    "Luxembourg": "Western Europe",
    "Jersey": "Western Europe",
    "Taiwan": "Eastern Asia",
    "Hong Kong": "Eastern Asia",
    "Macau": "Eastern Asia",
    "Aruba": "Caribbean",
    "Curacao": "Caribbean",
    "Anguilla": "Caribbean",
    "Aland Islands": "Northern Europe",
    "Andorra": "Southern Europe",
    "French Southern and Antarctic Lands": "Southern Africa",
    "Saint Barthelemy": "Caribbean",
    "Cook Islands": "Rest of Oceania",
    "Cabo Verde": "Western Africa",
    "Christmas Island": "Rest of Oceania",
    "Monaco": "Western Europe",
    "Montserrat": "Caribbean",
    "Malta": "Southern Europe",
    "Niue": "Rest of Oceania",
    "South Georgia and the South Sandwich Islands": "South America",
    "Saint Martin (French part)": "Caribbean",
    "Sint Maarten (Dutch part)": "Caribbean",
    "Svalbard and Jan Mayen Islands": "Northern Europe",
    "Tokelau": "Rest of Oceania",
    "Vatican City": "Southern Europe",
    "Antigua and Barbuda": "Caribbean",
    "Bouvet Island": "Rest of Oceania",
    "Cocos (Keeling) Islands": "Rest of Oceania",
    "Falkland Islands": "South America",
    "Faroe Islands": "Northern Europe",
    "Guadeloupe": "Caribbean",
    "French Guiana": "South America",
    "Guam": "Rest of Oceania",
    "Heard Island and McDonald Islands": "Rest of Oceania",
    "British Indian Ocean Territory": "Southern Asia",
    "Saint Kitts and Nevis": "Caribbean",
    "Liechtenstein": "Western Europe",
    "Nauru": "Rest of Oceania",
    "Martinique": "Caribbean",
    "Pitcairn Islands": "Rest of Oceania",
    "Puerto Rico": "Caribbean",
    "Mayotte": "Eastern Africa",
    "New Caledonia": "Rest of Oceania",
    "Norfolk Island": "Rest of Oceania",
    "Reunion": "Eastern Africa",
    "San Marino": "Southern Europe",
    "Saint Pierre and Miquelon": "North America",
    "Saint Vincent and the Grenadines": "Caribbean",
    "Sao Tome and Principe": "Middle Africa",
    "Turks and Caicos Islands": "Caribbean",
    "Trinidad and Tobago": "Caribbean",
    "Virgin Islands, British": "Caribbean",
    "Virgin Islands, U.S.": "Caribbean",
    "Wallis and Futuna": "Rest of Oceania",
    "French Polynesia": "Rest of Oceania",
    "Saint Helena, Ascension and Tristan da Cunha": "Southern Africa",
    "US Minor Islands": "Rest of Oceania",
    "Bonaire, Sint Eustatius and Saba": "Caribbean",
    "Antigua and Barbuda": "Caribbean",
    "Grenada": "Caribbean",
    "Barbados": "Caribbean",
    "Jamaica": "Caribbean",
    "Suriname": "South America",
    "Dominica": "Caribbean",
    "Seychelles": "Eastern Africa",
    "Cayman Islands": "Caribbean",
    "Guyana": "South America",
    "Bermuda": "Caribbean",
    "Greenland": "North America",
    "Gibraltar": "Southern Europe",
    "Mauritius": "Eastern Africa",
    "Antarctica": "South America",
}
REGION_LOOKUP_ISO3 = {}
for country in REGION_LOOKUP:
    iso3 = COUNTRY_TO_ISO3[country]
    REGION_LOOKUP_ISO3[iso3] = REGION_LOOKUP[country]
# tonnes/cap/yr: IPCC 2019 Refinement, Vol. 5 Ch. 2, Table 2.1 (Updated)
MSW_PER_CAPITA_DEFAULTS = {
    "Australia and New Zealand": 0.6,
    "Caribbean": 0.78,
    "Central America": 0.58,
    "Central Asia": 0.34,
    "Eastern Africa": 0.29,
    "Eastern Asia": 0.48,
    "Eastern Europe": 0.37,
    "Middle Africa": 0.19,
    "North America": 0.96,
    "Northern Africa": 0.41,
    "Northern Europe": 0.48,
    "Rest of Oceania": (1.18 + 1.35)
    / 2,  # Average of Melanesia and Polynesia IPCC defaults
    "South America": 0.43,
    "South-Eastern Asia": 0.46,
    "Southern Africa": 0.33,
    "Southern Asia": 0.5,
    "Southern Europe": 0.47,
    "Western Africa": 0.18,
    "Western Asia": 0.69,
    "Western Europe": 0.59,
}
MSW_PER_CAPITA_DEFAULTS = {
    key: (value / 365) * 1000 for key, value in MSW_PER_CAPITA_DEFAULTS.items()
}  # convert from tons/year to kg/day
# tonnes/cap/yr: IPCC 2019 Refinement, Vol. 5 Ch. 2, Table 2A.1 (Updated), 2010 column
MSW_PER_CAPITA_COUNTRY = {
    "Tajikistan": 0.32,
    "Turkmenistan": 0.36,
    "China": 0.37,
    "Japan": 0.35,
    "Mongolia": 0.24,
    "South Korea": 0.35,
    "Brunei Darussalam": 0.32,
    "Indonesia": 0.19,
    "Laos": 0.26,
    "Malaysia": 0.55,
    "Myanmar": 0.16,
    "Philippines": 0.18,
    "Singapore": 1.28,
    "Thailand": 0.64,
    "Vietnam": 0.53,
    "Bangladesh": 0.18,
    "Bhutan": 0.53,
    "India": 0.12,
    "Iran": 0.06,
    "Maldives": 0.91,
    "Nepal": 0.04,
    "Pakistan": 0.31,
    "Sri Lanka": 1.86,
    "Armenia": 0.25,
    "Bahrain": 0.4,
    "Cyprus": 0.69,
    "Georgia": 0.62,
    "Israel": 0.62,
    "Jordan": 0.38,
    "Kuwait": 3.05,
    "Lebanon": 0.43,
    "Oman": 0.26,
    "Qatar": 1.25,
    "Saudi Arabia": 0.47,
    "Palestine": 0.38,
    "Syria": 0.50,
    "Turkiye": 0.41,
    "United Arab Emirates": 0.61,
    "Algeria": 0.44,
    "Egypt": 0.5,
    "Morocco": 0.53,
    "Sudan": 0.29,
    "Tunisia": 0.30,
    "Burundi": 0.20,
    "Comoros": 0.81,
    "Eritrea": 0.18,
    "Ethiopia": 0.11,
    "Kenya": 0.11,
    "Madagascar": 0.29,
    "Malawi": 0.18,
    "Mauritius": 0.31,
    "Mozambique": 0.05,
    "Reunion": 0.69,
    "Rwanda": 0.19,
    "Seychelles": 1.09,
    "Uganda": 0.12,
    "Tanzania": 0.09,
    "Zambia": 0.08,
    "Zimbabwe": 0.19,
    "Angola": 0.18,
    "Cameroon": 0.28,
    "Central African Republic": 0.18,
    "Chad": 0.18,
    "Congo": 0.18,
    "Congo, The Democratic Republic of the": 0.18,
    "Gabon": 0.16,
    "Sao Tome and Principe": 0.18,
    "Botswana": 0.38,
    "Lesotho": 0.18,
    "Namibia": 0.18,
    "South Africa": 0.73,
    "Eswatini": 0.19,
    "Benin": 0.20,
    "Burkina Faso": 0.19,
    "Cabo Verde": 0.18,
    "Cote d'Ivoire": 0.18,
    "The Gambia": 0.19,
    "Ghana": 0.03,
    "Mali": 0.24,
    "Mauritania": 0.18,
    "Niger": 0.18,
    "Nigeria": 0.20,
    "Senegal": 0.19,
    "Sierra Leone": 0.16,
    "Togo": 0.19,
    "Belarus": 0.38,
    "Bulgaria": 0.55,
    "Czechia": 0.32,
    "Hungary": 0.40,
    "Poland": 0.32,
    "Romania": 0.31,
    "Russia": 0.34,
    "Slovakia": 0.32,
    "Denmark": 0.76,
    "Estonia": 0.31,
    "Finland": 0.47,
    "Iceland": 0.48,
    "Ireland": 0.62,
    "Latvia": 0.32,
    "Lithuania": 0.40,
    "Norway": 0.47,
    "Sweden": 0.44,
    "United Kingdom": 0.51,
    "Bosnia and Herzegovina": 0.33,
    "Croatia": 0.38,
    "Greece": 0.53,
    "Italy": 0.55,
    "Malta": 0.6,
    "Montenegro": 0.54,
    "Portugal": 0.52,
    "Serbia": 0.36,
    "Slovenia": 0.49,
    "Spain": 0.51,
    "North Macedonia": 0.35,
    "Austria": 0.56,
    "Belgium": 0.46,
    "France": 0.53,
    "Germany": 0.60,
    "Luxembourg": 0.68,
    "Netherlands": 0.57,
    "Switzerland": 0.71,
    "Anguilla": 1.10,
    "Antigua and Barbuda": 1.39,
    "The Bahamas": 1.19,
    "Barbados": 1.73,
    "Cuba": 0.3,
    "Dominica": 0.32,
    "Dominican Republic": 0.43,
    "Grenada": 0.99,
    "Guadeloupe": 0.60,
    "Haiti": 0.37,
    "Jamaica": 0.07,
    "Saint Kitts and Nevis": 1.99,
    "Saint Lucia": 0.25,
    "Saint Vincent and the Grenadines": 0.35,
    "Trinidad and Tobago": 0.58,
    "Belize": 1.05,
    "Costa Rica": 0.5,
    "El Salvador": 0.41,
    "Guatemala": 0.73,
    "Honduras": 0.53,
    "Mexico": 0.34,
    "Nicaragua": 0.4,
    "Panama": 0.44,
    "Argentina": 0.37,
    "Bolivia": 0.12,
    "Brazil": 0.31,
    "Chile": 0.35,
    "Colombia": 0.35,
    "Ecuador": 0.41,
    "French Guiana": 0.37,
    "Guyana": 1.95,
    "Paraguay": 0.08,
    "Peru": 0.37,
    "Suriname": 0.50,
    "Uruguay": 0.04,
    "Venezuela": 0.42,
    "Bermuda": 1.3,
    "Canada": 0.85,
    "United States": 0.74,
    "Australia": 0.61,
    "New Zealand": 0.58,
    "Fiji": 0.77,
    "Solomon Islands": 1.57,
    "Vanuatu": 1.2,
    "Tonga": 1.35,
    "Hong Kong": 0.93,
    "Macao": 0.62,
}

MSW_PER_CAPITA_COUNTRY = {
    key: (value / 365) * 1000 for key, value in MSW_PER_CAPITA_COUNTRY.items()
}  # convert from tons/year to kg/day
MSW_PER_CAPITA_COUNTRY = {
    COUNTRY_TO_ISO3[country]: value for country, value in MSW_PER_CAPITA_COUNTRY.items()
}
MSW_PER_CAPITA_CITY = {"Hong Kong": 0.93, "Macao": 0.62}
MSW_PER_CAPITA_CITY = {
    key: (value / 365) * 1000 for key, value in MSW_PER_CAPITA_CITY.items()
}  # convert from tons/year to kg/day
K_DEFAULTS = {
    "Dry": {
        "food": 0.1,
        "diapers": 0.1,
        "green": 0.05,
        "paper_cardboard": 0.02,
        "textiles": 0.02,
        "wood": 0.01,
        "rubber": 0.01,
    },
    "Moderately Dry": {
        "food": 0.18,
        "diapers": 0.18,
        "green": 0.09,
        "paper_cardboard": 0.036,
        "textiles": 0.036,
        "wood": 0.018,
        "rubber": 0.018,
    },
    "Moderately Wet": {
        "food": 0.26,
        "diapers": 0.26,
        "green": 0.12,
        "paper_cardboard": 0.048,
        "textiles": 0.048,
        "wood": 0.024,
        "rubber": 0.024,
    },
    "Wet": {
        "food": 0.34,
        "diapers": 0.34,
        "green": 0.15,
        "paper_cardboard": 0.06,
        "textiles": 0.06,
        "wood": 0.03,
        "rubber": 0.03,
    },
    "Very Wet": {
        "food": 0.4,
        "diapers": 0.4,
        "green": 0.17,
        "paper_cardboard": 0.07,
        "textiles": 0.07,
        "wood": 0.035,
        "rubber": 0.035,
    },
}


# K_DEFAULTS = pd.DataFrame(K_DEFAULTS).T
# Function to get precipitation zone from annual rainfall
def get_precipitation_zone(rainfall):
    # Unit is mm
    if rainfall < 500:
        return "Dry"
    elif rainfall < 1000:
        return "Moderately Dry"
    elif rainfall < 1500:
        return "Moderately Wet"
    elif rainfall < 2000:
        return "Wet"
    else:
        return "Very Wet"


L_0 = {
    "food": 70,
    "diapers": 112,
    "green": 93,
    "paper_cardboard": 186,
    "textiles": 112,
    "wood": 200,
    "rubber": 100,
}
OXIDATION_FACTOR = {
    "with_lfg": {
        **oxidation.OX_WITH_CAPTURE,
        "remediated_to_landfill": oxidation.OX_REMEDIATED_TO_LANDFILL,
    },
    "without_lfg": {
        **oxidation.OX_NO_CAPTURE,
        # Upgraded to a landfill, but without capture: a landfill's value.
        "remediated_to_landfill": oxidation.OX_NO_CAPTURE["landfill"],
    },
}

# t CH4 per tonne digested (0.26 kg per short ton, EPA WARM AD chapter, 100% food
# waste, via the SWEET Excel). Methane, unlike the compost factor, which is CO2e.
# The Excel notes it leaves out methane leakage from the AD plant itself.
# decision: diversion-emission-factors
MEF_ANAEROBIC = 0.26 / 1000 * SHORT_TONS_PER_TONNE
CH4_TO_CO2E = GWP100_CH4
GAS_CAPTURE_EFFICIENCY = gas_capture.GAS_CAPTURE_EFFICIENCY

# Fugitive CH4 from composting, in t CO2e per short ton of fresh feedstock (EPA
# WARM, Composting chapter, after Amlinger et al. 2008), via the SWEET Excel
# (v4.0.2 and v5.0, Assumptions, "Methane Emission Factor-Composting").
COMPOST_EF_FOOD = 0.0055
COMPOST_EF_GREEN = 0.0139
# The Excel's "30% mass reduction from evaporation losses to produce compost
# feedstock": the factor applies to the 70% left.
COMPOST_MASS_AFTER_EVAPORATION = 0.7


def compost_emission_factor(food, green):
    """Compost emission factor, in t CO2e per tonne composted -- not methane.

    The food and green factors weighted by the food/green split, converted from
    per short ton to per tonne, on the mass left after evaporation. Neither
    multiplier converts methane to CO2e: ``City.estimate_diversion_emissions``
    adds it without the x28 it gives anaerobic digestion, and
    ``City.sum_landfill_emissions`` divides the sum by ``GWP100_CH4``. As methane
    this is about 0.2 kg CH4/t for a typical split, against IPCC 2006's 4 g CH4/kg
    wet default.

    ``food`` and ``green`` are shares (any common scale), as scalars or Series.
    The caller handles a zero sum, as each did before this was one function.
    """
    return (
        COMPOST_EF_FOOD * food / (food + green)
        + COMPOST_EF_GREEN * green / (food + green)
    ) * SHORT_TONS_PER_TONNE * COMPOST_MASS_AFTER_EVAPORATION


LANDFILL_DEFAULT_REGIONS = set(
    [
        "Eastern Asia",
        "Eastern Europe",
        "North America",
        "Northern Europe",
        "Southern Europe",
        "Western Europe",
    ]
)
# These numbers need additional review.
# Does this mean...waste that isn't diverted? But also is landfilled, as opposed to untracked?
# These are from IPCC. SWEET has Central and Southern Asia, while IPCC has south central and western; using south central for western here.
# Africa is a single average and rest of oceania is from aus/nz
# IPCC 2019 Table 2.1 (Updated) gives Central Asia and Rest of Oceania no split. They have no
# row here (they used to be filled with 100% dumped), so a place there with no split of its own
# falls through to site_type_defaults, the rule every other unknown site type uses.
FRACTION_OPEN_DUMPED = {
    "Australia and New Zealand": 0.0,
    "Caribbean": 0.03,
    "Central America": 0.13,
    "Eastern Africa": 0.98,
    "Eastern Asia": 0.0,
    "Eastern Europe": 0.0,
    "Middle Africa": 0.95,
    "North America": 0.0,
    "Northern Africa": 0.79,
    "Northern Europe": 0.0,
    "South America": 0.43,
    "Southern Europe": 0.0,
    "Western Africa": 0.0,
    "Western Asia": 0.11,
    "Western Europe": 0.0,
}
FRACTION_LANDFILLED = {
    "Australia and New Zealand": 0.69,
    "Caribbean": 0.78,
    "Central America": 0.62,
    "Eastern Africa": 0.0,
    "Eastern Asia": 0.23,
    "Eastern Europe": 0.71,
    "Middle Africa": 0.0,
    "North America": 0.22,
    "Northern Africa": 0.17,
    "Northern Europe": 0.47,
    "South America": 0.40,
    "Southern Europe": 0.76,
    "Western Africa": 0.64,
    "Western Asia": 0.68,
    "Western Europe": 0.08,
}
FRACTION_INCINERATED = {
    "Australia and New Zealand": 0.04,
    "Caribbean": 0.0,
    "Central America": 0.0,
    "Eastern Africa": 0.0,
    "Eastern Asia": 0.24,
    "Eastern Europe": 0.06,
    "Middle Africa": 0.0,
    "North America": 0.26,
    "Northern Africa": 0.0,
    "Northern Europe": 0.20,
    "South America": 0.0,
    "Central Asia": 0.0,  # np.nan,
    "South-Eastern Asia": 0.0,  # np.nan,
    "Southern Africa": 0.0,  # np.nan,
    "Southern Europe": 0.04,
    "Western Africa": 0.0,
    "Western Asia": 0.08,
    "Western Europe": 0.40,
    "Southern Asia": 0.0,  # np.nan
}
FRACTION_COMPOSTED = {
    "Australia and New Zealand": 0.0,
    "Caribbean": 0.01,
    "Central America": 0.0,
    "Eastern Africa": 0.01,
    "Eastern Asia": 0.0,
    "Eastern Europe": 0.04,
    "Middle Africa": 0.0,
    "North America": 0.13,
    "Northern Africa": 0.0,
    "Northern Europe": 0.09,
    "Rest of Oceania": 0.0,
    "South America": 0.0,
    "Central Asia": 0.0,  # np.nan
    "South-Eastern Asia": 0.0,  # np.nan
    "Southern Africa": 0.0,  # np.nan
    "Southern Europe": 0.03,
    "Western Africa": 0.0,
    "Western Asia": 0.01,
    "Western Europe": 0.21,
    "Southern Asia": 0.0,  # np.nan
}
# Includes recycling...sometimes, seems like junk. Also, don't try adding this stuff to 100.
FRACTION_UNSPECIFIED = {
    "Australia and New Zealand": 0.27,
    "Caribbean": 0.18,
    "Central America": 0.25,
    "Eastern Africa": 0.01,
    "Eastern Asia": 0.52,
    "Eastern Europe": 0.19,
    "Middle Africa": 0.05,
    "North America": 0.38,
    "Northern Africa": 0.04,
    "Northern Europe": 0.24,
    "Rest of Oceania": 0.0,  # np.nan
    "South America": 0.18,
    "Central Asia": 0.0,  # np.nan
    "South-Eastern Asia": 0.0,  # np.nan
    "Southern Africa": 0.0,  # np.nan
    "Southern Europe": 0.17,
    "Western Africa": 0.36,
    "Western Asia": 0.12,
    "Western Europe": 0.31,
    "Southern Asia": 0.0,  # np.nan
}
FRACTION_OPEN_DUMPED_COUNTRY = {
    "Japan": 0.0,
    "South Korea": 0.0,
    "Singapore": 0.0,
    "Armenia": 0.0,
    "Cyprus": 0.0,
    "Israel": 0.0,
    "Jordan": 0.0,
    "Kuwait": 0.0,
    "Lebanon": 0.37,
    "Palestine": 0.0,
    "Syria": 0.6,
    "Turkiye": 0.0,
    "Algeria": 0.97,
    "Morocco": 0.95,
    "Tunisia": 0.45,
    "Madagascar": 0.96,
    "Mauritius": 0.98,
    "Uganda": 1.0,
    "Cameroon": 0.95,
    "Niger": 0.0,
    "Bulgaria": 0.0,
    "Czechia": 0.0,
    "Hungary": 0.0,
    "Poland": 0.0,
    "Romania": 0.0,
    "Slovakia": 0.0,
    "Denmark": 0.0,
    "Estonia": 0.0,
    "Finland": 0.0,
    "Iceland": 0.0,
    "Ireland": 0.0,
    "Latvia": 0.0,
    "Lithuania": 0.0,
    "Norway": 0.0,
    "Sweden": 0.0,
    "United Kingdom": 0.0,
    "Bosnia and Herzegovina": 0.0,
    "Croatia": 0.0,
    "Greece": 0.0,
    "Italy": 0.0,
    "Malta": 0.0,
    "Montenegro": 0.0,
    "Portugal": 0.0,
    "Serbia": 0.0,
    "Slovenia": 0.0,
    "Spain": 0.0,
    "North Macedonia": 0.0,
    "Austria": 0.0,
    "Belgium": 0.0,
    "France": 0.0,
    "Germany": 0.0,
    "Luxembourg": 0.0,
    "Netherlands": 0.0,
    "Switzerland": 0.0,
    "Anguilla": 0.0,
    "Antigua and Barbuda": 0.0,
    "Cuba": 0.0,
    "Dominica": 0.0,
    "Grenada": 0.0,
    "Haiti": 0.24,
    "Jamaica": 0.0,
    "Saint Kitts and Nevis": 0.0,
    "Saint Lucia": 0.0,
    "Saint Vincent and the Grenadines": 0.0,
    "Trinidad and Tobago": 0.06,
    "Belize": 0.0,
    "Costa Rica": 0.22,
    "Guatemala": 0.0,
    "Mexico": 0.0,
    "Nicaragua": 0.34,
    "Panama": 0.2,
    "Chile": 0.0,
    "Colombia": 0.54,
    "Guyana": 0.37,
    "Paraguay": 0.42,
    "Peru": 0.19,
    "Suriname": 1.0,
    "Uruguay": 0.32,
    "Venezuela": 0.59,
    "Bermuda": 0.0,
    "Canada": 0.0,
    "United States": 0.0,
    "Australia": 0.0,
    "New Zealand": 0.0,
    "Nigeria": 1.0,
    # decision: china-treatment-split-2020
    # China: urban domestic waste, 2020 (China Statistical Yearbook 2021): 235.1 Mt collected,
    # 77.7 Mt sanitary landfill, 146.1 Mt incineration, 10.7 Mt other (taken as composting).
    "China": 0.0,
}
FRACTION_OPEN_DUMPED_COUNTRY = {
    COUNTRY_TO_ISO3[country]: value
    for country, value in FRACTION_OPEN_DUMPED_COUNTRY.items()
}
FRACTION_LANDFILLED_COUNTRY = {
    "Japan": 0.01,
    "South Korea": 0.18,
    "Singapore": 0.03,
    "Armenia": 1.0,
    "Cyprus": 0.86,
    "Israel": 0.89,
    "Jordan": 0.85,
    "Kuwait": 0.75,
    "Lebanon": 0.46,
    "Palestine": 0.29,
    "Syria": 0.23,
    "Turkiye": 0.84,
    "Algeria": 0.0,
    "Morocco": 0.01,
    "Tunisia": 0.5,
    "Madagascar": 0.0,
    "Mauritius": 0.0,
    "Uganda": 0.0,
    "Cameroon": 0.0,
    "Niger": 0.64,
    "Bulgaria": 0.74,
    "Czechia": 0.65,
    "Hungary": 0.7,
    "Poland": 0.62,
    "Romania": 0.76,
    "Slovakia": 0.77,
    "Denmark": 0.03,
    "Estonia": 0.66,
    "Finland": 0.45,
    "Iceland": 0.72,
    "Ireland": 0.53,
    "Latvia": 0.91,
    "Lithuania": 0.86,
    "Norway": 0.06,
    "Sweden": 0.01,
    "United Kingdom": 0.46,
    "Bosnia and Herzegovina": 0.82,
    "Croatia": 0.94,
    "Greece": 0.83,
    "Italy": 0.46,
    "Malta": 0.91,
    "Montenegro": 0.88,
    "Portugal": 0.62,
    "Serbia": 0.71,
    "Slovenia": 0.57,
    "Spain": 0.62,
    "North Macedonia": 1.0,
    "Austria": 0.03,
    "Belgium": 0.02,
    "France": 0.31,
    "Germany": 0.0,
    "Luxembourg": 0.18,
    "Netherlands": 0.02,
    "Switzerland": 0.0,
    "Anguilla": 1.0,
    "Antigua and Barbuda": 1.0,
    "Cuba": 0.84,
    "Dominica": 1.0,
    "Grenada": 0.9,
    "Haiti": 0.0,
    "Jamaica": 1.0,
    "Saint Kitts and Nevis": 1.0,
    "Saint Lucia": 1.0,
    "Saint Vincent and the Grenadines": 0.85,
    "Trinidad and Tobago": 0.0,
    "Belize": 1.0,
    "Costa Rica": 0.72,
    "Guatemala": 0.22,
    "Mexico": 0.96,
    "Nicaragua": 0.28,
    "Panama": 0.56,
    "Chile": 1.0,
    "Colombia": 0.46,
    "Guyana": 0.59,
    "Paraguay": 0.44,
    "Peru": 0.66,
    "Suriname": 0.0,
    "Uruguay": 0.03,
    "Venezuela": 0.0,
    "Bermuda": 0.12,
    "Canada": 0.0,
    "United States": 0.54,
    "Australia": 0.52,
    "New Zealand": 0.85,
    "Nigeria": 0.0,
    # decision: china-treatment-split-2020
    # China: urban domestic waste, 2020 (China Statistical Yearbook 2021): 235.1 Mt collected,
    # 77.7 Mt sanitary landfill, 146.1 Mt incineration, 10.7 Mt other (taken as composting).
    "China": 0.33,
}
FRACTION_LANDFILLED_COUNTRY = {
    COUNTRY_TO_ISO3[country]: value
    for country, value in FRACTION_LANDFILLED_COUNTRY.items()
}


def disposal_split_for(iso3, region, income_id=None):
    """Default disposal split for a city with no landfill data of its own.

    Returns the shares of disposed waste sent to ``landfill_w_capture``,
    ``landfill_wo_capture`` and ``dumpsite``, summing to 1. The country's row is
    used when it sends waste to a landfill or a dump, else the region's. A place
    with neither is all landfill where a site of unknown type is assumed a
    sanitary landfill (``site_type_defaults.landfill_is_default``, Climate TRACE's
    rule: high income, or a region or country it names), and all dumpsite
    elsewhere. ``income_id`` is the country's World Bank income group, from the
    caller; SWEET holds no income table, so without one only region and named
    countries decide.

    Southern Asia, South-Eastern Asia and Southern Africa have no regional row
    (the other regional tables carry them as ``0.0  # np.nan``), so their
    countries without a row of their own take that fallback. Canada's, Germany's
    and Switzerland's rows are all zeros, so they take their region's, which is
    landfill only.

    The country's share of landfilled waste that goes to landfills with gas capture
    (``landfill_capture``) is then moved to ``landfill_w_capture``.

    This is the split ``City.load_andre_params`` gives a cities-table row with no
    landfill data, so a Custom Location starts from the same split as a mapped
    city in the same country.
    """
    for key, dumped, landfilled in (
        (iso3, FRACTION_OPEN_DUMPED_COUNTRY, FRACTION_LANDFILLED_COUNTRY),
        (region, FRACTION_OPEN_DUMPED, FRACTION_LANDFILLED),
    ):
        dumpsite = dumped.get(key, 0.0)
        landfill = landfilled.get(key, 0.0)
        total = dumpsite + landfill
        if total > 0:
            # decision: default-landfill-capture-share
            return landfill_capture.with_default_capture(
                {
                    "landfill_w_capture": 0.0,
                    "landfill_wo_capture": landfill / total,
                    "dumpsite": dumpsite / total,
                },
                iso3,
                income_id,
            )
    # Imported here: site_type_defaults imports this module.
    from SWEET_python.site_type_defaults import landfill_is_default

    landfills = landfill_is_default(iso3, income_id)
    return landfill_capture.with_default_capture(
        {
            "landfill_w_capture": 0.0,
            "landfill_wo_capture": 1.0 if landfills else 0.0,
            "dumpsite": 0.0 if landfills else 1.0,
        },
        iso3,
        income_id,
    )


FRACTION_INCINERATED_COUNTRY = {
    "Japan": 0.76,
    "South Korea": 0.22,
    "Singapore": 0.4,
    "Armenia": 0.0,
    "Cyprus": 0.0,
    "Israel": 0.0,
    "Jordan": 0.0,
    "Kuwait": 0.0,
    "Lebanon": 0.0,
    "Palestine": 0.69,
    "Syria": 0.0,
    "Turkiye": 0.0,
    "Algeria": 0.0,
    "Morocco": 0.0,
    "Tunisia": 0.0,
    "Madagascar": 0.0,
    "Mauritius": 0.0,
    "Uganda": 0.0,
    "Cameroon": 0.0,
    "Niger": 0.0,
    "Bulgaria": 0.0,
    "Czechia": 0.15,
    "Hungary": 0.1,
    "Poland": 0.0,
    "Romania": 0.0,
    "Slovakia": 0.11,
    "Denmark": 0.48,
    "Estonia": 0.0,
    "Finland": 0.22,
    "Iceland": 0.08,
    "Ireland": 0.04,
    "Latvia": 0.0,
    "Lithuania": 0.0,
    "Norway": 0.5,
    "Sweden": 0.51,
    "United Kingdom": 0.13,
    "Bosnia and Herzegovina": 0.0,
    "Croatia": 0.0,
    "Greece": 0.0,
    "Italy": 0.17,
    "Malta": 0.0,
    "Montenegro": 0.0,
    "Portugal": 0.19,
    "Serbia": 0.0,
    "Slovenia": 0.01,
    "Spain": 0.09,
    "North Macedonia": 0.0,
    "Austria": 0.35,
    "Belgium": 0.4,
    "France": 0.34,
    "Germany": 0.37,
    "Luxembourg": 0.36,
    "Netherlands": 0.49,
    "Switzerland": 0.5,
    "Anguilla": 0.0,
    "Antigua and Barbuda": 0.0,
    "Cuba": 0.0,
    "Dominica": 0.0,
    "Grenada": 0.0,
    "Haiti": 0.0,
    "Jamaica": 0.0,
    "Saint Kitts and Nevis": 0.0,
    "Saint Lucia": 0.0,
    "Saint Vincent and the Grenadines": 0.0,
    "Trinidad and Tobago": 0.0,
    "Belize": 0.0,
    "Costa Rica": 0.72,
    "Guatemala": 0.0,
    "Mexico": 0.0,
    "Nicaragua": 0.0,
    "Panama": 0.0,
    "Chile": 0.0,
    "Colombia": 0.0,
    "Guyana": 0.0,
    "Paraguay": 0.0,
    "Peru": 0.0,
    "Suriname": 0.0,
    "Uruguay": 0.0,
    "Venezuela": 0.0,
    "Bermuda": 0.68,
    "Canada": 0.0,
    "United States": 0.12,
    "Australia": 0.08,
    "New Zealand": 0.0,
    # decision: china-treatment-split-2020
    # China: urban domestic waste, 2020 (China Statistical Yearbook 2021): 235.1 Mt collected,
    # 77.7 Mt sanitary landfill, 146.1 Mt incineration, 10.7 Mt other (taken as composting).
    "China": 0.62,
}
FRACTION_INCINERATED_COUNTRY = {
    COUNTRY_TO_ISO3[country]: value
    for country, value in FRACTION_INCINERATED_COUNTRY.items()
}
FRACTION_COMPOSTED_COUNTRY = {
    "Japan": 0.0,
    "South Korea": 0.0,
    "Singapore": 0.0,
    "Armenia": 0.0,
    "Cyprus": 0.0,
    "Israel": 0.0,
    "Jordan": 0.0,
    "Kuwait": 0.0,
    "Lebanon": 0.08,
    "Palestine": 0.0,
    "Syria": 0.04,
    "Turkiye": 0.01,
    "Algeria": 0.01,
    "Morocco": 0.0,
    "Tunisia": 0.0,
    "Madagascar": 0.04,
    "Mauritius": 0.0,
    "Uganda": 0.0,
    "Cameroon": 0.0,
    "Niger": 0.0,
    "Bulgaria": 0.0,
    "Czechia": 0.02,
    "Hungary": 0.04,
    "Poland": 0.07,
    "Romania": 0.1,
    "Slovakia": 0.03,
    "Denmark": 0.18,
    "Estonia": 0.08,
    "Finland": 0.13,
    "Iceland": 0.05,
    "Ireland": 0.04,
    "Latvia": 0.01,
    "Lithuania": 0.02,
    "Norway": 0.16,
    "Sweden": 0.14,
    "United Kingdom": 0.15,
    "Bosnia and Herzegovina": 0.0,
    "Croatia": 0.01,
    "Greece": 0.02,
    "Italy": 0.12,
    "Malta": 0.0,
    "Montenegro": 0.0,
    "Portugal": 0.07,
    "Serbia": 0.0,
    "Slovenia": 0.02,
    "Spain": 0.12,
    "North Macedonia": 0.0,
    "Austria": 0.32,
    "Belgium": 0.21,
    "France": 0.17,
    "Germany": 0.17,
    "Luxembourg": 0.19,
    "Netherlands": 0.24,
    "Switzerland": 0.17,
    "Anguilla": 0.0,
    "Antigua and Barbuda": 0.0,
    "Cuba": 0.11,
    "Dominica": 0.0,
    "Grenada": 0.0,
    "Haiti": 0.0,
    "Jamaica": 0.0,
    "Saint Kitts and Nevis": 0.0,
    "Saint Lucia": 0.0,
    "Saint Vincent and the Grenadines": 0.0,
    "Trinidad and Tobago": 0.0,
    "Belize": 0.0,
    "Costa Rica": 0.0,
    "Guatemala": 0.0,
    "Mexico": 0.0,
    "Nicaragua": 0.0,
    "Panama": 0.0,
    "Chile": 0.0,
    "Colombia": 0.0,
    "Guyana": 0.0,
    "Paraguay": 0.0,
    "Peru": 0.0,
    "Suriname": 0.0,
    "Uruguay": 0.0,
    "Venezuela": 0.0,
    "Bermuda": 0.18,
    "Canada": 0.12,
    "United States": 0.08,
    "Australia": 0.0,
    "New Zealand": 0.0,
    # decision: china-treatment-split-2020
    # China: urban domestic waste, 2020 (China Statistical Yearbook 2021): 235.1 Mt collected,
    # 77.7 Mt sanitary landfill, 146.1 Mt incineration, 10.7 Mt other (taken as composting).
    "China": 0.05,
}
FRACTION_COMPOSTED_COUNTRY = {
    COUNTRY_TO_ISO3[country]: value
    for country, value in FRACTION_COMPOSTED_COUNTRY.items()
}
FRACTION_UNSPECIFIED_COUNTRY = {
    "Japan": 0.22,
    "South Korea": 0.61,
    "Singapore": 0.57,
    "Armenia": 0.0,
    "Cyprus": 0.14,
    "Israel": 0.11,
    "Jordan": 0.15,
    "Kuwait": 0.25,
    "Lebanon": 0.09,
    "Palestine": 0.02,
    "Syria": 0.13,
    "Turkiye": 0.16,
    "Algeria": 0.02,
    "Morocco": 0.04,
    "Tunisia": 0.05,
    "Madagascar": 0.0,
    "Mauritius": 0.02,
    "Uganda": 0.0,
    "Cameroon": 0.05,
    "Niger": 0.36,
    "Bulgaria": 0.26,
    "Czechia": 0.18,
    "Hungary": 0.16,
    "Poland": 0.31,
    "Romania": 0.14,
    "Slovakia": 0.09,
    "Denmark": 0.31,
    "Estonia": 0.26,
    "Finland": 0.2,
    "Iceland": 0.15,
    "Ireland": 0.4,
    "Latvia": 0.09,
    "Lithuania": 0.12,
    "Norway": 0.28,
    "Sweden": 0.34,
    "United Kingdom": 0.26,
    "Bosnia and Herzegovina": 0.18,
    "Croatia": 0.05,
    "Greece": 0.15,
    "Italy": 0.25,
    "Malta": 0.09,
    "Montenegro": 0.12,
    "Portugal": 0.11,
    "Serbia": 0.29,
    "Slovenia": 0.4,
    "Spain": 0.18,
    "North Macedonia": 0.0,
    "Austria": 0.3,
    "Belgium": 0.37,
    "France": 0.18,
    "Germany": 0.46,
    "Luxembourg": 0.27,
    "Netherlands": 0.25,
    "Switzerland": 0.34,
    "Anguilla": 0.0,
    "Antigua and Barbuda": 0.0,
    "Cuba": 0.04,
    "Dominica": 0.0,
    "Grenada": 0.1,
    "Haiti": 0.76,
    "Jamaica": 0.0,
    "Saint Kitts and Nevis": 0.0,
    "Saint Lucia": 0.0,
    "Saint Vincent and the Grenadines": 0.15,
    "Trinidad and Tobago": 0.94,
    "Belize": 0.0,
    "Costa Rica": 0.06,
    "Guatemala": 0.78,
    "Mexico": 0.04,
    "Nicaragua": 0.38,
    "Panama": 0.24,
    "Chile": 0.0,
    "Colombia": 0.0,
    "Guyana": 0.04,
    "Paraguay": 0.14,
    "Peru": 0.15,
    "Suriname": 0.0,
    "Uruguay": 0.66,
    "Venezuela": 0.41,
    "Bermuda": 0.02,
    "Canada": 0.88,
    "United States": 0.26,
    "Australia": 0.4,
    "New Zealand": 0.15,
    # decision: china-treatment-split-2020
    # China: urban domestic waste, 2020 (China Statistical Yearbook 2021): 235.1 Mt collected,
    # 77.7 Mt sanitary landfill, 146.1 Mt incineration, 10.7 Mt other (taken as composting).
    "China": 0.0,
}
FRACTION_UNSPECIFIED_COUNTRY = {
    COUNTRY_TO_ISO3[country]: value
    for country, value in FRACTION_UNSPECIFIED_COUNTRY.items()
}

GROWTH_RATE_COUNTRY = {
    "ABW": 0.3935,
    "AFE": 2.7121,
    "AFG": 2.9404,
    "AFW": 2.6266,
    "AGO": 3.5315,
    "ALB": -0.4573,
    "AND": -0.2629,
    "ARB": 2.1754,
    "ARE": 3.1905,
    "ARG": 0.7752,
    "ARM": -0.1771,
    "ASM": -1.1123,
    "ATG": 0.7366,
    "AUS": 1.4728,
    "AUT": 0.645,
    "AZE": 0.9037,
    "BDI": 3.0374,
    "BEL": 0.6272,
    "BEN": 2.8191,
    "BFA": 2.7308,
    "BGD": 0.9139,
    "BGR": -1.028,
    "BHR": 2.0814,
    "BHS": 0.687,
    "BIH": -1.4093,
    "BLR": -0.2495,
    "BLZ": 1.9563,
    "BMU": 0.1262,
    "BOL": 1.4346,
    "BRA": 0.6758,
    "BRB": 0.2109,
    "BRN": 1.2559,
    "BTN": 0.8928,
    "BWA": 1.5706,
    "CAF": 0.9211,
    "CAN": 1.2564,
    "CEB": -0.3214,
    "CHE": 0.9844,
    "CHI": 0.4473,
    "CHL": 1.0339,
    "CHN": 0.4141,
    "CIV": 2.4883,
    "CMR": 2.8215,
    "COD": 3.3255,
    "COG": 2.6253,
    "COL": 1.1933,
    "COM": 2.0085,
    "CPV": 0.2249,
    "CRI": 0.9021,
    "CSS": 0.7565,
    "CUB": -0.1759,
    "CUW": 0.0499,
    "CYM": 2.3423,
    "CYP": 1.3756,
    "CZE": 0.2817,
    "DEU": 0.1192,
    "DJI": 1.6782,
    "DMA": -0.2484,
    "DNK": 0.5281,
    "DOM": 1.1138,
    "DZA": 1.8782,
    "EAP": 0.6251,
    "EAR": 1.3217,
    "EAS": 0.5798,
    "ECA": 0.6289,
    "ECS": 0.2977,
    "ECU": 1.3778,
    "EGY": 1.9231,
    "EMU": 0.2075,
    "ERI": 1.3124,
    "ESP": 0.2994,
    "EST": 0.1889,
    "ETH": 2.7143,
    "EUU": 0.1266,
    "FCS": 2.2651,
    "FIN": 0.3205,
    "FJI": 0.1319,
    "FRA": 0.3848,
    "FRO": 0.788,
    "FSM": 0.3027,
    "GAB": 2.8745,
    "GBR": 0.6647,
    "GEO": -0.1877,
    "GHA": 2.191,
    "GIB": 1.5832,
    "GIN": 2.5055,
    "GMB": 2.6125,
    "GNB": 2.458,
    "GNQ": 3.476,
    "GRC": -0.466,
    "GRD": 0.3646,
    "GRL": 0.0684,
    "GTM": 1.7353,
    "GUM": 0.0143,
    "GUY": 0.6726,
    "HIC": 0.4357,
    "HKG": 0.5549,
    "HND": 1.8727,
    "HPC": 2.8217,
    "HRV": -0.7802,
    "HTI": 1.3084,
    "HUN": -0.3136,
    "IBD": 0.863,
    "IBT": 1.2077,
    "IDA": 2.1954,
    "IDB": 2.0965,
    "IDN": 1.0362,
    "IDX": 2.2453,
    "IMN": 0.1048,
    "IND": 1.1424,
    "INX": 0.0,
    "IRL": 1.1231,
    "IRN": 1.2129,
    "IRQ": 2.8941,
    "ISL": 1.5077,
    "ISR": 1.8926,
    "ITA": -0.0123,
    "JAM": 0.2633,
    "JOR": 3.3649,
    "JPN": -0.1997,
    "KAZ": 1.4393,
    "KEN": 2.2459,
    "KGZ": 1.9684,
    "KHM": 1.4229,
    "KIR": 1.5641,
    "KNA": -0.0241,
    "KOR": 0.3401,
    "KWT": 3.9406,
    "LAC": 0.94,
    "LAO": 1.4673,
    "LBN": 1.0385,
    "LBR": 2.3681,
    "LBY": 0.9826,
    "LCA": 0.3854,
    "LCN": 0.884,
    "LDC": 2.3751,
    "LIC": 2.7233,
    "LIE": 0.7771,
    "LKA": 0.4276,
    "LMC": 1.4854,
    "LMY": 1.2558,
    "LSO": 1.1024,
    "LTE": 0.5083,
    "LTU": -0.6902,
    "LUX": 2.0841,
    "LVA": -0.9405,
    "MAC": 1.7004,
    "MAF": -2.0188,
    "MAR": 1.1664,
    "MCO": 1.3242,
    "MDA": -1.0956,
    "MDG": 2.6431,
    "MDV": 2.945,
    "MEA": 1.9057,
    "MEX": 1.0502,
    "MHL": -2.0892,
    "MIC": 1.093,
    "MKD": -0.4943,
    "MLI": 3.0837,
    "MLT": 2.0909,
    "MMR": 0.7614,
    "MNA": 1.7927,
    "MNE": -0.0245,
    "MNG": 1.8386,
    "MNP": -1.4528,
    "MOZ": 2.9063,
    "MRT": 3.0337,
    "MUS": 0.0775,
    "MWI": 2.7325,
    "MYS": 1.5879,
    "NAC": 0.6941,
    "NAM": 2.5366,
    "NCL": 0.8527,
    "NER": 3.5369,
    "NGA": 2.4352,
    "NIC": 1.3398,
    "NLD": 0.5594,
    "NOR": 0.9552,
    "NPL": 0.6339,
    "NRU": 1.2161,
    "NZL": 1.3848,
    "OED": 0.5489,
    "OMN": 4.5121,
    "OSS": 1.2166,
    "PAK": 1.7259,
    "PAN": 1.5991,
    "PER": 1.1291,
    "PHL": 1.4044,
    "PLW": -0.3851,
    "PNG": 2.4176,
    "POL": -0.2795,
    "PRE": 2.8222,
    "PRI": -1.1019,
    "PRK": 0.429,
    "PRT": 0.0067,
    "PRY": 1.3428,
    "PSE": 2.4048,
    "PSS": 1.242,
    "PST": 0.3176,
    "PYF": 0.302,
    "QAT": 3.5806,
    "ROU": -0.4741,
    "RUS": 0.0519,
    "RWA": 2.3371,
    "SAS": 1.2185,
    "SAU": 2.2672,
    "SDN": 2.6423,
    "SEN": 2.7288,
    "SGP": 1.2214,
    "SLB": 3.1026,
    "SLE": 2.3887,
    "SLV": 0.3022,
    "SMR": 0.1695,
    "SOM": 3.0602,
    "SRB": -0.7153,
    "SSA": 2.6774,
    "SSD": 1.5498,
    "SSF": 2.6774,
    "SST": 1.1461,
    "STP": 1.8636,
    "SUR": 1.0414,
    "SVK": 0.0533,
    "SVN": 0.2775,
    "SWE": 0.8929,
    "SWZ": 0.7674,
    "SXM": 1.7434,
    "SYC": 0.9809,
    "SYR": 0.5073,
    "TCA": 3.4282,
    "TCD": 3.4648,
    "TEA": 0.6276,
    "TEC": 0.2822,
    "TGO": 2.5052,
    "THA": 0.366,
    "TJK": 2.3373,
    "TKM": 2.1483,
    "TLA": 0.9156,
    "TLS": 1.9148,
    "TMN": 1.7854,
    "TON": -0.1758,
    "TSA": 1.2185,
    "TSS": 2.6774,
    "TTO": 0.3063,
    "TUN": 0.9703,
    "TUR": 1.2091,
    "TUV": -0.4546,
    "TZA": 3.0224,
    "UGA": 3.1168,
    "UKR": -1.5113,
    "UMC": 0.6887,
    "URY": 0.1663,
    "USA": 0.627,
    "UZB": 1.7413,
    "VCT": -0.6198,
    "VEN": -0.0346,
    "VGB": 2.5664,
    "VIR": -0.2335,
    "VNM": 1.0643,
    "VUT": 2.2837,
    "WLD": 1.101,
    "WSM": 0.8813,
    "XKX": -0.1541,
    "YEM": 2.9873,
    "ZAF": 1.4321,
    "ZMB": 3.0665,
    "ZWE": 1.5557,
}


# %%
# for key in dicts check if in the csv
# for name in iso3 check if in the region lookup

# The names these tables had before they were UPPER_CASE. Climate TRACE imports
# region_lookup_iso3, waste_composition_for, waste_fraction_defaults,
# landfill_default_regions, gas_capture_efficiency and oxidation_factor, and
# WasteMAP imports waste_fractions_country and country_to_iso3, so they stay as
# aliases to the same objects. New code uses the UPPER_CASE names.
country_to_iso3 = COUNTRY_TO_ISO3
waste_fraction_defaults = WASTE_FRACTION_DEFAULTS
waste_fractions_country = WASTE_FRACTIONS_COUNTRY
region_lookup = REGION_LOOKUP
region_lookup_iso3 = REGION_LOOKUP_ISO3
msw_per_capita_defaults = MSW_PER_CAPITA_DEFAULTS
msw_per_capita_country = MSW_PER_CAPITA_COUNTRY
msw_per_capita_city = MSW_PER_CAPITA_CITY
k_defaults = K_DEFAULTS
oxidation_factor = OXIDATION_FACTOR
mef_anaerobic = MEF_ANAEROBIC
ch4_to_co2e = CH4_TO_CO2E
gas_capture_efficiency = GAS_CAPTURE_EFFICIENCY
landfill_default_regions = LANDFILL_DEFAULT_REGIONS
fraction_open_dumped = FRACTION_OPEN_DUMPED
fraction_landfilled = FRACTION_LANDFILLED
fraction_incinerated = FRACTION_INCINERATED
fraction_composted = FRACTION_COMPOSTED
fraction_unspecified = FRACTION_UNSPECIFIED
fraction_open_dumped_country = FRACTION_OPEN_DUMPED_COUNTRY
fraction_landfilled_country = FRACTION_LANDFILLED_COUNTRY
fraction_incinerated_country = FRACTION_INCINERATED_COUNTRY
fraction_composted_country = FRACTION_COMPOSTED_COUNTRY
fraction_unspecified_country = FRACTION_UNSPECIFIED_COUNTRY
growth_rate_country = GROWTH_RATE_COUNTRY


# countries = set(pd.read_csv(current_dir / 'iso3.csv')['name'].to_list())
# isos = set(pd.read_csv(current_dir / 'iso3.csv')['iso3'].to_list())
# for c in REGION_LOOKUP:
#     if c not in countries:
#         print(c)
# for c in countries:
#     if c not in REGION_LOOKUP:
#         print(c)

# for c in WASTE_FRACTIONS_COUNTRY.index:
#     if c not in isos:
#         print(c)

# for c in FRACTION_OPEN_DUMPED_COUNTRY:
#     if c not in isos:
#         print(c)

# for c in FRACTION_LANDFILLED_COUNTRY:
#     if c not in isos:
#         print(c)

# for c in FRACTION_INCINERATED_COUNTRY:
#     if c not in isos:
#         print(c)

# for c in FRACTION_COMPOSTED_COUNTRY:
#     if c not in isos:
#         print(c)

# for c in FRACTION_UNSPECIFIED_COUNTRY:
#     if c not in isos:
#         print(c)

# for c in MSW_PER_CAPITA_COUNTRY:
#     if c not in isos:
#         print(c)


# %%

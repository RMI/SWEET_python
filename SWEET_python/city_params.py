import json
import os
import re
import sys
import unicodedata
from collections.abc import Mapping
from pathlib import Path

sys.path.append("/app/SWEET_python/SWEET_python")
sys.path.append("/app/SWEET_python")

from geopy.extra.rate_limiter import RateLimiter
import ssl
import certifi
from pydantic import BaseModel, validator
from typing import List, Dict, Union, Any, Set, Optional
import pandas as pd
import numpy as np
import pycountry  # TODO: confirm whether this import is still needed.
from SWEET_python.class_defs import *
import copy
from geopy.geocoders import Nominatim
import asyncpg
import socket
from fastapi import HTTPException
from SWEET_python.landfill import Landfill
from SWEET_python.singapore_k import compute_singapore_k
from SWEET_python import after_diversion
import SWEET_python.defaults_2019 as defaults_2019
import SWEET_python.mcf as mcf_defaults
import SWEET_python.site_type_defaults as site_type_defaults
from SWEET_python.population import (
    average_growth_rates,
    city_population_series,
    country_population_series,
    parse_city_population,
)
import psycopg2
from psycopg2.extras import RealDictCursor
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError as SQLAlchemyOperationalError
from datetime import datetime
import time
import SWEET_python.gas_capture as gas_capture
import SWEET_python.oxidation as oxidation
from SWEET_python.constants import (
    CH4_DENSITY_KG_PER_M3,
    COMBUSTION_REJECT_RATE,
    DEFAULT_FLARE_EFFICIENCY,
    DEGRADABLE_TYPES,
    DIVERSION_ELIGIBILITY,
    GWP100_CH4,
    MODEL_START_YEAR,
    MODEL_END_YEAR,
    MODEL_YEAR_MIN,
    NEVER_CLOSES,
    NON_COMPOSTABLE_NOT_TARGETED,
    RECYCLING_YIELD,
    UNKNOWN_CLIMATE_PRECIPITATION_MM,
    UNKNOWN_CLIMATE_TEMPERATURE_C,
    UNPROCESSABLE_SHARE,
    WASTE_TYPES,
    WasteTypeSet,
)


#: Column the Climate TRACE pipeline adds to a site's rows when they come from the
#: consolidated facility table: the year each row describes. Its presence is what marks
#: rows as one per YEAR of a site, rather than the legacy input's one per SOURCE record.
ROW_YEAR_COLUMN = "row_year"

#: Optional column on a site's dated rows: the gas collection efficiency for every year
#: without a report of its own, used instead of carrying the nearest report. Climate
#: TRACE sets it to the average capture a GHGRP site's emissions and metered gas imply,
#: so the years after its last report take that average, not the last report alone.
#: Absent or blank, those years carry the nearest report, as before.
CAPTURE_FILL_COLUMN = "gas_collection_efficiency_fill"


def _carried_series(years, values, years_range, fill=None):
    """One value per model year from the years a site reported one, or None if none did.

    One distinct value is that value in every year. Several make a step series: the
    first reported value is carried back to the start of ``years_range``, each value
    forward until the next report, and the latest forward to the end. Two values in one
    year are averaged first.

    ``fill``, when given, replaces the carrying: each reported year keeps its value, and
    every other year takes ``fill``. With nothing reported, every year takes ``fill``.

    Used for rows that carry their own year (``ROW_YEAR_COLUMN``). The consolidated
    facility table's ``precise_v1`` strategy resolves gas collection efficiency and
    oxidation within each year, so a site that reports them yearly gets a series that
    follows the reports.
    """
    # na_value: a nullable column (Int64, Float64) holds pd.NA, which a plain float
    # conversion refuses.
    years = pd.to_numeric(pd.Series(years, dtype=object), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    values = pd.to_numeric(pd.Series(values, dtype=object), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    usable = ~np.isnan(years) & ~np.isnan(values)
    index = pd.Index(years_range)
    has_fill = fill is not None and not pd.isna(fill)
    if not usable.any():
        return pd.Series(float(fill), index=index) if has_fill else None
    reported = (
        pd.Series(values[usable], index=years[usable].astype(int))
        .groupby(level=0).mean().sort_index()
    )
    if has_fill:
        series = pd.Series(float(fill), index=index)
        inside = reported.index.intersection(index)
        series.loc[inside] = reported.loc[inside].to_numpy()
        return series
    if reported.nunique() == 1:
        return pd.Series(float(reported.iloc[0]), index=index)
    full = reported.reindex(reported.index.union(index)).ffill().bfill()
    return full.reindex(index).astype(float)


def _build_oxidation_series(default_value, canonical_row, time_series_rows, years_range):
    """Per-year oxidation factor for one modeled landfill, preferring per-site input
    oxidation over the type/gas-capture default.

    A site can have several input rows from independent sources. Oxidation carries no
    year of its own in the source data -- the value that varies row-to-row is the
    *emissions* year (``reported_emissions_year``), not an oxidation year -- so we use
    the site-wide mean of the available input oxidation values as a constant baseline
    across all model years, then overwrite individual years with that year's value
    (mean of any conflicting same-year rows) where an emissions year is present.

    When the site has no usable input oxidation, fall back to ``default_value`` (the
    type/gas-capture default) broadcast across all years -- i.e. the prior behaviour.
    Input values are used as-is (no clamping); e.g. a measured 0.35 passes through.

    ``time_series_rows`` is a DataFrame for multi-row sites and a Series for single-row
    sites; ``canonical_row`` is the single deduped row. Either may carry ``oxidation``.
    """
    years_index = pd.Index(years_range)
    # decision: oxidation
    series = pd.Series(float(default_value), index=years_index)

    # Assemble the site's input rows as a frame so single-row (Series) and multi-row
    # (DataFrame) sites are handled uniformly. Prefer the multi-row frame -- it holds
    # every source record -- then the single-row time_series_rows (documented Series
    # case), and finally the single canonical row.
    if isinstance(time_series_rows, pd.DataFrame):
        frame = time_series_rows
    elif isinstance(time_series_rows, pd.Series):
        frame = time_series_rows.to_frame().T
    elif isinstance(canonical_row, pd.DataFrame):
        frame = canonical_row
    elif isinstance(canonical_row, pd.Series):
        frame = canonical_row.to_frame().T
    else:
        frame = None

    # This default fallback is intentional and load-bearing for callers whose input
    # frame carries no per-year `oxidation` column -- e.g. the older city DST /
    # make_cities_table path, which predates per-year oxidation and supplies a single
    # baseline value elsewhere. The Climate TRACE sites AND cities pipelines both SELECT
    # `oxidation` into their multi-row frames (landfill_table_ops), so measured oxidation
    # IS used there; this only defaults when the column is genuinely absent. (Edge case,
    # not produced by any current caller: oxidation present only on canonical_row while a
    # DataFrame time_series_rows lacks it would be skipped here.)
    if frame is None or 'oxidation' not in frame.columns:
        return series

    ox = pd.to_numeric(frame['oxidation'], errors='coerce')
    if not ox.notna().any():
        return series  # no input oxidation -> keep the type/gas-capture default

    # Rows that carry their own year (the consolidated input): each value belongs to
    # that year, so carry the reports back and forward rather than averaging them.
    if ROW_YEAR_COLUMN in frame.columns:
        carried = _carried_series(frame[ROW_YEAR_COLUMN], ox, years_index)
        if carried is None:
            # Values, but no row with a usable year: still the site's own value, in every
            # year. The emissions-year rule below is the legacy input's, and does not get
            # to decide these rows.
            carried = pd.Series(float(ox[ox.notna()].mean()), index=years_index)
        return carried

    # 1) Site-wide mean as the full-series baseline.
    series[:] = float(ox[ox.notna()].mean())

    # 2) Overwrite individual years where an emissions year ties a value to a year.
    if 'reported_emissions_year' in frame.columns:
        yr = pd.to_numeric(frame['reported_emissions_year'], errors='coerce')
        mask = ox.notna() & yr.notna()
        if mask.any():
            per_year = pd.Series(ox[mask].to_numpy(), index=yr[mask].astype(int).to_numpy())
            per_year = per_year.groupby(level=0).mean()
            lo, hi = int(years_index.min()), int(years_index.max())
            per_year = per_year[(per_year.index >= lo) & (per_year.index <= hi)]
            if not per_year.empty:
                series.loc[per_year.index] = per_year.to_numpy()

    return series


# Site-type fallbacks for gas capture and oxidation, keyed by the site-type strings the
# `_trace` entry points carry, and shared by both via `_resolve_gas_capture` below. The
# tables live in SWEET_python.gas_capture and SWEET_python.oxidation; these names stay
# because importers read them from here. `uncertainty.py` in the TRACE pipeline mirrors
# these tables (SWEET_GAS_CAPTURE_DEFAULTS / SWEET_OXIDATION_DEFAULTS_*), so a change
# there must be made here too.
GAS_EFF_OPTIONS = gas_capture.GAS_CAPTURE_EFFICIENCY_BY_SITE_TYPE_NAME
OX_OPTIONS = oxidation.OX_OPTIONS_BY_SITE_TYPE_NAME

# How far a waste type's diversion may exceed what is generated, as a share of the city's
# waste, and still count as all of it. `mass_checker_math` accepts a diversion within
# this of the type's fraction, and `_calculate_net_masses` sets a leftover within it to 0.
# Before, the second step rejected any value below zero. Where a city incinerates all of
# a type, floating-point arithmetic leaves a few nanotonnes below zero (Osaka's paper
# -6e-11 t, Yokohama's food -9e-5 t, ~1e-10 of their waste), and `load_andre_params`
# returned with no landfills, which stopped WasteMAP's cities build.
MASS_CHECK_TOLERANCE = 1e-5


def _zero_accepted_deficits(net, total):
    """*net* with every deficit the mass check accepts set to 0.

    *net* is the leftover of each waste type after diversion: a Series of types with
    *total* the city's waste, or a DataFrame of years x types with *total* each year's
    waste. A leftover between ``-MASS_CHECK_TOLERANCE * total`` and 0 is rounding, not
    over-diversion, and becomes 0. A larger deficit stays negative, so the checks after
    this still refuse it.
    """
    if isinstance(net, pd.DataFrame):
        limit = MASS_CHECK_TOLERANCE * pd.Series(total, index=net.index).abs()
        accepted = net.lt(0) & net.ge(-limit, axis=0)
    else:
        limit = MASS_CHECK_TOLERANCE * abs(float(total))
        accepted = (net < 0) & (net >= -limit)
    return net.mask(accepted, 0.0)


def _resolve_gas_capture(flag, site_type, canonical_row, time_series_rows, years_range):
    """Gas-capture presence, oxidation default and per-year capture efficiency.

    THE RULE, which is the whole point of this function existing:
    **the boolean GATES the site-type default.** A measured
    ``gas_collection_efficiency`` wins over both; absent one, the type default
    (:data:`GAS_EFF_OPTIONS`) applies ONLY when presence is true, and presence also
    selects ``ox_cap`` vs ``ox_nocap``. A site with no recorded system is modelled at
    zero capture, and an unknown flag counts as no system -- the same "unknown means
    none" convention as the TRACE pipeline's ``mitigation_selector`` and
    ``uncertainty.recovery_and_oxidation_components``.

    WHY IT IS A FUNCTION. This logic was copied into ``site_only_estimate_trace`` and
    ``citysite_estimate_trace`` and the copies drifted: the citysite copy applied the
    type default unconditionally while still reading the flag for oxidation, so a
    Brazilian city-linked landfill was built with ``gas_capture=False`` and
    ``gas_capture_efficiency=0.6`` on the same object. That was 1,994 sites on the
    10_05_26 submission -- every city-linked asset, and nothing else. Same history as
    the MCF table, same fix: one definition, two callers.

    Returns ``(presence, oxidation_value, gas_capture_efficiency)`` where presence is a
    plain ``bool``, oxidation_value is the type default for that presence (the caller
    may still override it per-year via :func:`_build_oxidation_series`), and
    gas_capture_efficiency is a Series over ``years_range``.
    """
    # Presence. `pd.NA` is the reason this is not a bare truthiness test: `pd.NA == True`
    # is `pd.NA`, and `bool(pd.NA)` raises "boolean value of NA is ambiguous". Check
    # isna FIRST, before any comparison.
    if pd.isna(flag):
        presence = False
    elif (flag == "Yes") or (flag is True) or (flag == True):  # noqa: E712
        presence = True
    else:
        # Numeric or string-ish flags from older inputs: >0 means a system.
        try:
            presence = bool(flag == flag and flag > 0)
        except Exception:
            presence = False

    # decision: oxidation
    oxidation_value = OX_OPTIONS["ox_cap" if presence else "ox_nocap"][site_type]

    # Measured per-year capture, where the site has it. Keyed on
    # `reported_emissions_year`, so a row without one cannot be placed. Drop on BOTH
    # columns: a row can carry a reported year with no capture value, or a capture
    # value with no year.
    #
    # The all-dropped case is reachable and is not an edge case. The TRACE input query
    # selects gas_collection_efficiency independently of CH4_reported, and
    # reported_emissions_year is DERIVED from CH4_reported
    # (landfill_table_ops.py: extract_emissions_year_from_dict). A site with capture
    # data but no reported emissions therefore has no reported year at all -- and,
    # because a null CH4_reported is exactly what routes a site to 'to be modeled',
    # such a site reaches this branch rather than the reported pathway. Taking .mean()
    # of the emptied frame yielded NaN and poisoned the whole capture series; fall back
    # to the gated default instead, matching the scalar path below.
    # Rows that carry their own year (the consolidated input): the value belongs to
    # that year, whether or not the site reported CH4 in it. Keyed on the emissions
    # year below, a modelled site -- which has none -- lost its measured efficiency to
    # the type default.
    if (
        isinstance(time_series_rows, pd.DataFrame)
        and ROW_YEAR_COLUMN in time_series_rows.columns
        and 'gas_collection_efficiency' in time_series_rows.columns
    ):
        efficiency = pd.to_numeric(time_series_rows['gas_collection_efficiency'], errors='coerce')
        # A caller's value for the years without a report, where it gives one. One per
        # site; several are averaged.
        fill = None
        if CAPTURE_FILL_COLUMN in time_series_rows.columns:
            given = pd.to_numeric(time_series_rows[CAPTURE_FILL_COLUMN], errors='coerce').dropna()
            fill = float(given.mean()) if len(given) else None
        carried = _carried_series(time_series_rows[ROW_YEAR_COLUMN], efficiency, years_range, fill=fill)
        if carried is None and efficiency.notna().any():
            # A measured value on rows with no usable year is still the site's own value.
            # Falling through to the emissions-year rule below would drop it for the
            # default, which is the fault this branch exists to fix.
            carried = pd.Series(float(efficiency[efficiency.notna()].mean()), index=years_range)
        if carried is not None:
            return presence, oxidation_value, carried
        # No measured value at all: the gated default below, as for any site.

    gascap_df = None
    if isinstance(time_series_rows, pd.DataFrame):
        if time_series_rows['gas_collection_efficiency'].notna().any():
            gascap_df = time_series_rows[['reported_emissions_year', 'gas_collection_efficiency']]
            gascap_df = gascap_df.dropna(
                subset=['reported_emissions_year', 'gas_collection_efficiency']
            ).copy()
            if gascap_df.empty:
                gascap_df = None

    if gascap_df is not None:
        mean = gascap_df['gas_collection_efficiency'].mean()
        gas_capture_efficiency = pd.Series(mean, index=years_range)
        gas_capture_efficiency.loc[gascap_df['reported_emissions_year'].values] = (
            gascap_df['gas_collection_efficiency'].values
        )
        return presence, oxidation_value, gas_capture_efficiency

    # Single-row sites carry any measured value on the canonical row instead.
    value = canonical_row['gas_collection_efficiency'] if not isinstance(
        time_series_rows, pd.DataFrame
    ) else np.nan
    if pd.isna(value):
        # decision: gas-capture-efficiency
        value = GAS_EFF_OPTIONS[site_type] if presence else 0
    return presence, oxidation_value, pd.Series(value, index=years_range)


#: The city's own yearly waste, in tonnes, on a Climate TRACE city-site row (SINIR's
#: ``city_waste.msw_generated_metric_tons_per_year`` for Brazil), and its year.
CITY_WASTE_COLUMN = "city_waste_tonnes"
CITY_WASTE_YEAR_COLUMN = "city_waste_year"
#: True on a city-site row Climate TRACE adds for a year the city reported sending its
#: waste to other sites and not this one. Its % is blank, so a SWEET without this rule
#: fills it as it fills any unreported year; this one reads it as 0%.
SENT_ELSEWHERE_COLUMN = "ctf_sent_elsewhere"


def _city_sizes(citysite_rows):
    """Each city's size for splitting a shared site: ``(sizes, basis)``.

    The size is the city's own waste in tonnes when every city at the site has a
    positive figure, else its population (``basis`` is ``"waste"`` or
    ``"population"``). The two are never mixed at one site, because a share is a
    size divided by the site's sum of sizes and tonnes plus people means nothing.
    """
    cities = citysite_rows.groupby('city_id').size().index
    if CITY_WASTE_COLUMN in citysite_rows.columns:
        rows = citysite_rows
        if CITY_WASTE_YEAR_COLUMN in rows.columns:
            rows = rows.sort_values(CITY_WASTE_YEAR_COLUMN)
        waste = pd.to_numeric(rows[CITY_WASTE_COLUMN], errors='coerce')
        waste = waste.where(waste > 0).groupby(rows['city_id']).last().reindex(cities)
        if waste.notna().all():
            return waste, "waste"
    pop = (citysite_rows.sort_values('city_population_year')
                        .groupby('city_id')['city_population'].last())
    return pop.reindex(cities).fillna(0.0), "population"


def _intake_years(years_range, open_date, close_date):
    """1.0 in each year a site takes waste, from its open year through its close year; else 0.0."""
    # decision: intake-through-close-year
    accepting = pd.Series(0.0, index=years_range)
    accepting.loc[open_date:close_date] = 1.0
    return accepting


def _city_shares_of_site(citysite_rows, years_range):
    """Each city's share of a shared site's intake, per year (rows sum to 1).

    A city's weight in a year is its size (:func:`_city_sizes`) times the % of its
    waste it sent to this site that year. Weights are divided by the site's sum each
    year, so the site keeps its own intake and only its split between cities depends
    on them.

    With sizes in tonnes, a weight is the tonnes the city reports sending, which is
    what the split should follow. Population stood in for it, and collected waste
    per person in Brazil runs from about 0.2 to 1.5 kg/day between cities, so a
    small town sharing a site with a city took several times its own waste.

    A year the city reported sending its waste elsewhere (``ctf_sent_elsewhere``) is
    0%. A year it reported nothing takes its average % over the years it reported,
    those zeros included. Averaging only the years a link appears gave a city that
    switched sites 100% at both in every year outside the reports.
    """
    # decision: multi-city-site-split
    sizes, _basis = _city_sizes(citysite_rows)

    pct = pd.to_numeric(citysite_rows['ctf_percent_of_waste_sent'], errors='coerce').to_numpy()
    sent_elsewhere = _sent_elsewhere(citysite_rows)
    pct = np.where(sent_elsewhere, 0.0, pct)

    # Reported % by (year, city), as a fraction 0..1. A year's rows are averaged
    # first, so a year with more rows (one per gas-capture record) counts once.
    reports = pd.DataFrame({
        'ctf_year': citysite_rows['ctf_year'].to_numpy(),
        'city_id': citysite_rows['city_id'].to_numpy(),
        'pct': pct / 100.0,
    })

    def weights(rows):
        obs = rows.groupby(['ctf_year', 'city_id'])['pct'].mean().unstack('city_id')
        obs = obs.reindex(columns=sizes.index)
        avg_pct = obs.mean().fillna(0.0)             # over the years each link reports
        P = obs.reindex(index=years_range).fillna(avg_pct)
        return P.mul(sizes, axis=1), avg_pct.mul(sizes)   # weight_i,t = size_i * pct_i,t

    W, fill = weights(reports)

    # Which years the site takes waste does not depend on the sent-elsewhere rows:
    # it is decided from the reported rows alone, as before them, so only the split
    # between cities moves. A year every linked city reported at 0% still takes none.
    reported_W, _ = weights(reports[~sent_elsewhere])
    takes_waste = reported_W.sum(axis=1) > 0

    # A year the site takes waste but no linked city reported sending it any is split
    # as an unreported year is. Failing that, by the cities' sizes.
    # decision: site-year-no-sender
    if not fill.sum() > 0:
        fill = sizes
    no_sender = takes_waste & ~(W.sum(axis=1) > 0)
    W.loc[no_sender, :] = fill.to_numpy()
    W.loc[~takes_waste, :] = 0.0
    return W.div(W.sum(axis=1), axis=0).fillna(0.0)


def _sent_elsewhere(citysite_rows):
    """Which city-site rows Climate TRACE added for a year sent elsewhere (a bool array)."""
    if SENT_ELSEWHERE_COLUMN not in citysite_rows.columns:
        return np.zeros(len(citysite_rows), dtype=bool)
    flag = citysite_rows[SENT_ELSEWHERE_COLUMN].astype('boolean').fillna(False)
    return flag.to_numpy(dtype=bool)


#: On a Climate TRACE city-site row: the tonnes that city sends this site in each year,
#: as JSON text ``{"1970": t, ..., "2050": t}`` or a mapping. Climate TRACE builds them
#: from the city's own waste by year and its % sent here by year. Present, the site's
#: intake is the sum of its cities' tonnes and each city's share is its tonnes over that
#: sum, in place of the site's own intake and :func:`_city_shares_of_site`.
CITY_SITE_TONNES_COLUMN = "city_site_tonnes_by_year"


def site_open_and_close_years(canonical_row):
    """``(open_year, close_year)`` of a Climate TRACE site row, as both trace paths read them.

    A blank or unknown open year ("NS", "NO SABE" and similar) is 1970, and so is any
    earlier one. A blank close year is ``NEVER_CLOSES``. Climate TRACE calls this too, so
    the years it places a city's waste in are the years SWEET takes it.
    """
    open_date = canonical_row['site_open_year']
    if isinstance(open_date, str):
        if open_date[-2:] == '.0':
            open_date = int(open_date[:-2])
        # decision: open-year-unknown
        elif open_date in ['NS', 'NSNSNSNS', 'NSNS', 'NO SABE', 'NO SUPO']:
            open_date = MODEL_START_YEAR
        else:
            open_date = int(open_date)
    else:
        if pd.isna(open_date) or open_date is None:
            open_date = MODEL_START_YEAR
        else:
            open_date = int(open_date)
    # decision: waste-before-1970-is-zero
    if open_date < MODEL_START_YEAR:
        open_date = MODEL_START_YEAR
    if open_date == 20007:
        open_date = 2007
    close_date = canonical_row['site_close_year']
    if isinstance(close_date, str):
        if close_date[-2:] == '.0':
            close_date = int(close_date[:-2])
        else:
            close_date = int(close_date)
    else:
        if pd.isna(close_date) or close_date is None:
            close_date = NEVER_CLOSES
        else:
            close_date = int(close_date)
    return open_date, close_date


def site_intake_years(canonical_row, years_range):
    """1.0 in each year a Climate TRACE site row takes waste, else 0.0 (see :func:`_intake_years`)."""
    return _intake_years(years_range, *site_open_and_close_years(canonical_row))


def _tonnes_by_year(value, years_range):
    """One city's :data:`CITY_SITE_TONNES_COLUMN` value as a Series over *years_range*; ``None`` if blank.

    Blank is a missing value or text of nothing but spaces, as a CSV's empty cell reads.
    """
    if isinstance(value, str):
        if not value.strip():
            return None
        value = json.loads(value)
    if not isinstance(value, Mapping):
        return None
    tonnes = pd.Series({int(year): float(t) for year, t in value.items()}, dtype=float)
    return tonnes.reindex(list(years_range)).fillna(0.0).clip(lower=0.0)


def _city_site_tonnes(citysite_rows, years_range):
    """The tonnes each linked city sends the site, by year (years x city), or ``None``.

    ``None`` when the rows carry no :data:`CITY_SITE_TONNES_COLUMN`, or it is blank on
    every row: the site then keeps its own intake and is split by
    :func:`_city_shares_of_site`. A city is read from its first row with a value; its
    other rows (one per year and gas-capture record) carry the same series.

    A city with no value while another city at the site has one is an error: the site's
    intake is the sum over its cities, and it would leave that city out.
    """
    if isinstance(citysite_rows, pd.Series):
        citysite_rows = citysite_rows.to_frame().T
    if CITY_SITE_TONNES_COLUMN not in citysite_rows.columns:
        return None
    parsed = {}
    for city_id, value in zip(citysite_rows['city_id'], citysite_rows[CITY_SITE_TONNES_COLUMN]):
        if city_id in parsed and parsed[city_id] is not None:
            continue
        parsed[city_id] = _tonnes_by_year(value, years_range)
    missing = [city_id for city_id, tonnes in parsed.items() if tonnes is None]
    if len(missing) == len(parsed):
        return None
    if missing:
        raise ValueError(
            f"{CITY_SITE_TONNES_COLUMN} is blank for cities {missing} at a site whose other "
            "cities carry it; every linked city needs its tonnes, zeros included."
        )
    return pd.DataFrame(parsed, index=list(years_range))


# The way this model is set up is based on the unit of a City, corresponding to the City class.
# Cities can have multiple sets of CityParameters, one for each scenario.
# Sets of CityParameters can have one or more landfills, dumpsites, waste to energy, etc.
# Even for modeling a single landfill, City and CityParameters classes need to be used.
#: The UN city file behind the cities table's two growth columns (World Urbanization
#: Prospects 2018, cities over 300,000) lists places of this size and up. Below it, a
#: city's columns are the nearest listed city's, which can be another city altogether.
UN_LISTED_CITY_MIN_POPULATION = 300_000
#: A listed city's yearly growth multiplier outside this band is a data error, not a
#: city: the city's own population mixed with a larger agglomeration's (Manila City's
#: 2020-2035 rate came out at +16.9% a year).
PLAUSIBLE_CITY_GROWTH = (0.98, 1.07)


#: A site's reports from this year on are the ones averaged for its intake level.
INTAKE_AVERAGE_FROM_YEAR = 2010

#: A site is shrinking when a straight line through its reported years (the ones that
#: set its level) slopes down with p below SHRINKING_MAX_P and falls to at most
#: SHRINKING_MAX_FIT_RATIO of where it starts, over at least SHRINKING_MIN_YEARS years.
#: Such a site follows its line, not population, from its first report on.
SHRINKING_MIN_YEARS = 3
SHRINKING_MAX_P = 0.05
SHRINKING_MAX_FIT_RATIO = 0.75


def _shrinking_line(per_year):
    """``(slope, intercept)`` of a site's reported intake when it is clearly shrinking, else None.

    Ordinary least squares on one value per year. Clearly shrinking means at least
    ``SHRINKING_MIN_YEARS`` years, a downward slope with two-sided p below
    ``SHRINKING_MAX_P``, and a line that falls to at most ``SHRINKING_MAX_FIT_RATIO`` of
    its value at the first reported year by the last.
    """
    if len(per_year) < SHRINKING_MIN_YEARS:
        return None
    x = per_year.index.to_numpy(dtype=float)
    y = per_year.to_numpy(dtype=float)
    if np.ptp(x) == 0:
        return None
    # Imported here, not at the top: WasteMAP installs SWEET with --no-deps and has no
    # scipy, and only Climate TRACE's site path reaches this.
    from scipy import stats

    fit = stats.linregress(x, y)
    start = fit.intercept + fit.slope * x.min()
    end = fit.intercept + fit.slope * x.max()
    if fit.slope < 0 and fit.pvalue < SHRINKING_MAX_P and start > 0 and end <= SHRINKING_MAX_FIT_RATIO * start:
        return float(fit.slope), float(fit.intercept)
    return None


def _site_intake_series(report_years, report_tonnes, years, growth_factor, fallback_tonnes):
    """A site's yearly intake from its reported years: the projection, then the reports.

    1. One value per reported year (the mean of that year's rows), so a year reported
       twice counts once.
    2. Each year's value is moved to a common year along the population curve
       (``growth_factor``), and those are averaged. That is the average of the reports
       anchored at the years they describe, not at the latest one: an average of
       2014-2019 grown from 2019 understated a growing site's whole series by two or
       three years of growth.
    3. Every model year is that level grown by population, and each reported year is
       then overwritten with its own value.

    A clearly shrinking site (:func:`_shrinking_line`) follows its straight line instead
    between its first and last reports, never below zero: projected by population, a
    site taking less and less waste jumped back to its average after its last report.
    After its last report it keeps that report's value in every year, rather than
    following the line down to zero. Before its first report it follows population up
    to the line's value there, since a falling line climbs without limit going back.

    Reports from ``INTAKE_AVERAGE_FROM_YEAR`` on set the level when there are any.
    Undated values are averaged as they are, anchored at 2020, as before; with no
    value at all, ``fallback_tonnes``.

    ``growth_factor(years)`` gives population growth factors relative to any fixed
    year; the result doesn't depend on which.
    """
    # decision: intake-follows-population
    years = np.asarray(years)
    reports = pd.DataFrame({
        "year": pd.to_numeric(pd.Series(report_years), errors="coerce").to_numpy(dtype=float),
        "tonnes": pd.to_numeric(pd.Series(report_tonnes), errors="coerce").to_numpy(dtype=float),
    }).dropna(subset=["tonnes"])
    dated = reports.dropna(subset=["year"])
    per_year = dated.groupby(dated["year"].astype(int))["tonnes"].mean()

    if per_year.empty:
        level = reports["tonnes"].mean() if len(reports) else np.nan
        if np.isnan(level):
            level = fallback_tonnes
        series = level * growth_factor(years) / growth_factor(np.array([2020]))[0]
    else:
        basis = per_year[per_year.index >= INTAKE_AVERAGE_FROM_YEAR]
        if basis.empty:
            basis = per_year
        level = float(np.mean(basis.to_numpy() / growth_factor(basis.index.to_numpy())))
        series = level * growth_factor(years)
        # decision: shrinking-site-follows-its-line
        line = _shrinking_line(basis)
        if line is not None:
            slope, intercept = line
            first, last = int(basis.index.min()), int(basis.index.max())
            at_first = max(intercept + slope * first, 0.0)
            series = np.where(
                years < first,
                at_first * growth_factor(years) / growth_factor(np.array([first]))[0],
                np.where(years <= last, np.maximum(intercept + slope * years, 0.0), float(basis[last])),
            )

    series = np.array(series, dtype=float)
    for year, tonnes in per_year.items():
        if years[0] <= year <= years[-1]:
            series[year - years[0]] = tonnes
    return series


def _un_city_series(iso3, anchor_year, city_points):
    """The city's own UN population by year, its ends moved by its country's, or None.

    ``city_points`` ({year: people}, a mapping or its JSON text) is the UN's population
    for this city, which the caller has matched to it. Between the UN's years the city
    grows from one figure to the next; before its first year or after its last it moves
    with its country's population (population.city_population_series), as a Climate
    TRACE site near a city does. None without a usable figure, a country series or an
    anchor year: the caller then grows the city as before.
    """
    if anchor_year is None or pd.isna(anchor_year):
        return None
    return city_population_series(
        parse_city_population(city_points), country_population_series(iso3)
    )


def _city_growth(iso3, anchor_year, population, city_historic, city_future, city_points=None):
    """How a city's waste grows: ``(population_series, growth_rate_historic, growth_rate_future)``.

    A city handed its own UN population by year (``city_points``) grows along it,
    whatever its size (_un_city_series). Otherwise a UN-listed city with plausible rates
    keeps its own two rates, compounded as before, because a big city outgrows its
    country, and every other city grows with its country's population year by year
    (_country_growth). With a series, the two rates are its averages around
    ``anchor_year``, the one-number form a person reads.
    """
    # decision: population-growth
    un_city = _un_city_series(iso3, anchor_year, city_points)
    if un_city is not None:
        return (un_city, *average_growth_rates(un_city, anchor_year))
    low, high = PLAUSIBLE_CITY_GROWTH
    listed = (
        population is not None
        and not pd.isna(population)
        and population >= UN_LISTED_CITY_MIN_POPULATION
        and all(not pd.isna(r) and low <= r <= high for r in (city_historic, city_future))
    )
    if listed:
        return None, city_historic, city_future
    return _country_growth(iso3, anchor_year, city_historic, city_future)


# What a population trajectory's shape comes from. WasteMAP publishes one of these with
# each trajectory its map-data build stores.
UN_CITY_RATES = "UN city rates"
UN_CITY_TRAJECTORY = "UN city trajectory"
COUNTRY_CURVE = "country curve"
COUNTRY_FALLBACK_RATES = "country fallback rates"

#: The growth a Custom Location gets in a country SWEET has no population series for:
#: the world's urban population, 751 million in 1950, 4.3 billion in 2020 and 5.3
#: billion projected for 2035, either side of CUSTOM_LOCATION_POPULATION_YEAR.
FALLBACK_GROWTH_RATE_HISTORIC = (4_300_000_000 / 751_000_000) ** (1 / (2020 - 1950))
FALLBACK_GROWTH_RATE_FUTURE = (5_300_000_000 / 4_300_000_000) ** (1 / (2035 - 2020))
#: The year a Custom Location's population describes (City.dst_baseline_blank).
CUSTOM_LOCATION_POPULATION_YEAR = 2022


def city_population_trajectory(
    iso3, population_year, population, city_historic, city_future, city_points=None
):
    """A city's population in every model year, and what its shape comes from.

    Returns ``(trajectory, source)``: people by year, MODEL_START_YEAR to
    MODEL_END_YEAR, passing through ``population`` in ``population_year``. The shape is
    the one SWEET grows the city's waste by (_city_growth): the city's own UN population
    by year when ``city_points`` gives it (UN_CITY_TRAJECTORY), else a UN-listed city's
    own two rates, compounded either side of its population year (UN_CITY_RATES), else
    its country's UN population year by year (COUNTRY_CURVE). So the trajectory, handed
    back to SWEET as ``population_series``, grows the waste as SWEET would have. The
    rates are a ratio, not a percent: 1.02 for 2% a year.

    Pass ``city_points`` the same figures the city's ``load_andre_params`` row carried
    (``city_population_by_year``), and only a city's own: the cities table's UN growth
    columns are the nearest listed city's below 300,000 people
    (UN_LISTED_CITY_MIN_POPULATION).
    """
    years = np.arange(MODEL_START_YEAR, MODEL_END_YEAR + 1)
    series, historic, future = _city_growth(
        iso3, population_year, population, city_historic, city_future, city_points
    )
    factors = growth_factors_for_years(years, population_year, historic, future, series)
    if series is None:
        source = UN_CITY_RATES
    elif _un_city_series(iso3, population_year, city_points) is not None:
        source = UN_CITY_TRAJECTORY
    else:
        source = COUNTRY_CURVE
    return pd.Series(population * factors, index=years, dtype=float), source


def country_population_trajectory(iso3):
    """A country's population in every model year, and what it comes from.

    Returns ``(trajectory, source)``. With a UN WPP2024 series (population.py) it is
    that, in people (COUNTRY_CURVE). Without one it is FALLBACK_GROWTH_RATE_*
    compounded either side of CUSTOM_LOCATION_POPULATION_YEAR, which is how a Custom
    Location there grows (COUNTRY_FALLBACK_RATES). SWEET has no population for such a
    place, so that trajectory is 1.0 in CUSTOM_LOCATION_POPULATION_YEAR: its shape is
    real and its level is not.
    """
    years = np.arange(MODEL_START_YEAR, MODEL_END_YEAR + 1)
    series = country_population_series(iso3)
    if series is not None:
        # The table is in thousands. Not rounded to whole people: a few small places
        # carry interpolated fractions (Svalbard's 2,591.78 in 2022), and rounding
        # them would bend the curve a Custom Location there grows by.
        return series.reindex(years).astype(float) * 1000, COUNTRY_CURVE
    factors = growth_factors_for_years(
        years,
        CUSTOM_LOCATION_POPULATION_YEAR,
        FALLBACK_GROWTH_RATE_HISTORIC,
        FALLBACK_GROWTH_RATE_FUTURE,
    )
    return pd.Series(factors, index=years, dtype=float), COUNTRY_FALLBACK_RATES


#: SWEET's own country names, lower-cased, to the codes its defaults are keyed by.
_ISO3_BY_NAME = {name.lower(): iso3 for name, iso3 in defaults_2019.COUNTRY_TO_ISO3.items()}


def _fold(text):
    """``text`` lower-cased and without accents, as pycountry's fuzzy search compares names."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(ch)
    )


def _is_named(country, name):
    """Whether ``name`` is whole words of one of ``country``'s own names, or their initials.

    Initials count from two letters ("UK", "UAE"), because a one-word name's are
    just its first letter.
    """
    wanted = _fold(name)
    for own in (country._fields.get(field) for field in ("name", "official_name", "common_name")):
        if not own:
            continue
        initials = "".join(ch for ch in own if ch.isupper())
        if len(initials) > 1 and wanted == _fold(initials):
            return True
        if re.search(rf"(?<!\w){re.escape(wanted)}(?!\w)", _fold(own)):
            return True
    return False


def _iso3_for(country):
    """The ISO3 code for a country code or name. Raises LookupError if there is none.

    SWEET's own country table first, by code and then by name, ignoring case as
    pycountry does. pycountry has no Kosovo: it can't find XKX, the code SWEET's
    defaults are keyed by, and its fuzzy search resolves "Kosovo" to Serbia, whose
    province Kosovo-Metohija matches.

    Then pycountry, an exact match first, because the fuzzy search ranks
    subdivisions: it resolves "MUS" to Turkey, whose province Mus matches, rather
    than Mauritius.

    The fuzzy search's answer counts only when the name is the country's own (see
    _is_named). Its ranking scores subdivisions too, so it answered with whichever
    country had a province that matched: "None" was Italy (Frosinone), "nan"
    Thailand (Nan province), "Sint Maarten" the Netherlands rather than SXM. A
    province's name is now not found even where the answer was right ("England").

    No country is not found: None, anything that isn't a string, and a blank
    string raise. The fuzzy search scored every country for an empty name and
    answered with the one that has the most subdivisions, the United Kingdom.
    """
    if not isinstance(country, str) or not country.strip():
        raise LookupError(f"No country given: {country!r}")
    country = country.strip()
    if country.upper() in defaults_2019.REGION_LOOKUP_ISO3:
        return country.upper()
    if country.lower() in _ISO3_BY_NAME:
        return _ISO3_BY_NAME[country.lower()]
    try:
        return pycountry.countries.lookup(country).alpha_3
    except LookupError:
        pass
    for match in pycountry.countries.search_fuzzy(country):
        if _is_named(match, country):
            return match.alpha_3
    raise LookupError(f"No country is named {country!r}")


def _iso3_at(address):
    """The ISO3 code for a geocoded place: Nominatim's ``address``. Raises LookupError.

    By the country's English name first, because SWEET has its own codes for
    Aruba, Curaçao and Sint Maarten, which Nominatim codes as the Netherlands. Then
    by Nominatim's ISO 3166-1 code, for the names neither SWEET nor pycountry spell
    Nominatim's way: Turkey, Ivory Coast, Cape Verde, East Timor, Democratic Republic
    of the Congo, Congo-Brazzaville, Palestinian Territories, Sahrawi Arab Democratic
    Republic, and the breakaway regions it names as countries (Abkhazia, South
    Ossetia, Northern Cyprus, Somaliland), which it codes as the country they're in.
    """
    try:
        return _iso3_for(address.get("country"))
    except LookupError:
        code = address.get("country_code")
        match = pycountry.countries.get(alpha_2=code.upper()) if isinstance(code, str) else None
        if match is None:
            raise
        return match.alpha_3


def _country_growth(iso3, anchor_year, fallback_historic, fallback_future):
    """The growth for a place in ``iso3``: its country's population year by year.

    Returns ``(population_series, growth_rate_historic, growth_rate_future)``. The
    series is what SWEET applies (class_defs.growth_factors_for_years); the two rates
    are its averages around ``anchor_year`` (population.average_growth_rates), the
    one-number form a person reads. When SWEET has no series for the country, or no
    anchor year, the series is None and the fallback rates stand.
    """
    population_series = country_population_series(iso3)
    if population_series is None or anchor_year is None or pd.isna(anchor_year):
        return None, fallback_historic, fallback_future
    historic, future = average_growth_rates(population_series, anchor_year)
    return population_series, historic, future


def _population_series_from_pop_data(pop_data, iso3, start_year=MODEL_START_YEAR,
                                     end_year=MODEL_END_YEAR):
    """Extract the WPP2024 per-year population Series for ``iso3`` from ``pop_data``.

    ``pop_data`` carries ``pop_{MODEL_START_YEAR}``..``pop_{MODEL_END_YEAR}`` columns
    when the yearly WPP table is available (see helper_functions.load_population_data).
    Returns a year-indexed Series, or ``None`` when the columns/country are absent so
    the caller falls back to the frozen-CAGR ``growth_rate_*`` scalars.

    The bounds default to the modeling window rather than to literals, because the
    ``all(c in pop_data.columns)`` guard below is all-or-nothing: a pops_yearly.csv
    that starts later than MODEL_START_YEAR returns None for EVERY country and
    silently reverts the whole run to frozen-CAGR growth. Keeping the default tied to
    the constant makes that a loud missing-column mismatch instead of a quiet
    regression.
    """
    if pop_data is None or iso3 is None:
        return None
    try:
        if iso3 not in pop_data.index:
            return None
    except Exception:
        return None
    years = list(range(start_year, end_year + 1))
    cols = [f"pop_{y}" for y in years]
    if not all(c in pop_data.columns for c in cols):
        return None
    vals = pd.to_numeric(pd.Series(pop_data.loc[iso3, cols].values), errors="coerce")
    if vals.isna().all():
        return None
    return pd.Series(vals.values, index=years, dtype=float)


class CityParameters(BaseModel):
    waste_fractions: Optional[Union[pd.DataFrame, pd.Series]] = None  # WasteFractions
    div_fractions: Optional[pd.DataFrame] = None  # DiversionFractions
    split_fractions: Optional[SplitFractions] = None
    div_component_fractions: Optional[Union[DivComponentFractionsDF, pd.DataFrame, Dict[str, pd.DataFrame]]] = None
    precip: Optional[float] = None
    growth_rate_historic: Optional[float] = None
    growth_rate_future: Optional[float] = None
    # WPP2024 per-year population series (index = year), used to grow waste and
    # diversion by P(year)/P(pivot). None -> fall back to the growth_rate_* CAGR.
    population_series: Optional[pd.Series] = None
    # A city's own two growth rates as its loader read them, before _city_growth chose
    # between them and the country series. Whoever republishes a city's rates should
    # write these, so a reader re-running that choice reaches the same answer.
    city_growth_rate_historic: Optional[float] = None
    city_growth_rate_future: Optional[float] = None
    waste_per_capita: Optional[Union[pd.Series, float]] = None
    precip_zone: Optional[str] = None
    ks: Optional[DecompositionRates] = None
    gas_capture_efficiency: Optional[pd.Series] = None  # float
    mef_compost: float | None = None
    waste_mass: Optional[pd.Series] = None  # float
    landfills: Optional[List[Landfill]] = None
    non_zero_landfills: Optional[List[Landfill]] = None
    non_compostable_not_targeted_total: Optional[pd.Series] = None
    waste_masses: WasteMasses | pd.DataFrame | None = None
    divs: DivMasses | DivMassesAnnual | None = None
    year_of_data_pop: Optional[Union[Dict[str, Any], int]] = None
    year_of_data_msw: Optional[int] = None
    scenario: Optional[int] = 0
    implement_year: Optional[int] = None
    organic_emissions: Optional[pd.DataFrame] = None
    landfill_emissions: Optional[pd.DataFrame] = None
    diversion_emissions: Optional[pd.DataFrame] = None
    total_emissions: Optional[pd.DataFrame] = None
    adjusted_diversion_constituents: Optional[bool] = False
    input_problems: Optional[bool] = False
    divs_df: Optional[pd.DataFrame] = None
    waste_generated_df: WasteGeneratedDF | None = None
    city_instance_attrs: Optional[Dict[str, Any]] = None
    population: Optional[float] = None
    temp: Optional[float] = None
    net_masses: Optional[pd.DataFrame] = None
    temperature: Optional[float] = None
    waste_burning_emissions: Optional[pd.DataFrame] = None
    source_pop: Optional[str] = None
    source_msw: Optional[str] = None
    defaults_used: Optional[Dict[str, bool]] = None
    rmi_id: Optional[int] = None
    sites_method: Optional[bool] = None
    sites_info_dict: Optional[Dict[str, Any]] = None
    bf: Optional[float] = None
    fraction_of_waste_df: Optional[pd.DataFrame] = None
    # The waste depth in metres of the dump the city's dump shares go to, when its
    # caller knows it (a city whose waste goes to one site with a recorded depth).
    # None is unknown: both dump buckets take the uncategorised MCF.
    dump_depth: Optional[float] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_dump_for_serialization(self):
        data = self.model_dump()

        def convert_sets_to_lists(data):
            if isinstance(data, dict):
                return {k: convert_sets_to_lists(v) for k, v in data.items()}
            elif isinstance(data, list):
                return [convert_sets_to_lists(v) for v in data]
            elif isinstance(data, set):
                return list(data)
            elif isinstance(data, pd.DataFrame):
                return data.to_dict(orient="records")
            else:
                return data

        return convert_sets_to_lists(data)

    def repopulate_attr_dicts(self):
        city_params_dict = self.model_dump()
        keys_to_remove = ["landfills", "non_zero_landfills"]
        for key in keys_to_remove:
            if key in city_params_dict:
                del city_params_dict[key]

        if self.landfills is not None:
            for landfill in self.landfills:
                landfill.city_params_dict = city_params_dict
                if hasattr(landfill, "model"):
                    landfill.model.city_params_dict = city_params_dict
                    landfill.model.landfill_instance_attrs = landfill.model_dump()

    def _singapore_k(
        self, advanced_baseline=False, advanced_dst=False, implement_year=None, for_trace_reported_projections=False
    ) -> None:
        """
        Calculate k values using the method from Wang et al (2024).
        Delegates to SWEET_python.singapore_k.compute_singapore_k.

        Args:
            advanced_baseline (bool): Flag to indicate if advanced baseline calculations are needed.
            advanced_dst (bool): Flag to indicate if advanced diversion scenario calculations are needed.
            implement_year (int): Year when the diversion scenario is implemented.
            for_trace_reported_projections (bool): Flag for trace reported projection calculations.

        Returns:
            None
        """
        self.temp = self.temperature
        if self.temperature is None or pd.isna(self.temperature):
            asset = (self.city_instance_attrs or {}).get("city_name", self.rmi_id)
            print(
                f"WARNING: _singapore_k: missing temperature for asset {asset}; "
                f"its decay rate uses {UNKNOWN_CLIMATE_TEMPERATURE_C} C (this shouldn't happen)"
            )
        self.ks, self.bf = compute_singapore_k(
            self.waste_fractions,
            self.temperature,
            self.precip,
            advanced_baseline=advanced_baseline,
            advanced_dst=advanced_dst,
            implement_year=implement_year,
            for_trace_reported_projections=for_trace_reported_projections,
        )

    def update_cityparams_dict(self) -> None:
        """
        Updates the city parameters dictionary with new values.

        Args:
            city_params_dict (dict): The dictionary containing the new values.

        Returns:
            None
        """
        city_params_dict = self.model_dump()
        keys_to_remove = ["landfills", "non_zero_landfills"]
        for key in keys_to_remove:
            if key in city_params_dict:
                del city_params_dict[key]

        if self.landfills is not None:
            for landfill in self.landfills:
                landfill.city_params_dict = city_params_dict
                if hasattr(landfill, "model"):
                    landfill.model.city_params_dict = city_params_dict

        return city_params_dict


class CustomError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(self.message)


#: A cities-table row's controlled-dumpsite share, in percent. WasteMAP's query
#: reads it from city_waste, where the SINIR loader puts "aterro controlado"; a row
#: from an older query has no such column.
CONTROLLED_DUMPSITE_PERCENT = "waste_treatment_controlled_dumpsite_percent"

#: The same share in the published cities table the city DST opens a city from.
PUBLISHED_CONTROLLED_DUMPSITE_PERCENT = "Percent of Waste to Controlled Dumpsites (%)"

#: Where the generic city model's controlled dumpsite sits in its landfills: after
#: the landfill with capture (0), the landfill without (1) and the dumpsite (2).
CONTROLLED_DUMPSITE_LANDFILL = 3

#: A cities-table row's dump depth in metres: the recorded depth of the one site a
#: city's dump share goes to. A row without the column, or with it blank, leaves the
#: depth unknown.
DUMP_DEPTH_M = "dump_depth_m"

#: The same depth in the published cities table the city DST opens a city from.
PUBLISHED_DUMP_DEPTH_M = "Dumpsite Depth (m)"


def _is_blank(value) -> bool:
    """None, NaN, or a string with nothing in it: a cell left empty."""
    if isinstance(value, str):
        return not value.strip()
    return value is None or pd.isna(value)


def _controlled_dumpsite_percent(row) -> float:
    """A cities-table row's controlled-dumpsite share in percent: NaN, like any
    other blank share, when the row leaves it blank or has no such column."""
    value = row.get(CONTROLLED_DUMPSITE_PERCENT)
    return np.nan if _is_blank(value) else float(value)


def _published_controlled_dumpsite_share(city_data: pd.DataFrame) -> float:
    """A published city's controlled-dumpsite share as a fraction. A table published
    before the column existed sent nothing there, so a missing or blank value is 0."""
    if PUBLISHED_CONTROLLED_DUMPSITE_PERCENT not in city_data.columns:
        return 0.0
    value = city_data[PUBLISHED_CONTROLLED_DUMPSITE_PERCENT].values[0]
    return 0.0 if _is_blank(value) else float(value) / 100


def _dump_depth(value) -> Optional[float]:
    """A dump depth in metres, or None when the cell is blank. Like
    ``mcf.mcf_for_site``, a number is taken as given and a blank is unknown, never
    shallow."""
    return None if _is_blank(value) else float(value)


def _row_dump_depth(row) -> Optional[float]:
    """A cities-table row's dump depth: None when the row leaves it blank or has no
    such column."""
    return _dump_depth(row.get(DUMP_DEPTH_M))


def _published_dump_depth(city_data: pd.DataFrame) -> Optional[float]:
    """A published city's dump depth: None when the table has no such column, or
    leaves it blank."""
    if PUBLISHED_DUMP_DEPTH_M not in city_data.columns:
        return None
    return _dump_depth(city_data[PUBLISHED_DUMP_DEPTH_M].values[0])


def _published_takes(shares: dict, mixes: dict) -> dict:
    """What a published city's composting, digestion and recycling take of each type,
    as fractions of its waste: each one's share times its published mix."""
    from SWEET_python import dst_allocation

    return {
        t: {w: shares.get(t, 0.0) * share for w, share in mixes[t].items()}
        for t in dst_allocation.NON_COMBUSTION
    }


# decision: diversion-split
def _incineration_burns_the_rest(waste: dict, shares: dict, mixes: dict) -> dict:
    """A published city's incineration mix: the burnable waste its composting,
    digestion and recycling leave, worked out exactly as `mass_checker_math` does, so
    the city DST's baseline and a scenario that changes nothing burn the same.

    The table's own incineration columns are not read. Before WasteMAP #716 they left
    out metal, glass and other, which load_csv_new read as 0, so every scenario with
    incineration missed its baseline. A table built before SWEET #127 burns in
    proportion to all of the city's waste instead, and one built before metal and glass
    stopped burning burns them too.

    Args:
        waste: {waste_type: fraction of the city's waste}.
        shares: {diversion: fraction of the city's waste}.
        mixes: {diversion: {waste_type: fraction of that diversion}} for composting,
            digestion and recycling.
    """
    from SWEET_python import dst_allocation

    burned = dst_allocation.incineration_mix(waste, _published_takes(shares, mixes))
    return {w: burned.get(w, 0.0) for w in waste}


# decision: diversion-eligibility
def _published_incineration(waste: dict, shares: dict, mixes: dict) -> float:
    """A published city's incineration share, at most the burnable waste its
    composting, digestion and recycling leave.

    A table built before metal and glass stopped burning can publish a share that
    counts them. The city then burns all the burnable waste left, as `mass_checker_math`
    does for a baseline, so its baseline and a scenario that changes nothing agree.

    Raises CustomError("INVALID_PARAMETERS") for a share above all the waste left,
    metal and glass included, as `mass_checker_math` does: no reading of the data
    explains it, so it is refused rather than cut.
    """
    from SWEET_python import dst_allocation

    share = float(shares.get("combustion", 0.0) or 0.0)
    taken = _published_takes(shares, mixes)
    left = sum(dst_allocation.left_after(waste, taken).values())
    if share > left + dst_allocation.ACCEPT_TOLERANCE:
        raise CustomError(
            "INVALID_PARAMETERS",
            f"This city's published incineration share is {share * 100:.1f}% of its "
            f"waste, but its composting, anaerobic digestion and recycling leave only "
            f"{left * 100:.1f}%.",
        )
    most = dst_allocation.max_incineration(waste, taken)
    return min(share, most) if share > most + dst_allocation.ACCEPT_TOLERANCE else share


def _move_to_existing_gas_capture(
    split_fractions: SplitFractions, existing_gas_pct: float
) -> SplitFractions:
    """The city's disposal split with ``existing_gas_pct`` of it going to the
    landfills it already has with gas capture: the City DST's "move waste to
    existing gas capture" lever.

    The landfill, dumpsite and controlled dumpsite shares without capture take the
    rest, ``1 - existing_gas_pct``, in the proportions they had to each other. A city
    sending 34% of its waste to capture and 66% to a landfill without it, moved to
    90%, sends the other 10% to that landfill.

    Raises CustomError("INVALID_PARAMETERS") when the share is outside [0, 1], when
    the city has no landfill with gas capture to move waste to, and when it has no
    site without capture to move waste away to.
    """
    if not 0.0 <= existing_gas_pct <= 1.0:
        raise CustomError(
            "INVALID_PARAMETERS",
            "The share of waste to existing gas capture must be between 0 and 1, "
            f"not {existing_gas_pct}",
        )
    with_capture = split_fractions.landfill_w_capture
    without_capture = (
        split_fractions.landfill_wo_capture
        + split_fractions.dumpsite
        + split_fractions.controlled_dumpsite
    )
    if with_capture <= 0:
        if existing_gas_pct > 0:
            raise CustomError(
                "INVALID_PARAMETERS",
                "This city has no landfill with gas capture to move waste to",
            )
        return split_fractions.model_copy()
    if without_capture <= 0:
        if existing_gas_pct < 1:
            raise CustomError(
                "INVALID_PARAMETERS",
                "This city sends all of its waste to landfills with gas capture, "
                "so there is no site without capture to move waste to",
            )
        return split_fractions.model_copy()
    scale = (1 - existing_gas_pct) / without_capture
    return SplitFractions(
        landfill_w_capture=existing_gas_pct,
        landfill_wo_capture=split_fractions.landfill_wo_capture * scale,
        dumpsite=split_fractions.dumpsite * scale,
        controlled_dumpsite=split_fractions.controlled_dumpsite * scale,
        new_w_capture=split_fractions.new_w_capture,
    )


class City:
    def __init__(self, city_name: str):
        """
        Initializes a new City instance.

        Args:
            city_name (str): The name of the city.
        """
        self.city_name = city_name
        self.country = None
        self.iso3 = None
        self.baseline_parameters = None
        self.scenario_parameters = {}
        self.components = WasteTypeSet(DEGRADABLE_TYPES)
        self.div_components = dict(DIVERSION_ELIGIBILITY)
        self.waste_types = list(WASTE_TYPES)
        # Diversion reject rates; see constants.py for each.
        self.unprocessable = dict(UNPROCESSABLE_SHARE)
        self.non_compostable_not_targeted = dict(NON_COMPOSTABLE_NOT_TARGETED)
        self.combustion_reject_rate = COMBUSTION_REJECT_RATE
        # Yields: the share of each type sent to recycling that is recycled.
        self.recycling_reject_rates = dict(RECYCLING_YIELD)
        self.latitude = None
        self.longitude = None
        self.years_range = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)

    def load_from_csv(self, db: pd.DataFrame, scenario: int = 0) -> None:
        """
        DEPRECATED
        Loads model parameters from the RMI WasteMAP GitHub repo data file.

        Args:
            db (pd.DataFrame): DataFrame containing model parameters for all cities.
            scenario (str): The scenario name, defaults to 'baseline'.

        Returns:
            None
        """
        city_data = db.loc[self.city_name]

        self.country = city_data["Country ISO3"].values[0]

        waste_fractions = WasteFractions(
            food=city_data["Waste Components: Food (%)"].values[0] / 100,
            green=city_data["Waste Components: Green (%)"].values[0] / 100,
            wood=city_data["Waste Components: Wood (%)"].values[0] / 100,
            paper_cardboard=city_data[
                "Waste Components: Paper and Cardboard (%)"
            ].values[0]
            / 100,
            textiles=city_data["Waste Components: Textiles (%)"].values[0] / 100,
            plastic=city_data["Waste Components: Plastic (%)"].values[0] / 100,
            metal=city_data["Waste Components: Metal (%)"].values[0] / 100,
            glass=city_data["Waste Components: Glass (%)"].values[0] / 100,
            rubber=city_data["Waste Components: Rubber/Leather (%)"].values[0] / 100,
            other=city_data["Waste Components: Other (%)"].values[0] / 100,
        )

        div_fractions = DiversionFractions(
            compost=city_data["Diversions: Compost (%)"].values[0] / 100,
            anaerobic=city_data["Diversions: Anaerobic Digestion (%)"].values[0] / 100,
            combustion=city_data["Diversions: Incineration (%)"].values[0] / 100,
            recycling=city_data["Diversions: Recycling (%)"].values[0] / 100,
        )

        split_fractions = SplitFractions(
            landfill_w_capture=city_data[
                "Percent of Waste to Landfills with Gas Capture (%)"
            ].values[0]
            / 100,
            landfill_wo_capture=city_data[
                "Percent of Waste to Landfills without Gas Capture (%)"
            ].values[0]
            / 100,
            dumpsite=city_data["Percent of Waste to Dumpsites (%)"].values[0] / 100,
            controlled_dumpsite=_published_controlled_dumpsite_share(city_data),
        )

        div_component_fractions = DivComponentFractions(
            compost=WasteFractions(
                food=city_data[
                    "Diversion Components: Composted Food (% of Total Composted)"
                ].values[0]
                / 100,
                green=city_data[
                    "Diversion Components: Composted Green (% of Total Composted)"
                ].values[0]
                / 100,
                wood=city_data[
                    "Diversion Components: Composted Wood (% of Total Composted)"
                ].values[0]
                / 100,
                paper_cardboard=city_data[
                    "Diversion Components: Composted Paper and Cardboard (% of Total Composted)"
                ].values[0]
                / 100,
                textiles=0,
                plastic=0,
                metal=0,
                glass=0,
                rubber=0,
                other=0,
            ),
            anaerobic=WasteFractions(
                food=city_data[
                    "Diversion Components: Anaerobically Digested Food (% of Total Digested)"
                ].values[0]
                / 100,
                green=city_data[
                    "Diversion Components: Anaerobically Digested Green (% of Total Digested)"
                ].values[0]
                / 100,
                wood=city_data[
                    "Diversion Components: Anaerobically Digested Wood (% of Total Digested)"
                ].values[0]
                / 100,
                paper_cardboard=city_data[
                    "Diversion Components: Anaerobically Digested Paper and Cardboard (% of Total Digested)"
                ].values[0]
                / 100,
                textiles=0,
                plastic=0,
                metal=0,
                glass=0,
                rubber=0,
                other=0,
            ),
            # Worked out below from what the other three leave.
            combustion=WasteFractions(**{w: 0.0 for w in self.waste_types}),
            recycling=WasteFractions(
                wood=city_data[
                    "Diversion Components: Recycled Wood (% of Total Recycled)"
                ].values[0]
                / 100,
                paper_cardboard=city_data[
                    "Diversion Components: Recycled Paper and Cardboard (% of Total Recycled)"
                ].values[0]
                / 100,
                plastic=city_data[
                    "Diversion Components: Recycled Plastic (% of Total Recycled)"
                ].values[0]
                / 100,
                rubber=city_data[
                    "Diversion Components: Recycled Rubber/Leather (% of Total Recycled)"
                ].values[0]
                / 100,
                textiles=city_data[
                    "Diversion Components: Recycled Textiles (% of Total Recycled)"
                ].values[0]
                / 100,
                glass=city_data[
                    "Diversion Components: Recycled Glass (% of Total Recycled)"
                ].values[0]
                / 100,
                metal=city_data[
                    "Diversion Components: Recycled Metal (% of Total Recycled)"
                ].values[0]
                / 100,
                other=city_data[
                    "Diversion Components: Recycled Other (% of Total Recycled)"
                ].values[0]
                / 100,
                food=0,
                green=0,
            ),
        )

        # Incineration burns the burnable waste composting, digestion and recycling
        # leave, and no more of it than there is.
        published_waste = {
            w: 0.0 if pd.isna(v) else v for w, v in waste_fractions.model_dump().items()
        }
        published_shares = {
            d: 0.0 if pd.isna(v) else v for d, v in div_fractions.model_dump().items()
        }
        published_mixes = {
            d: getattr(div_component_fractions, d).model_dump()
            for d in ("compost", "anaerobic", "recycling")
        }
        burned = _published_incineration(published_waste, published_shares, published_mixes)
        if burned < published_shares["combustion"]:
            div_fractions.combustion = burned
        div_component_fractions.combustion = WasteFractions(
            **_incineration_burns_the_rest(published_waste, published_shares, published_mixes)
        )

        # ks = DecompositionRates(
        #     food=city_data['k: Food'].values[0],
        #     green=city_data['k: Green'].values[0],
        #     wood=city_data['k: Wood'].values[0],
        #     paper_cardboard=city_data['k: Paper and Cardboard'].values[0],
        #     textiles=city_data['k: Textiles'].values[0]
        # )

        non_compostable_not_targeted_total = sum(
            [
                self.non_compostable_not_targeted[x]
                * getattr(div_component_fractions.compost, x)
                for x in self.div_components["compost"]
            ]
        )
        if np.isnan(non_compostable_not_targeted_total):
            non_compostable_not_targeted_total = 0

        gas_capture_efficiency = (
            city_data["Methane Capture Efficiency (%)"].values[0] / 100
        )
        mef_compost = city_data["MEF: Compost"].values[0]
        waste_mass = city_data["Waste Generation Rate (tons/year)"].values[0]

        year_of_data_pop = city_data["Year of Data Collection"].values[0]

        city_instance_attrs = {
            "city_name": self.city_name,
            "country": self.country,
            "components": self.components,
            "div_components": self.div_components,
            "waste_types": self.waste_types,
            "unprocessable": self.unprocessable,
            "non_compostable_not_targeted": self.non_compostable_not_targeted,
            "combustion_reject_rate": self.combustion_reject_rate,
            "recycling_reject_rates": self.recycling_reject_rates,
        }

        city_parameters = CityParameters(
            waste_fractions=waste_fractions,
            div_fractions=div_fractions,
            split_fractions=split_fractions,
            div_component_fractions=div_component_fractions,
            precip=float(city_data["Average Annual Precipitation (mm/year)"].values[0]),
            growth_rate_historic=city_data[
                "Population Growth Rate: Historic (%)"
            ].values[0]
            / 100
            + 1,
            growth_rate_future=city_data["Population Growth Rate: Future (%)"].values[0]
            / 100
            + 1,
            waste_per_capita=city_data[
                "Waste Generation Rate per Capita (kg/person/day)"
            ].values[0],
            precip_zone=city_data["Precipitation Zone"].values[0],
            # ks=ks,
            gas_capture_efficiency=gas_capture_efficiency,
            mef_compost=mef_compost,
            waste_mass=waste_mass,
            non_compostable_not_targeted_total=non_compostable_not_targeted_total,
            dump_depth=_published_dump_depth(city_data),
            year_of_data_pop=year_of_data_pop,
            scenario=scenario,
            city_instance_attrs=city_instance_attrs,
            population=city_data["Population"].values[0],
        )

        # Filter out the 'landfills' and 'non_zero_landfills' attributes from CityParameters
        # city_params = {k: v for k, v in city_parameters.__dict__.items() if k not in ['landfills', 'non_zero_landfills']}
        # city_params = copy.deepcopy(city_parameters.__dict__)

        self.baseline_parameters = city_parameters

    def load_csv_new(
        self,
        db: pd.DataFrame,
        scenario: int = 0,
        dst: bool = False,
        population_series: Optional[pd.Series] = None,
    ) -> None:
        """
        Loads model parameters from the RMI WasteMAP GitHub repo data file.
        This replaces the deprecated load_from_csv method.

        Args:
            db (pd.DataFrame): DataFrame containing model parameters for all cities.
            scenario (str): The scenario name, defaults to 'baseline'.
            population_series (pd.Series): the city's population by year, worked out
                once by city_population_trajectory and stored. The city's waste grows
                along it instead of along the shape _city_growth would choose now.

        Returns:
            None
        """
        city_data = db #.loc[self.city_name]

        self.country = city_data["Country ISO3"].values[0]

        # Define the range of years
        years = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)

        waste_fractions = WasteFractions(
            food=city_data["Waste Components: Food (%)"].values[0] / 100,
            green=city_data["Waste Components: Green (%)"].values[0] / 100,
            wood=city_data["Waste Components: Wood (%)"].values[0] / 100,
            paper_cardboard=city_data[
                "Waste Components: Paper and Cardboard (%)"
            ].values[0]
            / 100,
            textiles=city_data["Waste Components: Textiles (%)"].values[0] / 100,
            plastic=city_data["Waste Components: Plastic (%)"].values[0] / 100,
            metal=city_data["Waste Components: Metal (%)"].values[0] / 100,
            glass=city_data["Waste Components: Glass (%)"].values[0] / 100,
            rubber=city_data["Waste Components: Rubber/Leather (%)"].values[0] / 100,
            other=city_data["Waste Components: Other (%)"].values[0] / 100,
        )
        waste_fractions_dict = waste_fractions.model_dump()
        # A published composition need not add up to 100%: Brazil's precomputed
        # rows carry their source percentages as they are (São Paulo's sum to 99%,
        # Brasília's to 87%, Brazil's national default to 100.1%). Normalize, as
        # the other loaders do. Otherwise the typed masses below miss or exceed
        # the city's waste, and implement_dst_changes_simple_v1_5 rejects a
        # composition more than 1% off.
        total = sum(waste_fractions_dict.values())
        if total > 0:  # an empty or missing composition stays as published
            waste_fractions_dict = {
                waste: fraction / total for waste, fraction in waste_fractions_dict.items()
            }
        waste_fractions = pd.DataFrame(waste_fractions_dict, index=years)

        div_fractions = DiversionFractions(
            compost=city_data["Diversions: Compost (%)"].values[0] / 100,
            anaerobic=city_data["Diversions: Anaerobic Digestion (%)"].values[0] / 100,
            combustion=city_data["Diversions: Incineration (%)"].values[0] / 100,
            recycling=city_data["Diversions: Recycling (%)"].values[0] / 100,
        )
        div_fractions_dict = div_fractions.model_dump()
        div_fractions = pd.DataFrame(div_fractions_dict, index=years)
        div_fractions = div_fractions.fillna(0)

        split_fractions = SplitFractions(
            landfill_w_capture=city_data["Percent of Waste to Landfills with Gas Capture (%)"].values[0] / 100,
            landfill_wo_capture=city_data["Percent of Waste to Landfills without Gas Capture (%)"].values[0] / 100,
            dumpsite=city_data["Percent of Waste to Dumpsites (%)"].values[0] / 100,
            controlled_dumpsite=_published_controlled_dumpsite_share(city_data),
        )

        div_component_fractions = DivComponentFractions(
            compost=WasteFractions(
                food=city_data["Diversion Components: Composted Food (% of Total Composted)"].values[0] / 100,
                green=city_data["Diversion Components: Composted Green (% of Total Composted)"].values[0] / 100,
                wood=city_data["Diversion Components: Composted Wood (% of Total Composted)"].values[0] / 100,
                paper_cardboard=city_data["Diversion Components: Composted Paper and Cardboard (% of Total Composted)"].values[0] / 100,
                textiles=0,
                plastic=0,
                metal=0,
                glass=0,
                rubber=0,
                other=0,
            ),
            anaerobic=WasteFractions(
                food=city_data["Diversion Components: Anaerobically Digested Food (% of Total Digested)"].values[0] / 100,
                green=city_data["Diversion Components: Anaerobically Digested Green (% of Total Digested)"].values[0] / 100,
                wood=city_data["Diversion Components: Anaerobically Digested Wood (% of Total Digested)"].values[0] / 100,
                paper_cardboard=city_data["Diversion Components: Anaerobically Digested Paper and Cardboard (% of Total Digested)"].values[0] / 100,
                textiles=0,
                plastic=0,
                metal=0,
                glass=0,
                rubber=0,
                other=0,
            ),
            # Worked out below from what the other three leave.
            combustion=WasteFractions(**{w: 0.0 for w in self.waste_types}),
            recycling=WasteFractions(
                wood=city_data["Diversion Components: Recycled Wood (% of Total Recycled)"].values[0] / 100,
                paper_cardboard=city_data["Diversion Components: Recycled Paper and Cardboard (% of Total Recycled)"].values[0] / 100,
                plastic=city_data["Diversion Components: Recycled Plastic (% of Total Recycled)"].values[0] / 100,
                rubber=city_data["Diversion Components: Recycled Rubber/Leather (% of Total Recycled)"].values[0] / 100,
                textiles=city_data["Diversion Components: Recycled Textiles (% of Total Recycled)"].values[0] / 100,
                glass=city_data["Diversion Components: Recycled Glass (% of Total Recycled)"].values[0] / 100,
                metal=city_data["Diversion Components: Recycled Metal (% of Total Recycled)"].values[0] / 100,
                other=city_data["Diversion Components: Recycled Other (% of Total Recycled)"].values[0] / 100,
                food=0,
                green=0,
            ),
        )

        # Incineration burns the burnable waste composting, digestion and recycling
        # leave, and no more of it than there is.
        published_mixes = {
            d: getattr(div_component_fractions, d).model_dump()
            for d in ("compost", "anaerobic", "recycling")
        }
        published_shares = div_fractions.iloc[0].to_dict()
        div_fractions["combustion"] = _published_incineration(
            waste_fractions_dict, published_shares, published_mixes
        )
        div_component_fractions.combustion = WasteFractions(
            **_incineration_burns_the_rest(
                waste_fractions_dict, published_shares, published_mixes
            )
        )

        compost_dict = div_component_fractions.compost.model_dump()
        compost = pd.DataFrame(compost_dict, index=years)
        anaerobic_dict = div_component_fractions.anaerobic.model_dump()
        anaerobic = pd.DataFrame(anaerobic_dict, index=years)
        combustion_dict = div_component_fractions.combustion.model_dump()
        combustion = pd.DataFrame(combustion_dict, index=years)
        recycling_dict = div_component_fractions.recycling.model_dump()
        recycling = pd.DataFrame(recycling_dict, index=years)
        div_component_fractions = DivComponentFractionsDF(
            compost=compost,
            anaerobic=anaerobic,
            combustion=combustion,
            recycling=recycling,
        )

        # ks = DecompositionRates(
        #     food=city_data['k: Food'].values[0],
        #     green=city_data['k: Green'].values[0],
        #     wood=city_data['k: Wood'].values[0],
        #     paper_cardboard=city_data['k: Paper and Cardboard'].values[0],
        #     textiles=city_data['k: Textiles'].values[0]
        # )

        non_compostable_not_targeted_total = sum(
            [
                self.non_compostable_not_targeted[x]
                * div_component_fractions.compost.loc[2000, x]
                for x in self.div_components["compost"]
            ]
        )
        non_compostable_not_targeted_total = pd.Series(
            non_compostable_not_targeted_total, index=years
        )
        if non_compostable_not_targeted_total.isna().all():
            non_compostable_not_targeted_total = pd.Series(0, index=years)

        gas_capture_efficiency = city_data["Methane Capture Efficiency (%)"].values[0] / 100
        gas_capture_efficiency = pd.Series(gas_capture_efficiency, index=years)

        mef_compost = city_data["MEF: Compost"].values[0]

        waste_mass = city_data["Waste Generation Rate (tons/year)"].values[0]
        waste_mass = pd.Series(waste_mass, index=years)

        year_of_data_pop = city_data["Year of Data Collection (Population)"].values[0]
        # A big city keeps its own UN city rates; any other grows with its country's
        # population, year by year (_city_growth).
        city_growth_historic = city_data["Population Growth Rate: Historic (%)"].values[0] / 100 + 1
        city_growth_future = city_data["Population Growth Rate: Future (%)"].values[0] / 100 + 1
        stored_series = population_series
        population_series, growth_rate_historic, growth_rate_future = _city_growth(
            self.country,
            year_of_data_pop,
            city_data["Population"].values[0],
            city_growth_historic,
            city_growth_future,
        )
        if stored_series is not None:
            # The two rates stay the ones a person reads; the stored series is the growth.
            population_series = stored_series

        city_instance_attrs = {
            "city_name": self.city_name,
            "country": self.country,
            "components": self.components,
            "div_components": self.div_components,
            "waste_types": self.waste_types,
            "unprocessable": self.unprocessable,
            "non_compostable_not_targeted": self.non_compostable_not_targeted,
            "combustion_reject_rate": self.combustion_reject_rate,
            "recycling_reject_rates": self.recycling_reject_rates,
        }

        waste_masses = {
            x: waste_mass.at[2000] * waste_fractions.loc[2000, x]
            for x in self.waste_types
        }
        waste_masses = WasteMasses(**waste_masses)

        sites_method = city_data["Uses Sites Method"].values[0]
        if (sites_method == True) and (dst == False):
            associated_sites = city_data["Associated Sites"].values[0]
            lifespans = city_data["Lifespans"].values[0]
            site_types = city_data["Site Types"].values[0]
            percent_waste_to_sites = city_data["Percent Waste to Sites"].values[0]
            mcfs = city_data["MCFs"].values[0]
            ox_values = city_data["Ox Values"].values[0]
            gascap_effs = city_data["Gas Capture Efficiencies"].values[0]
            latlons = city_data["Latitude Longitude of Sites"].values[0]
            sites_info_dict = {
                "associated_sites": associated_sites,
                "lifespans": lifespans,
                "site_types": site_types,
                "percent_waste_to_sites": percent_waste_to_sites,
                "mcfs": mcfs,
                "ox_values": ox_values,
                "gascap_effs": gascap_effs,
                "latlons": latlons,
            }
        else:
            sites_info_dict = {}

        try:
            city_parameters = CityParameters(
                waste_fractions=waste_fractions,
                div_fractions=div_fractions,
                split_fractions=split_fractions,
                div_component_fractions=div_component_fractions,
                precip=float(
                    city_data["Average Annual Precipitation (mm/year)"].values[0]
                ),
                temperature=float(city_data["Temperature (C)"].values[0]),
                growth_rate_historic=growth_rate_historic,
                growth_rate_future=growth_rate_future,
                population_series=population_series,
                city_growth_rate_historic=city_growth_historic,
                city_growth_rate_future=city_growth_future,
                waste_per_capita=city_data[
                    "Waste Generation Rate per Capita (kg/person/day)"
                ].values[0],
                precip_zone=city_data["Precipitation Zone"].values[0],
                # ks=ks,
                gas_capture_efficiency=gas_capture_efficiency,
                mef_compost=mef_compost,
                waste_mass=waste_mass,
                waste_masses=waste_masses,
                non_compostable_not_targeted_total=non_compostable_not_targeted_total,
                dump_depth=_published_dump_depth(city_data),
                year_of_data_pop=year_of_data_pop,
                scenario=scenario,
                city_instance_attrs=city_instance_attrs,
                population=city_data["Population"].values[0],
                source_msw=city_data["Data Source (Waste Mass)"].values[0],
                sites_method=sites_method,
                sites_info_dict=sites_info_dict,
            )
        except Exception as e:
            raise CustomError(
                "city_params_error", f"Error creating CityParameters instance: {e}"
            )

        # Filter out the 'landfills' and 'non_zero_landfills' attributes from CityParameters
        # city_params = {k: v for k, v in city_parameters.__dict__.items() if k not in ['landfills', 'non_zero_landfills']}
        # city_params = copy.deepcopy(city_parameters.__dict__)

        self.baseline_parameters = city_parameters

    def load_andre_params(
        self,
        row,
        backfill=False,
        income_id: Optional[str] = None,
        composition_after_diversion: bool = False,
    ):
        """
        Loads model parameters from the internal RMI WasteMAP database. Defaults are used
        where data is missing, incomplete, or incompatible.

        Args:
            row (tuple): row[0] is the index of the row in the dataframe used for input,
            row[1] is the row itself.
            income_id: The country's World Bank income group, for the landfill/dump
                split's last fallback (the shared site-type rule).
                SWEET holds no income table; without one, only region and named
                countries decide.
            composition_after_diversion: The row's composition was surveyed on the
                waste left after diversion (what reached the landfill or dump), not on
                what the city generates. The diverted waste is added back
                (`after_diversion.composition_before_diversion`); the tonnage is not
                touched. Raises ValueError if the row has no usable composition. Not
                read when ``backfill`` is set.

        Returns:
            None
        """

        if backfill:
            years = range(2010, MODEL_END_YEAR + 1)
            current_row = row[row['Year Emissions'] == 2025]
            data_source = current_row["Data Source (Population)"].iloc[0]
            country = current_row["Country"].iloc[0]
            iso3 = current_row["Country ISO3"].iloc[0]
            region = defaults_2019.REGION_LOOKUP_ISO3[iso3]
            year_of_data_pop = current_row["Year of Data Collection (Population)"].iloc[0]
            year_of_data_msw = current_row["Year of Data Collection (MSW)"].iloc[0]
            waste_mass = row["Waste Generation Rate (tons/year)"]
            waste_fractions = row.loc[:, [
                "Waste Components: Food (%)", 
                "Waste Components: Green (%)", 
                "Waste Components: Wood (%)", 
                "Waste Components: Paper and Cardboard (%)", 
                "Waste Components: Textiles (%)", 
                "Waste Components: Plastic (%)", 
                "Waste Components: Metal (%)", 
                "Waste Components: Glass (%)", 
                "Waste Components: Rubber/Leather (%)",
                "Waste Components: Other (%)",
            ]] / 100
            waste_fractions = waste_fractions.rename(columns={
                "Waste Components: Food (%)": "food", 
                "Waste Components: Green (%)": "green", 
                "Waste Components: Wood (%)": "wood", 
                "Waste Components: Paper and Cardboard (%)": "paper_cardboard", 
                "Waste Components: Textiles (%)": "textiles",
                "Waste Components: Plastic (%)": "plastic", 
                "Waste Components: Metal (%)": "metal", 
                "Waste Components: Glass (%)": "glass", 
                "Waste Components: Rubber/Leather (%)": "rubber", 
                "Waste Components: Other (%)": "other"
            })
            waste_fractions.index = row['Year Emissions'].values
            div_fractions = row.loc[:, [
                "Diversions: Compost (%)",
                "Diversions: Anaerobic Digestion (%)",
                "Diversions: Incineration (%)",
                "Diversions: Recycling (%)",
            ]]
            div_component_fractions = {
                "compost": waste_fractions.loc[:, list(self.div_components["compost"])].div(waste_fractions.loc[:, list(self.div_components["compost"])].sum(axis=1), axis=0),
                "anaerobic": waste_fractions.loc[:, list(self.div_components["anaerobic"])].div(waste_fractions.loc[:, list(self.div_components["anaerobic"])].sum(axis=1), axis=0),
                "combustion": waste_fractions.loc[:, list(self.div_components["combustion"])].div(waste_fractions.loc[:, list(self.div_components["combustion"])].sum(axis=1), axis=0),
                "recycling": waste_fractions.loc[:, list(self.div_components["recycling"])].div(waste_fractions.loc[:, list(self.div_components["recycling"])].sum(axis=1), axis=0),
            }
            precipitation_zone = defaults_2019.get_precipitation_zone(current_row["Average Annual Precipitation (mm/year)"].iloc[0])
            mef_compost = defaults_2019.compost_emission_factor(waste_fractions["food"].values[0], waste_fractions["green"].values[0])
            # A big city keeps its own UN city rates; any other grows with its
            # country's population, year by year (_city_growth).
            city_growth_historic = current_row["Population Growth Rate: Historic (%)"].iloc[0] / 100 + 1
            city_growth_future = current_row["Population Growth Rate: Future (%)"].iloc[0] / 100 + 1
            population_series, growth_rate_historic, growth_rate_future = _city_growth(
                iso3,
                year_of_data_pop,
                current_row["Population"].iloc[0],
                city_growth_historic,
                city_growth_future,
            )
            baseline = CityParameters(
                waste_fractions=waste_fractions,
                div_fractions=div_fractions,
                div_component_fractions=div_component_fractions,
                precip=current_row["Average Annual Precipitation (mm/year)"].iloc[0],
                growth_rate_historic=growth_rate_historic,
                growth_rate_future=growth_rate_future,
                population_series=population_series,
                city_growth_rate_historic=city_growth_historic,
                city_growth_rate_future=city_growth_future,
                precip_zone=precipitation_zone,
                gas_capture_efficiency=None,
                mef_compost=mef_compost,
                waste_mass=waste_mass,
                year_of_data_pop=year_of_data_pop,
                year_of_data_msw=year_of_data_msw,
                scenario=0,
                temp=current_row["Temperature (C)"].iloc[0],
                temperature=current_row["Temperature (C)"].iloc[0],
            )
            baseline._singapore_k(implement_year=year_of_data_msw)
            self.baseline_parameters = baseline
        else:
            data_source = row["population_data_source"]
            country = row["country"]
            self.country = country
            iso3 = row["iso"]
            self.iso3 = iso3
            region = defaults_2019.REGION_LOOKUP[country]
            self.region = region
            year_of_data_pop = row["population_year"]
            assert np.isnan(year_of_data_pop) == False, "Population year is missing"
            year_of_data_msw = row["msw_collected_year"]
            if np.isnan(year_of_data_msw):
                year_of_data_msw = row["msw_generated_year"]
            if np.isnan(year_of_data_msw):
                year_of_data_msw = row["data_collection_year"].iloc[0]
            year_of_data_msw = int(year_of_data_msw)

            # Define the range of years
            years = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)

            # Hardcode missing population values
            population = float(row["population_count"])
            if self.city_name == "Pago Pago":
                population = 3656
                year_of_data_pop = 2010
            elif self.city_name == "Kano":
                population = 2828861
                year_of_data_pop = 2006
            elif self.city_name == "Ramallah":
                population = 38998
                year_of_data_pop = 2017
            elif self.city_name == "Soweto":
                population = 1271628
                year_of_data_pop = 2011
            elif self.city_name == "Kadoma City":
                population = 116300
                year_of_data_pop = 2022
            elif self.city_name == "Mbare":
                population = 450000
                year_of_data_pop = 2020
            elif self.city_name == "Masvingo City":
                population = 90286
                year_of_data_pop = 2022
            elif self.city_name == "Limbe":
                population = 84223
                year_of_data_pop = 2005
            elif self.city_name == "Labe":
                population = 200000
                year_of_data_pop = 2014

            # A row that carries the city's own UN population by year
            # (`city_population_by_year`, as a Climate TRACE site row does) grows the
            # city along it. Otherwise a big city keeps its own UN city rates and any
            # other grows with its country's population, year by year (_city_growth).
            city_points = row.get("city_population_by_year")
            city_growth_historic = row["historic_growth_rate"]
            city_growth_future = row["future_growth_rate"]
            population_series, growth_rate_historic, growth_rate_future = _city_growth(
                iso3, year_of_data_pop, population, city_growth_historic, city_growth_future,
                city_points,
            )
            if _un_city_series(iso3, year_of_data_pop, city_points) is not None:
                # The city's own rates become its UN series' averages, so a caller that
                # publishes "the city's own rates" publishes the growth it got.
                city_growth_historic, city_growth_future = growth_rate_historic, growth_rate_future

            self.latitude = float(row['latitude'])
            self.longitude = float(row['longitude'])

            self.waste_mass_defaults = False

            # Get waste total
            try:
                waste_mass_load = float(
                    row["msw_generated_metric_tons_per_year"]
                )  # unit is tons
                if np.isnan(waste_mass_load):
                    waste_mass_load = float(row["msw_collected_metric_tons_per_year"])
                waste_per_capita = (
                    waste_mass_load * 1000 / population / 365
                )  # unit is kg/person/day
            except:
                waste_mass_load = float(
                    row["msw_generated_metric_tons_per_year"].replace(",", "")
                )
                if np.isnan(waste_mass_load):
                    waste_mass_load = float(
                        row["msw_collected_metric_tons_per_year"].replace(",", "")
                    )
                waste_per_capita = waste_mass_load * 1000 / population / 365
            if waste_mass_load != waste_mass_load:
                # Use per capita default
                self.waste_mass_defaults = True
                # decision: waste-per-capita-default
                if iso3 in defaults_2019.MSW_PER_CAPITA_COUNTRY:
                    waste_per_capita = defaults_2019.MSW_PER_CAPITA_COUNTRY[iso3]
                else:
                    waste_per_capita = defaults_2019.MSW_PER_CAPITA_DEFAULTS[region]
                waste_mass_load = waste_per_capita * population / 1000 * 365
                # A rate times this population is already the population year's
                # waste, so the year adjustment below must not move it again.
                year_of_data_msw = int(year_of_data_pop)

            # Subtract mass that is informally collected
            # self.informal_fraction = np.nan_to_num(row['percent_informal_sector_percent_collected_by_informal_sector_percent']) / 100
            # self.waste_mass = self.waste_mass_load * (1 - self.informal_fraction)
            # decision: all-city-waste-is-collected
            waste_mass = waste_mass_load

            # Adjust waste mass to account for difference in reporting years between msw and population
            # if self.data_source == 'World Bank':
            if year_of_data_msw != year_of_data_pop and population_series is not None:
                # From the waste figure's year to the population figure's, by population.
                waste_mass /= growth_factors_for_years(
                    np.array([year_of_data_msw]), year_of_data_pop,
                    growth_rate_historic, growth_rate_future, population_series,
                )[0]
                waste_per_capita = waste_mass * 1000 / population / 365
            elif year_of_data_msw != year_of_data_pop:
                year_difference = year_of_data_pop - year_of_data_msw
                if year_of_data_msw < year_of_data_pop:
                    waste_mass *= growth_rate_historic**year_difference
                    waste_per_capita = waste_mass * 1000 / population / 365
                else:
                    waste_mass *= growth_rate_future**year_difference
                    waste_per_capita = waste_mass * 1000 / population / 365

            # Waste fractions
            waste_fractions = pd.Series(
                {
                    "food": row["composition_food_organic_waste_percent"] / 100,
                    "green": row["composition_yard_garden_green_waste_percent"] / 100,
                    "wood": row["composition_wood_percent"] / 100,
                    "paper_cardboard": row["composition_paper_cardboard_percent"] / 100,
                    "textiles": row["composition_textiles_percent"] / 100,
                    "plastic": row["composition_plastic_percent"] / 100,
                    "metal": row["composition_metal_percent"] / 100,
                    "glass": row["composition_glass_percent"] / 100,
                    "rubber": row["composition_rubber_leather_percent"] / 100,
                    "other": row["composition_other_percent"] / 100,
                }
            )

            # Add zeros where there are no values unless all values are nan, in which case use defaults
            self.waste_fractions_defaults = False
            if waste_fractions.isna().all():
                self.waste_fractions_defaults = True
                waste_fractions = defaults_2019.waste_composition_for(iso3, region)
            else:
                waste_fractions.fillna(0, inplace=True)
                # waste_fractions['textiles'] = 0

            if (waste_fractions.sum() < 0.98) or (waste_fractions.sum() > 1.02):
                self.waste_fractions_defaults = True
                # print('waste fractions do not sum to 1')
                waste_fractions = defaults_2019.waste_composition_for(iso3, region)

            waste_fractions_dict = waste_fractions.to_dict()

            # Normalize waste fractions to sum to 1
            s = sum([x for x in waste_fractions_dict.values()])
            waste_fractions = {x: waste_fractions[x] / s for x in waste_fractions.keys()}
            waste_fractions = pd.DataFrame(waste_fractions, index=years)

            try:
                # decision: diversion-emission-factors
                # Calculate MEF for compost -- emissions from composted waste
                mef_compost = defaults_2019.compost_emission_factor(waste_fractions_dict["food"], waste_fractions_dict["green"])
            except:
                mef_compost = 0

            # Precipitation
            precip = float(row["mean_yearly_precip_2000_2021"])
            # precip_data = pd.read_excel('/Users/hugh/Downloads/Cities Waste Dataset_2010-2019_precip.xlsx')
            # self.precip = precip_data[precip_data['city_original'] == self.name]['total_precipitation(mm)_1970_2000'].values[0]
            precip_zone = defaults_2019.get_precipitation_zone(precip)
            temperature = row["mean_yearly_temp_2000_2021"]

            # k values, which are decomposition rates
            # ks = defaults_2019.K_DEFAULTS[precip_zone]

            # Model components
            components = WasteTypeSet(DEGRADABLE_TYPES)

            # Compost params
            compost_components = DIVERSION_ELIGIBILITY["compost"]
            # A blank share stays NaN until the default checks below have seen it; the
            # shares are zero-filled after them. Zeroing compost here made every city look
            # as if it reported diversion, so no city ever took the country defaults.
            compost_fraction = float(row["waste_treatment_compost_percent"]) / 100

            # Anaerobic digestion params
            anaerobic_components = DIVERSION_ELIGIBILITY["anaerobic"]
            anaerobic_fraction = (
                float(row["waste_treatment_anaerobic_digestion_percent"]) / 100
            )

            # Combustion params
            combustion_components = DIVERSION_ELIGIBILITY["combustion"]
            value1 = float(row["waste_treatment_incineration_percent"])
            value2 = float(row["waste_treatment_advanced_thermal_treatment_percent"])
            if np.isnan(value1) and np.isnan(value2):
                combustion_fraction = np.nan
            else:
                combustion_fraction = (np.nan_to_num(value1) + np.nan_to_num(value2)) / 100

            # Recycling params
            recycling_components = DIVERSION_ELIGIBILITY["recycling"]
            recycling_fraction = float(row["waste_treatment_recycling_percent"]) / 100

            # How much waste is diverted to landfill with gas capture
            gas_capture_percent = (
                np.nan_to_num(
                    row["waste_treatment_sanitary_landfill_landfill_gas_system_percent"]
                )
                / 100
            )

            div_components = {}
            div_components["compost"] = compost_components
            div_components["anaerobic"] = anaerobic_components
            div_components["combustion"] = combustion_components
            div_components["recycling"] = recycling_components

            # Determine if we need to use defaults for landfills and diversion fractions
            # decision: other-treatment-shares-landfilled
            controlled_dumpsite_percent = _controlled_dumpsite_percent(row)
            landfill_inputs = [
                float(row["waste_treatment_sanitary_landfill_landfill_gas_system_percent"]),
                float(row["waste_treatment_controlled_landfill_percent"]),
                float(row["waste_treatment_landfill_unspecified_percent"]),
                float(row["waste_treatment_open_dump_percent"]),
                controlled_dumpsite_percent,
            ]
            all_nan_fill = all(np.isnan(value) for value in landfill_inputs)
            total_fill = sum(0 if np.isnan(x) else x for x in landfill_inputs) / 100
            diversions = [
                compost_fraction,
                anaerobic_fraction,
                combustion_fraction,
                recycling_fraction,
            ]
            all_nan_div = all(np.isnan(value) for value in diversions)

            # First case to check: all diversions and landfills are 0. Use defaults.
            self.diversion_defaults = False
            self.landfill_split_defaults = False
            # decision: diversion-defaults
            if all_nan_fill and all_nan_div:
                if iso3 in defaults_2019.FRACTION_COMPOSTED_COUNTRY:
                    compost_fraction = defaults_2019.FRACTION_COMPOSTED_COUNTRY[iso3]
                    self.diversion_defaults = True
                elif region in defaults_2019.FRACTION_COMPOSTED:
                    compost_fraction = defaults_2019.FRACTION_COMPOSTED[region]
                    self.diversion_defaults = True
                else:
                    compost_fraction = 0.0

                if iso3 in defaults_2019.FRACTION_INCINERATED_COUNTRY:
                    combustion_fraction = defaults_2019.FRACTION_INCINERATED_COUNTRY[iso3]
                    self.diversion_defaults = True
                elif region in defaults_2019.FRACTION_INCINERATED:
                    combustion_fraction = defaults_2019.FRACTION_INCINERATED[region]
                    self.diversion_defaults = True
                else:
                    combustion_fraction = 0.0

                if iso3 in ["CAN", "CHE", "DEU"]:
                    split_fractions = {
                        "landfill_w_capture": 0.0,
                        "landfill_wo_capture": 1.0,
                        "dumpsite": 0.0,
                    }
                else:
                    if iso3 in defaults_2019.FRACTION_OPEN_DUMPED_COUNTRY:
                        split_fractions = {
                            "landfill_w_capture": 0.0,
                            "landfill_wo_capture": defaults_2019.FRACTION_LANDFILLED_COUNTRY[
                                iso3
                            ],
                            "dumpsite": defaults_2019.FRACTION_OPEN_DUMPED_COUNTRY[iso3],
                        }
                        self.landfill_split_defaults = True
                    elif region in defaults_2019.FRACTION_OPEN_DUMPED:
                        split_fractions = {
                            "landfill_w_capture": 0.0,
                            "landfill_wo_capture": defaults_2019.FRACTION_LANDFILLED[
                                region
                            ],
                            "dumpsite": defaults_2019.FRACTION_OPEN_DUMPED[region],
                        }
                        self.landfill_split_defaults = True
                    else:
                        if site_type_defaults.landfill_is_default(iso3, income_id):
                            split_fractions = {
                                "landfill_w_capture": 0,
                                "landfill_wo_capture": 1,
                                "dumpsite": 0.0,
                            }
                        else:
                            split_fractions = {
                                "landfill_w_capture": 0,
                                "landfill_wo_capture": 0,
                                "dumpsite": 1,
                            }

            # Second case to check: all diversions are nan, but landfills are not. Use defaults for diversions if landfills sum to less than 1
            # This assumes that entered data is incomplete. Also, normalize landfills to sum to 1.
            # Caveat: if landfills sum to 1, assume diversions are supposed to be 0.
            elif all_nan_div and total_fill > 0.99:
                split_fractions = {
                    "landfill_w_capture": np.nan_to_num(
                        row["waste_treatment_sanitary_landfill_landfill_gas_system_percent"]
                    )
                    / 100,
                    "landfill_wo_capture": (
                        np.nan_to_num(row["waste_treatment_controlled_landfill_percent"])
                        + np.nan_to_num(row["waste_treatment_landfill_unspecified_percent"])
                    )
                    / 100,
                    "dumpsite": np.nan_to_num(row["waste_treatment_open_dump_percent"])
                    / 100,
                    "controlled_dumpsite": np.nan_to_num(controlled_dumpsite_percent) / 100,
                }
            elif all_nan_div and total_fill < 0.99:
                if iso3 in defaults_2019.FRACTION_COMPOSTED_COUNTRY:
                    compost_fraction = defaults_2019.FRACTION_COMPOSTED_COUNTRY[iso3]
                    self.diversion_defaults = True
                elif region in defaults_2019.FRACTION_COMPOSTED:
                    compost_fraction = defaults_2019.FRACTION_COMPOSTED[region]
                    self.diversion_defaults = True
                else:
                    compost_fraction = 0.0

                if iso3 in defaults_2019.FRACTION_INCINERATED_COUNTRY:
                    combustion_fraction = defaults_2019.FRACTION_INCINERATED_COUNTRY[iso3]
                    self.diversion_defaults = True
                elif region in defaults_2019.FRACTION_INCINERATED:
                    combustion_fraction = defaults_2019.FRACTION_INCINERATED[region]
                    self.diversion_defaults = True
                else:
                    combustion_fraction = 0.0

                split_fractions = {
                    "landfill_w_capture": np.nan_to_num(
                        row["waste_treatment_sanitary_landfill_landfill_gas_system_percent"]
                    )
                    / 100,
                    "landfill_wo_capture": (
                        np.nan_to_num(row["waste_treatment_controlled_landfill_percent"])
                        + np.nan_to_num(row["waste_treatment_landfill_unspecified_percent"])
                    )
                    / 100,
                    "dumpsite": np.nan_to_num(row["waste_treatment_open_dump_percent"])
                    / 100,
                    "controlled_dumpsite": np.nan_to_num(controlled_dumpsite_percent) / 100,
                }

            # Third case to check: all landfills are nan, but diversions are not. Use defaults for landfills
            elif all_nan_fill:
                if iso3 in ["CAN", "CHE", "DEU"]:
                    split_fractions = {
                        "landfill_w_capture": 0.0,
                        "landfill_wo_capture": 1.0,
                        "dumpsite": 0.0,
                    }
                else:
                    if iso3 in defaults_2019.FRACTION_OPEN_DUMPED_COUNTRY:
                        split_fractions = {
                            "landfill_w_capture": 0.0,
                            "landfill_wo_capture": defaults_2019.FRACTION_LANDFILLED_COUNTRY[
                                iso3
                            ],
                            "dumpsite": defaults_2019.FRACTION_OPEN_DUMPED_COUNTRY[iso3],
                        }
                        self.landfill_split_defaults = True
                    elif region in defaults_2019.FRACTION_OPEN_DUMPED:
                        split_fractions = {
                            "landfill_w_capture": 0.0,
                            "landfill_wo_capture": defaults_2019.FRACTION_LANDFILLED[
                                region
                            ],
                            "dumpsite": defaults_2019.FRACTION_OPEN_DUMPED[region],
                        }
                        self.landfill_split_defaults = True
                    else:
                        if site_type_defaults.landfill_is_default(iso3, income_id):
                            split_fractions = {
                                "landfill_w_capture": 0.0,
                                "landfill_wo_capture": 1.0,
                                "dumpsite": 0.0,
                            }
                        else:
                            split_fractions = {
                                "landfill_w_capture": 0.0,
                                "landfill_wo_capture": 0.0,
                                "dumpsite": 1.0,
                            }

            # decision: city-treatment-buckets
            # Fourth case to check: imported non-nan values in both landfills and diversions. Use the values.
            else:
                split_fractions = {
                    "landfill_w_capture": np.nan_to_num(
                        row["waste_treatment_sanitary_landfill_landfill_gas_system_percent"]
                    )
                    / 100,
                    "landfill_wo_capture": (
                        np.nan_to_num(row["waste_treatment_controlled_landfill_percent"])
                        + np.nan_to_num(row["waste_treatment_landfill_unspecified_percent"])
                    )
                    / 100,
                    "dumpsite": np.nan_to_num(row["waste_treatment_open_dump_percent"])
                    / 100,
                    "controlled_dumpsite": np.nan_to_num(controlled_dumpsite_percent) / 100,
                }

            # Normalize landfills to 1
            split_total = sum([x for x in split_fractions.values()])
            if split_total == 0:
                if site_type_defaults.landfill_is_default(iso3, income_id):
                    split_fractions = {
                        "landfill_w_capture": 0.0,
                        "landfill_wo_capture": 1.0,
                        "dumpsite": 0.0,
                    }
                else:
                    split_fractions = {
                        "landfill_w_capture": 0.0,
                        "landfill_wo_capture": 0.0,
                        "dumpsite": 1.0,
                    }
            split_total = sum([x for x in split_fractions.values()])
            for site in split_fractions.keys():
                split_fractions[site] /= split_total

            # Replace diversion NaN values with 0
            (
                compost_fraction,
                anaerobic_fraction,
                combustion_fraction,
                recycling_fraction,
            ) = [
                np.nan_to_num(x)
                for x in [
                    compost_fraction,
                    anaerobic_fraction,
                    combustion_fraction,
                    recycling_fraction,
                ]
            ]

            # if self.iso3 == 'NGA':
            #     self.split_fractions = {'landfill_w_capture': 0.0, 'landfill_wo_capture': 0.0, 'dumpsite': 1.0}
            # Instantiate landfills
            # self.landfill_w_capture = Landfill(self, 1990, 2051, 'landfill', 1, fraction_of_waste=self.split_fractions['landfill_w_capture'], gas_capture=True)
            # self.landfill_wo_capture = Landfill(self, 1990, 2051, 'landfill', 1, fraction_of_waste=self.split_fractions['landfill_wo_capture'], gas_capture=False)
            # self.dumpsite = Landfill(self, 1990, 2051, 'dumpsite', 0.4, fraction_of_waste=self.split_fractions['dumpsite'], gas_capture=False)

            # landfills = [self.landfill_w_capture, self.landfill_wo_capture, self.dumpsite]
            # Only running model on landfills with non-zero waste reduces computation
            # non_zero_landfills = [x for x in self.landfills if x.fraction_of_waste > 0]

            divs = {}

            div_fractions_dict = {
                "compost": compost_fraction,
                "anaerobic": anaerobic_fraction,
                "combustion": combustion_fraction,
                "recycling": recycling_fraction,
            }

            # Normalize diversion fractions to sum to 1 if they exceed it
            s = sum(x for x in div_fractions_dict.values())
            if s > 1:
                for div in div_fractions_dict:
                    div_fractions_dict[div] /= s
            assert (
                sum(x for x in div_fractions_dict.values()) <= 1
            ), "Diversion fractions sum to more than 1"
            div_fractions = pd.DataFrame(div_fractions_dict, index=years)

            # decision: composition-after-diversion
            # The survey weighed the waste left after diversion, so add back what each
            # pathway took; diverting from the result leaves the surveyed composition
            # (before the rejects SWEET landfills too). mef_compost stays as worked out
            # above: it depends only on food against green, which the add-back keeps,
            # since every pathway that takes one takes the other.
            if composition_after_diversion:
                if self.waste_fractions_defaults:
                    raise ValueError(
                        f"{self.city_name}: composition_after_diversion was given, but "
                        "the city has no usable composition of its own, so it takes "
                        "the default, which is already what a city generates."
                    )
                generated = after_diversion.composition_before_diversion(
                    waste_fractions.iloc[0].to_dict(),
                    div_fractions_dict,
                    self.div_components,
                )
                waste_fractions = pd.DataFrame(generated, index=years)

            # # Use IPCC defaults if no data
            # if s == 0:
            #     self.div_fractions['compost'] = defaults.fraction_composted[self.region]
            #     self.div_fractions['combustion'] = defaults.fraction_incinerated[self.region]

            # UN Habitat has its own data import procedure
            # if data_source == 'UN Habitat':
            # pass
            # #self.changed_diversion, self.input_problems, self.div_component_fractions, self.divs = self.check_masses_un()

            # # Determine diversion waste type fractions
            # total_recovered_materials_with_rejects = float(row['total_recovered_materials_with_rejects'])
            # organic_waste_recovered = float(row['organic_waste_recovered'])
            # glass_recovered = float(row['glass_recovered'])
            # metal_recovered = float(row['metal_recovered'])
            # paper_or_cardboard = float(row['paper_or_cardboard'])
            # total_plastic_recovered = float(row['total_plastic_recovered'])
            # mixed_waste = float(row['mixed_waste'])
            # other_waste = float(row['other_waste'])
            # div_component_fractions, self.divs = self.determine_component_fractions_un()

            # # Calculate generated waste masses
            # waste_masses = {x: waste_fractions[x] * waste_mass for x in waste_fractions.keys()}
            # #self.changed_diversion, self.input_problems, self.div_component_fractions, self.divs = self.check_masses(self.div_fractions, self.divs)

            # # Adjust diversion waste type fractions (div_component_fractions) to make sure more waste is not diverted than generated
            # changed_diversion, input_problems, div_component_fractions, divs = self.check_masses_v2(self.div_fractions, self.div_component_fractions)
            # else:
            # Determine diversion waste type fractions
            def calculate_component_fractions(
                waste_fractions: WasteFractions, div_type: str
            ) -> WasteFractions:
                components = self.div_components[div_type]
                filtered_fractions = {
                    waste: waste_fractions[waste].at[2000] for waste in components
                }
                total = sum(filtered_fractions.values())
                normalized_fractions = {
                    waste: fraction / total
                    for waste, fraction in filtered_fractions.items()
                }
                return normalized_fractions

            div_component_fractions = DivComponentFractionsDF(
                compost=pd.DataFrame(
                    calculate_component_fractions(waste_fractions, "compost"), index=years
                ),
                anaerobic=pd.DataFrame(
                    calculate_component_fractions(waste_fractions, "anaerobic"), index=years
                ),
                combustion=pd.DataFrame(
                    calculate_component_fractions(waste_fractions, "combustion"),
                    index=years,
                ),
                recycling=pd.DataFrame(
                    calculate_component_fractions(waste_fractions, "recycling"), index=years
                ),
            )

            non_compostable_not_targeted_total = sum(
                [
                    self.non_compostable_not_targeted[x]
                    * div_component_fractions.compost.loc[2000, x]
                    for x in div_components["compost"]
                ]
            )
            non_compostable_not_targeted_total = pd.Series(
                non_compostable_not_targeted_total, index=years
            )
            if non_compostable_not_targeted_total.isna().all():
                non_compostable_not_targeted_total = pd.Series(0, index=years)

            gas_capture_efficiency = pd.Series(
                gas_capture.GAS_CAPTURE_EFFICIENCY["landfill"], index=years
            )

            waste_mass = pd.Series(waste_mass, index=years)

            city_instance_attrs = {
                "city_name": self.city_name,
                "country": country,
                "components": components,
                "div_components": div_components,
                "waste_types": self.waste_types,
                "unprocessable": self.unprocessable,
                "non_compostable_not_targeted": self.non_compostable_not_targeted,
                "combustion_reject_rate": self.combustion_reject_rate,
                "recycling_reject_rates": self.recycling_reject_rates,
            }

            waste_masses = {
                x: waste_mass.at[2000] * waste_fractions.loc[2000, x]
                for x in self.waste_types
            }
            waste_masses = WasteMasses(**waste_masses)

            split_fractions_old = split_fractions
            split_fractions = SplitFractions(
                landfill_w_capture=split_fractions_old["landfill_w_capture"],
                landfill_wo_capture=split_fractions_old["landfill_wo_capture"],
                dumpsite=split_fractions_old["dumpsite"],
                # The default splits above name only the other three.
                controlled_dumpsite=split_fractions_old.get("controlled_dumpsite", 0.0),
            )

            waste_masses_df = waste_fractions.multiply(waste_mass, axis=0)
            waste_generated_df = WasteGeneratedDF.create(
                waste_masses_df,
                MODEL_START_YEAR,
                MODEL_END_YEAR,
                year_of_data_pop,
                growth_rate_historic,
                growth_rate_future,
                population_series=population_series,
            )

            # Assign to CityParameters
            baseline = CityParameters(
                waste_fractions=waste_fractions,
                div_fractions=div_fractions,
                split_fractions=split_fractions,
                div_component_fractions=div_component_fractions,
                precip=precip,
                growth_rate_historic=growth_rate_historic,
                growth_rate_future=growth_rate_future,
                population_series=population_series,
                city_growth_rate_historic=city_growth_historic,
                city_growth_rate_future=city_growth_future,
                waste_per_capita=waste_per_capita,
                precip_zone=precip_zone,
                gas_capture_efficiency=gas_capture_efficiency,
                mef_compost=mef_compost,
                waste_mass=pd.Series(waste_mass, index=years),
                waste_masses=waste_masses,
                year_of_data_pop=year_of_data_pop,
                year_of_data_msw=year_of_data_msw,
                scenario=0,
                implement_year=None,
                divs_df=None,
                waste_generated_df=waste_generated_df,
                city_instance_attrs=city_instance_attrs,
                population=population,
                temp=temperature,
                temperature=temperature,
                waste_burning_emissions=None,
                non_compostable_not_targeted_total=non_compostable_not_targeted_total,
                dump_depth=_row_dump_depth(row),
                source_pop=data_source,
            )
            self.baseline_parameters = baseline

            # Check masses consistency
            self._check_masses_v2(scenario=0)
            if baseline.input_problems:
                print("Input problems detected in baseline parameters.")
                return

            self._calculate_net_masses()
            if (baseline.net_masses < 0).any().any():
                print(f"Invalid new value")
                return

            self._calculate_divs()

    def finish_sites_prep(self):
        """
        Finalizes the preparation of site data for modeling.
        Returns:
            None
        """
        baseline = self.baseline_parameters
        baseline._singapore_k()

        self._check_masses_v2(scenario=0, advanced_baseline=True)

        if baseline.input_problems:
            raise ValueError("Invalid new values")

        self._calculate_net_masses(scenario=0, advanced_baseline=True)
        if (baseline.net_masses < 0).any().any():
            raise ValueError("Invalid new values")

        baseline.divs_df = DivsDF.create_advanced_baseline(
            baseline.divs,
            baseline.year_of_data_pop,
            baseline.growth_rate_historic,
            baseline.growth_rate_future,
        )

        landfills = baseline.sites_info_dict["associated_sites"]
        lifespans = baseline.sites_info_dict["lifespans"]
        site_types = baseline.sites_info_dict["site_types"]
        mcfs = baseline.sites_info_dict["mcfs"]
        gas_capture_efficiencies = baseline.sites_info_dict["gascap_effs"]
        gas_capture_presences = [True if x > 0 else False for x in gas_capture_efficiencies]
        latitudes_longitudes = baseline.sites_info_dict["latlons"]
        fractions_of_city_waste = baseline.sites_info_dict["percent_waste_to_sites"]
        oxidation_values = baseline.sites_info_dict["ox_values"]
        rmi_ids = landfills

        city_params_dict = baseline.update_cityparams_dict()

        baseline.landfills = []
        for i, landfill in enumerate(landfills):
            new_landfill = Landfill(
                open_date=lifespans[i][0],
                close_date=lifespans[i][1],
                site_type=site_types[i],
                mcf=pd.Series(mcfs[i], index=range(lifespans[i][0], MODEL_END_YEAR + 1)),
                city_params_dict=city_params_dict,
                city_instance_attrs=baseline.city_instance_attrs,
                landfill_index=i,
                # fraction_of_waste=new_landfill_fracs[i],
                gas_capture=gas_capture_presences[i],
                scenario=0,
                new_baseline=True,
                gas_capture_efficiency=pd.Series(
                    gas_capture_efficiencies[i], index=range(lifespans[i][0], MODEL_END_YEAR + 1)
                ),
                # flaring=pd.Series(flaring, index=year_range),
                # leachate_circulate=leachate_circulate[i],
                fraction_of_waste_vector=pd.Series(
                    fractions_of_city_waste[i], index=self.years_range
                ),
                advanced=True,
                latlon=latitudes_longitudes[i],
                ks=baseline.ks,
                oxidation_factor=pd.Series(
                    oxidation_values[i], index=range(lifespans[i][0], MODEL_END_YEAR + 1)
                ),
                rmi_id=rmi_ids[i],
            )
            baseline.landfills.append(new_landfill)

        waste_masses_df = pd.DataFrame(
            baseline.waste_masses.model_dump(), index=self.years_range
        )
        baseline.waste_generated_df = WasteGeneratedDF.create(
            waste_masses_df,
            MODEL_START_YEAR,
            MODEL_END_YEAR,
            baseline.year_of_data_pop,
            baseline.growth_rate_historic,
            baseline.growth_rate_future,
        )

        baseline.repopulate_attr_dicts()
        for i, landfill in enumerate(baseline.landfills):
            # Might be able to do this more efficienctly...i'm looping over the pre implementation years twice sort of
            landfill.waste_mass_df = LandfillWasteMassDF.create_advanced(
                waste_generated_df=baseline.waste_generated_df.df,
                divs_df=baseline.divs_df,
                fraction_of_waste_series=landfill.fraction_of_waste_vector,
            ).df

        # scenario_parameters.repopulate_attr_dicts() # does this need to come sooner? Does anything in the above functions rely on the attr dicts?
        for landfill in baseline.landfills:
            landfill.estimate_emissions(skip_ox=True)

        self.estimate_diversion_emissions(scenario=0)
        self.sum_landfill_emissions(scenario=0)

    def model_city_via_sites(self, row, linker, for_trace=False):
        """

        Handler function for modeling cities with site-by-site data.
        Args:
            row (tuple): row[0] is the index of the row in the dataframe used for input,
            row[1] is the row itself.
        Returns:
            None

        """

        if row[1]["waste_composition_data_source"] == "SINIR":
            self.sinar_city_and_site(row, linker, for_trace=True)

    def sinar_city_and_site(self, row, linker, for_trace=False):
        """
        Special loading function for Brazil data.

        Args:
            row (tuple): row[0] is the index of the row in the dataframe used for input,
            row[1] is the row itself.

        Returns:
            None
        """
        # Basic information
        # idx = row[0]
        row = row[1]
        self.years_range = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)

        # Import basic information
        basics_dict = self.import_basics(row)
        data_source_pop = basics_dict["data_source_pop"]
        year_of_data_pop = basics_dict["year_of_data_pop"]
        year_of_data_msw = basics_dict["year_of_data_msw"]
        population = basics_dict["population"]
        growth_rate_historic = basics_dict["growth_rate_historic"]
        growth_rate_future = basics_dict["growth_rate_future"]
        # None on the non-trace (wastemap/DST) path -> frozen-CAGR fallback.
        population_series = basics_dict.get("population_series")
        waste_mass = basics_dict["waste_mass"]
        waste_per_capita = basics_dict["waste_per_capita"]
        waste_fractions = basics_dict["waste_fractions"]
        waste_mass_defaults = basics_dict["waste_mass_defaults"]
        waste_fractions_defaults = basics_dict["waste_fractions_defaults"]
        mef_compost = basics_dict["mef_compost"]
        precip = basics_dict["precip"]
        precip_zone = basics_dict["precip_zone"]
        temperature = basics_dict["temperature"]
        waste_masses = basics_dict["waste_masses"]
        waste_generated_df = basics_dict["waste_generated_df"]
        self.latitude = basics_dict["latitude"]
        self.longitude = basics_dict["longitude"]

        # Import div fractions
        div_dict = self.import_div_fractions(
            row,
            waste_fractions,
            waste_generated_df,
        )
        div_fractions = div_dict["div_fractions"]
        diversion_defaults = div_dict["diversion_defaults"]
        div_component_fractions = div_dict["div_component_fractions"]
        divs = div_dict["divs"]
        non_compostable_not_targeted_total = div_dict[
            "non_compostable_not_targeted_total"
        ]

        city_instance_attrs = {
            "city_name": self.city_name,
            "country": self.country,
            "components": self.components,
            "div_components": self.div_components,
            "waste_types": self.waste_types,
            "unprocessable": self.unprocessable,
            "non_compostable_not_targeted": self.non_compostable_not_targeted,
            "combustion_reject_rate": self.combustion_reject_rate,
            "recycling_reject_rates": self.recycling_reject_rates,
        }

        defaults_used = {
            "Waste Mass": waste_mass_defaults,
            "Waste Fractions": waste_fractions_defaults,
            "Diversion": diversion_defaults,
            "Landfill Fractions": False,
        }

        # Make a CityParameters instance
        baseline = CityParameters(
            waste_fractions=waste_fractions,
            div_fractions=div_fractions,
            div_component_fractions=div_component_fractions,
            precip=precip,
            growth_rate_historic=growth_rate_historic,
            growth_rate_future=growth_rate_future,
            waste_per_capita=waste_per_capita,
            precip_zone=precip_zone,
            mef_compost=mef_compost,
            waste_mass=pd.Series(waste_mass, index=self.years_range),
            waste_masses=waste_masses,
            year_of_data_pop=year_of_data_pop,
            year_of_data_msw=year_of_data_msw,
            scenario=0,
            implement_year=None,
            divs_df=None,
            city_instance_attrs=city_instance_attrs,
            population=population,
            temp=temperature,
            temperature=temperature,
            waste_burning_emissions=None,
            non_compostable_not_targeted_total=non_compostable_not_targeted_total,
            source_pop=data_source_pop,
            waste_generated_df=waste_generated_df,
            divs=divs,
            defaults_used=defaults_used,
        )
        self.baseline_parameters = baseline
        baseline._singapore_k(advanced_baseline=True)

        self._check_masses_v2(scenario=0, advanced_baseline=True)

        if baseline.input_problems:
            raise ValueError("Invalid new values")

        self._calculate_net_masses(scenario=0, advanced_baseline=True)
        if (baseline.net_masses < 0).any().any():
            raise ValueError("Invalid new values")

        baseline.divs_df = DivsDF.create_advanced_baseline(
            baseline.divs,
            baseline.year_of_data_pop,
            baseline.growth_rate_historic,
            baseline.growth_rate_future,
        )

        # Set up landfills
        get_site_type_idx = {
            "Sanitary Landfill": 0,
            "Controlled Dumpsite": 1,
            "Dumpsite": 2,
        }
        # MCF by site type; see SWEET_python.mcf for the values and the depth rule.
        mcf_options = dict(mcf_defaults.MCF_BY_SITE_TYPE_NAME)
        ox_options = oxidation.OX_OPTIONS_BY_SITE_TYPE_NAME
        gas_eff_options = gas_capture.GAS_CAPTURE_EFFICIENCY_BY_SITE_TYPE_NAME
        # No depth is available on this path. None means "unknown", which keeps
        # MCF at the uncategorised per-type value; it is not read as shallow.
        depth = None
        landfills = linker["site_id"].unique().tolist()
        lifespans = {}
        site_types = {}
        mcfs = {}
        gas_capture_presences = {}
        oxidation_values = {}
        gas_capture_efficiencies = {}
        fractions_of_city_waste = {}
        latitudes_longitudes = {}
        rmi_ids = {}
        if (linker["ctf_year"].unique().shape[0] == 1) and (len(landfills) > 1):
            # We have multiple landfills and only one year, so we have to assume they exist in perpetuity
            for landfill in landfills:
                site_data = linker.loc[linker["site_id"] == landfill].sort_values(
                    by="ctf_year", ascending=False
                )
                site_data = site_data.loc[
                    site_data["ctf_percent_of_waste_sent"] > 0
                ].reset_index(drop=True)
                opens = linker.loc[
                    linker["site_id"] == landfill, "site_year_landfill_opened"
                ].unique()
                earliest_mention_in_data = int(site_data["ctf_year"].iat[-1])
                if len(opens) == 1 and np.isnan(opens[0]):
                    open = MODEL_START_YEAR
                else:
                    open = int(sorted(opens)[0])
                closes = linker.loc[
                    linker["site_id"] == landfill, "site_landfill_closure_year"
                ].unique()
                last_mention_in_data = int(site_data["ctf_year"].iat[0])
                if len(closes) == 1 and np.isnan(closes[0]):
                    close = MODEL_END_YEAR
                else:
                    close = int(sorted(closes, reverse=True)[0])
                    if last_mention_in_data > close:
                        close = last_mention_in_data
                lifespans[landfill] = (open, close)

                site_type = site_data.at[0, "site_type"]
                site_types[landfill] = site_type
                site_type_idx = get_site_type_idx[site_type]
                mcfs[landfill] = mcf_defaults.mcf_for_site(site_type_idx, depth)
                if "Yes" in site_data["fgc_lfg_collection_system_in_place"].unique():
                    gas_capture_presences[landfill] = True
                    oxidation_values[landfill] = ox_options["ox_cap"][site_type]
                else:
                    gas_capture_presences[landfill] = False
                    oxidation_values[landfill] = ox_options["ox_nocap"][site_type]
                gas_capture_efficiencies[landfill] = gas_eff_options[site_type]
                wastefrac = site_data[["ctf_year", "ctf_percent_of_waste_sent"]]
                fractions_of_city_waste[landfill] = (
                    wastefrac.set_index("ctf_year")[
                        "ctf_percent_of_waste_sent"
                    ].reindex(self.years_range, fill_value=0.0)
                ) / 100
                # This isn't good enough yet needs to be smarter.
                if open < earliest_mention_in_data:
                    fractions_of_city_waste[landfill].loc[open:close] = (
                        wastefrac["ctf_percent_of_waste_sent"].iat[-1] / 100
                    )
                if close > last_mention_in_data:
                    fractions_of_city_waste[landfill].loc[
                        last_mention_in_data:close
                    ] = (wastefrac["ctf_percent_of_waste_sent"].iat[0] / 100)
                latitudes_longitudes[landfill] = (
                    site_data.at[0, "site_latitude"],
                    site_data.at[0, "site_longitude"],
                )
                rmi_ids[landfill] = int(landfill)
        else:
            for landfill in landfills:
                earliest_landfill = False
                last_landfill = False
                site_data = linker.loc[linker["site_id"] == landfill].sort_values(
                    by="ctf_year", ascending=False
                )
                site_data = site_data.loc[
                    site_data["ctf_percent_of_waste_sent"] > 0
                ].reset_index(drop=True)
                if site_data.shape[0] == 0:
                    landfills = landfills[landfills != landfill]
                    linker = linker[linker["site_id"] != landfill]
                    continue
                if (
                    linker.sort_values(by="ctf_year", ascending=True)
                    .reset_index(drop=True)
                    .at[0, "site_id"]
                    == landfill
                ):
                    earliest_landfill = True
                if (
                    linker.sort_values(by="ctf_year", ascending=False)
                    .reset_index(drop=True)
                    .at[0, "site_id"]
                    == landfill
                ):
                    last_landfill = True
                opens = linker.loc[
                    linker["site_id"] == landfill, "site_year_landfill_opened"
                ].unique()
                earliest_mention_in_data = int(site_data["ctf_year"].iat[-1])
                if len(opens) == 1 and np.isnan(opens[0]):
                    if earliest_landfill:
                        open = MODEL_START_YEAR
                    else:
                        open = earliest_mention_in_data
                else:
                    open = int(sorted(opens)[0])
                closes = linker.loc[
                    linker["site_id"] == landfill, "site_landfill_closure_year"
                ].unique()
                last_mention_in_data = int(site_data["ctf_year"].iat[0])
                if len(closes) == 1 and np.isnan(closes[0]):
                    if last_landfill:
                        close = MODEL_END_YEAR
                    else:
                        close = last_mention_in_data
                else:
                    close = int(sorted(closes, reverse=True)[0])
                    if last_mention_in_data > close:
                        close = last_mention_in_data
                lifespans[landfill] = (open, close)

                site_type = site_data.at[0, "site_type"]
                site_types[landfill] = site_type
                site_type_idx = get_site_type_idx[site_type]
                mcfs[landfill] = mcf_defaults.mcf_for_site(site_type_idx, depth)
                if "Yes" in site_data["fgc_lfg_collection_system_in_place"].unique():
                    gas_capture_presences[landfill] = True
                    oxidation_values[landfill] = ox_options["ox_cap"][site_type]
                    gas_capture_efficiencies[landfill] = gas_eff_options[site_type]
                else:
                    gas_capture_presences[landfill] = False
                    oxidation_values[landfill] = ox_options["ox_nocap"][site_type]
                    gas_capture_efficiencies[landfill] = 0

                wastefrac = site_data[["ctf_year", "ctf_percent_of_waste_sent"]]
                fractions_of_city_waste[landfill] = (
                    wastefrac.set_index("ctf_year")[
                        "ctf_percent_of_waste_sent"
                    ].reindex(self.years_range, fill_value=0.0)
                ) / 100
                # This isn't good enough yet needs to be smarter.
                if open < earliest_mention_in_data:
                    fractions_of_city_waste[landfill].loc[open:close] = (
                        wastefrac["ctf_percent_of_waste_sent"].iat[-1] / 100
                    )
                if close > last_mention_in_data:
                    fractions_of_city_waste[landfill].loc[
                        last_mention_in_data:close
                    ] = (wastefrac["ctf_percent_of_waste_sent"].iat[0] / 100)
                latitudes_longitudes[landfill] = (
                    site_data.at[0, "site_latitude"],
                    site_data.at[0, "site_longitude"],
                )
                rmi_ids[landfill] = int(landfill)

        # Make sure that the fractions of waste to landfills sum to 1 and there's no gaps between years starting after first landfill opens
        fractions_of_waste_to_landfills = pd.DataFrame(fractions_of_city_waste)

        def check_for_landfill_gaps(
            fractions_of_waste_to_landfills, pass_check_sum=False
        ):
            if not pass_check_sum:
                if fractions_of_waste_to_landfills.sum(axis=1).max() > (1 + 1e-5):
                    raise ValueError("Landfill fractions sum to more than 1")
            earliest_landfill_year = fractions_of_waste_to_landfills[
                fractions_of_waste_to_landfills.sum(axis=1) > 0
            ].index[0]
            last_landfill_year = fractions_of_waste_to_landfills[
                fractions_of_waste_to_landfills.sum(axis=1) > 0
            ].index[-1]
            if (
                fractions_of_waste_to_landfills.loc[
                    earliest_landfill_year:last_landfill_year
                ]
                .sum(axis=1)
                .max()
                < 1
            ):
                raise ValueError("Waste not allocated for all years")
            return earliest_landfill_year, last_landfill_year

        earliest_landfill_year, last_landfill_year = check_for_landfill_gaps(
            fractions_of_waste_to_landfills, pass_check_sum=True
        )

        # Normalize fractions of waste to landfills to sum to 1
        row_sums = fractions_of_waste_to_landfills.sum(axis=1)
        fractions_of_waste_to_landfills = fractions_of_waste_to_landfills.div(
            row_sums, axis=0
        ).fillna(0) #.infer_objects(copy=False)

        # Make a fake landfill if no data for old landfills
        if earliest_landfill_year > MODEL_START_YEAR:
            open = MODEL_START_YEAR
            close = earliest_landfill_year - 1
            lifespans["fake_landfill_early"] = (open, close)
            site_types["fake_landfill_early"] = (
                linker.sort_values(by="ctf_year", ascending=True)
                .reset_index(drop=True)
                .at[0, "site_type"]
            )
            mcfs["fake_landfill_early"] = mcf_options[site_types["fake_landfill_early"]]
            gas_capture_presence = (
                linker.sort_values(by="ctf_year", ascending=True)
                .reset_index(drop=True)
                .at[0, "fgc_lfg_collection_system_in_place"]
                == "Yes"
            )
            gas_capture_presences["fake_landfill_early"] = gas_capture_presence
            if gas_capture_presences["fake_landfill_early"]:
                oxidation_values["fake_landfill_early"] = ox_options["ox_cap"][
                    site_types["fake_landfill_early"]
                ]
            else:
                oxidation_values["fake_landfill_early"] = ox_options["ox_nocap"][
                    site_types["fake_landfill_early"]
                ]
            gas_capture_efficiencies["fake_landfill_early"] = gas_eff_options[
                site_types["fake_landfill_early"]
            ]
            fraction_of_city_waste = pd.Series(0, index=self.years_range)
            fraction_of_city_waste.loc[open:close] = 1.0
            fractions_of_city_waste["fake_landfill_early"] = fraction_of_city_waste
            latitudes_longitudes["fake_landfill_early"] = (self.lat, self.lon)
            rmi_ids["fake_landfill_early"] = 999999999
            landfills.append("fake_landfill_early")

        _, _ = check_for_landfill_gaps(fractions_of_waste_to_landfills)

        city_params_dict = baseline.update_cityparams_dict()

        baseline.landfills = []
        for i, landfill in enumerate(landfills):
            new_landfill = Landfill(
                open_date=lifespans[landfill][0],
                close_date=lifespans[landfill][1],
                site_type=site_types[landfill],
                mcf=pd.Series(
                    mcfs[landfill], index=range(lifespans[landfill][0], MODEL_END_YEAR + 1)
                ),
                city_params_dict=city_params_dict,
                city_instance_attrs=baseline.city_instance_attrs,
                landfill_index=i,
                # fraction_of_waste=new_landfill_fracs[i],
                gas_capture=gas_capture_presences[landfill],
                scenario=0,
                new_baseline=True,
                gas_capture_efficiency=pd.Series(
                    gas_capture_efficiencies[landfill],
                    index=range(lifespans[landfill][0], MODEL_END_YEAR + 1),
                ),
                # flaring=pd.Series(flaring, index=year_range),
                # leachate_circulate=leachate_circulate[i],
                fraction_of_waste_vector=fractions_of_city_waste[landfill],
                advanced=True,
                latlon=latitudes_longitudes[landfill],
                ks=baseline.ks,
                oxidation_factor=oxidation_values[landfill],
                rmi_id=rmi_ids[landfill],
            )
            baseline.landfills.append(new_landfill)

        baseline.repopulate_attr_dicts()
        for i, landfill in enumerate(baseline.landfills):
            # Might be able to do this more efficienctly...i'm looping over the pre implementation years twice sort of
            landfill.waste_mass_df = LandfillWasteMassDF.create_advanced(
                waste_generated_df=baseline.waste_generated_df.df,
                divs_df=baseline.divs_df,
                fraction_of_waste_series=landfill.fraction_of_waste_vector,
            ).df

        # scenario_parameters.repopulate_attr_dicts() # does this need to come sooner? Does anything in the above functions rely on the attr dicts?

        # if not hasattr(baseline.landfills[0], 'gas_capture_efficiency'):
        #     baseline.landfills[0].gas_capture_efficiency = 0.0

        if for_trace:
            for landfill in baseline.landfills:
                landfill.estimate_emissions(skip_ox=True, trace_monthly=True)

            self.estimate_diversion_emissions(scenario=0)
            self.sum_landfill_emissions(scenario=0, trace_monthly=True)
        else:
            for landfill in baseline.landfills:
                landfill.estimate_emissions(skip_ox=True)

            self.estimate_diversion_emissions(scenario=0)
            self.sum_landfill_emissions(scenario=0)

    def site_only_estimate(self, row=None, pop_data=None, income_id: Optional[str] = None):
        """
        For generating estimates for sites only

        Args:
            id (int): The ID of the site.
            df (DataFrame): The DataFrame containing site data.
            income_id: The country's World Bank income group, for a site with no
                recorded type (the shared site-type rule). SWEET holds no income
                table; without one, only region and named countries decide.

        Returns:
            None
        """
        # Basic information
        self.years_range = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)

        # Import basic information
        basics_dict = self.import_basics_site(row, pop_data)
        data_source_pop = basics_dict["data_source_pop"]
        year_of_data_pop = basics_dict["year_of_data_pop"]
        year_of_data_msw = basics_dict["year_of_data_msw"]
        population = basics_dict["population"]
        growth_rate_historic = basics_dict["growth_rate_historic"]
        growth_rate_future = basics_dict["growth_rate_future"]
        # None on the non-trace (wastemap/DST) path -> frozen-CAGR fallback.
        population_series = basics_dict.get("population_series")
        waste_mass = basics_dict["waste_mass"]
        waste_per_capita = basics_dict["waste_per_capita"]
        waste_fractions = basics_dict["waste_fractions"]
        waste_mass_defaults = basics_dict["waste_mass_defaults"]
        waste_fractions_defaults = basics_dict["waste_fractions_defaults"]
        mef_compost = basics_dict["mef_compost"]
        precip = basics_dict["precip"]
        precip_zone = basics_dict["precip_zone"]
        temperature = basics_dict["temperature"]
        waste_masses = basics_dict["waste_masses"]
        waste_generated_df = basics_dict["waste_generated_df"]
        self.latitude = self.lat
        self.longitude = self.lon

        # Import div fractions
        div_dict = self.import_div_fractions_site(
            row,
            waste_fractions,
            waste_generated_df,
        )
        div_fractions = div_dict["div_fractions"]
        diversion_defaults = div_dict["diversion_defaults"]
        div_component_fractions = div_dict["div_component_fractions"]
        divs = div_dict["divs"]
        non_compostable_not_targeted_total = div_dict[
            "non_compostable_not_targeted_total"
        ]

        city_instance_attrs = {
            "city_name": self.city_name,
            "country": self.country,
            "components": self.components,
            "div_components": self.div_components,
            "waste_types": self.waste_types,
            "unprocessable": self.unprocessable,
            "non_compostable_not_targeted": self.non_compostable_not_targeted,
            "combustion_reject_rate": self.combustion_reject_rate,
            "recycling_reject_rates": self.recycling_reject_rates,
        }

        defaults_used = {
            "Waste Mass": waste_mass_defaults,
            "Waste Fractions": waste_fractions_defaults,
            "Diversion": diversion_defaults,
            "Landfill Fractions": False,
        }

        # Make a CityParameters instance
        baseline = CityParameters(
            waste_fractions=waste_fractions,
            div_fractions=div_fractions,
            div_component_fractions=div_component_fractions,
            precip=precip,
            growth_rate_historic=growth_rate_historic,
            growth_rate_future=growth_rate_future,
            waste_per_capita=waste_per_capita,
            precip_zone=precip_zone,
            mef_compost=mef_compost,
            waste_mass=pd.Series(waste_mass, index=self.years_range),
            waste_masses=waste_masses,
            year_of_data_pop=year_of_data_pop,
            year_of_data_msw=year_of_data_msw,
            scenario=0,
            implement_year=None,
            divs_df=None,
            city_instance_attrs=city_instance_attrs,
            population=population,
            temp=temperature,
            temperature=temperature,
            waste_burning_emissions=None,
            non_compostable_not_targeted_total=non_compostable_not_targeted_total,
            source_pop=data_source_pop,
            waste_generated_df=waste_generated_df,
            divs=divs,
            defaults_used=defaults_used,
        )
        baseline.population_series = population_series
        self.baseline_parameters = baseline
        baseline._singapore_k(advanced_baseline=True)

        baseline.divs_df = DivsDF.create_advanced_baseline(
            baseline.divs,
            baseline.year_of_data_pop,
            baseline.growth_rate_historic,
            baseline.growth_rate_future,
            baseline.population_series,
        )

        # Set up landfills
        get_site_type_idx = {
            "Sanitary Landfill": 0,
            "Controlled Dumpsite": 1,
            "Dumpsite": 2,
        }
        ox_options = oxidation.OX_OPTIONS_BY_SITE_TYPE_NAME
        gas_eff_options = gas_capture.GAS_CAPTURE_EFFICIENCY_BY_SITE_TYPE_NAME
        # No depth is available on this path. None means "unknown", which keeps
        # MCF at the uncategorised per-type value; it is not read as shallow.
        depth = None
        site_type = row["Site Type"].values[0]
        if site_type not in get_site_type_idx.keys():
            site_type = site_type_defaults.default_site_type(self.iso3, income_id)
        site_type_idx = get_site_type_idx[site_type]
        city_params_dict = baseline.update_cityparams_dict()
        baseline.city_params_dict = city_params_dict
        baseline.landfills = []
        gas_capture_presence = row['has_gas_capture'].values[0]
        if gas_capture_presence == "Yes":
            gas_capture_presence = True
            oxidation_value = ox_options["ox_cap"][site_type]
        else:
            gas_capture_presence = False
            oxidation_value = ox_options["ox_nocap"][site_type]
        gas_capture_efficiency = gas_eff_options[site_type]
        mcf = mcf_defaults.mcf_for_site(site_type_idx, depth)
        open_date = row['Site Open Year'].fillna(MODEL_START_YEAR).values[0]
        # decision: waste-before-1970-is-zero
        if open_date < MODEL_START_YEAR:
            open_date = MODEL_START_YEAR
        close_date = row['Site Close Year'].fillna(MODEL_END_YEAR + 1).values[0]
        fration_of_waste_vector = _intake_years(self.years_range, open_date, close_date)
        new_landfill = Landfill(
            open_date=open_date,
            close_date=close_date,
            site_type=site_type,
            mcf=pd.Series(
                mcf, index=self.years_range
            ),
            city_params_dict=city_params_dict,
            city_instance_attrs=baseline.city_instance_attrs,
            landfill_index=0,
            gas_capture=gas_capture_presence,
            scenario=0,
            new_baseline=True,
            gas_capture_efficiency=pd.Series(
                gas_capture_efficiency,
                index=self.years_range,
            ),
            # flaring=pd.Series(flaring, index=year_range),
            # leachate_circulate=leachate_circulate[i],
            fraction_of_waste_vector=fration_of_waste_vector,
            advanced=True,
            latlon=(self.latitude, self.longitude),
            ks=baseline.ks,
            oxidation_factor=oxidation_value,
            rmi_id=row['RMI ID'].values[0],
        )
        baseline.landfills.append(new_landfill)

        baseline.repopulate_attr_dicts()
        for i, landfill in enumerate(baseline.landfills):
            # Might be able to do this more efficienctly...i'm looping over the pre implementation years twice sort of
            landfill.waste_mass_df = LandfillWasteMassDF.create_advanced(
                waste_generated_df=baseline.waste_generated_df.df,
                divs_df=baseline.divs_df,
                fraction_of_waste_series=landfill.fraction_of_waste_vector,
            ).df

        # scenario_parameters.repopulate_attr_dicts() # does this need to come sooner? Does anything in the above functions rely on the attr dicts?
        for landfill in baseline.landfills:
            landfill.estimate_emissions(skip_ox=True)

        self.estimate_diversion_emissions(scenario=0)
        self.sum_landfill_emissions(scenario=0)

    def site_only_estimate_trace(self, canonical_row=None, time_series_rows=None, pop_data=None):
        """
        For generating estimates for sites only

        Args:
            id (int): The ID of the site.
            df (DataFrame): The DataFrame containing site data.

        Returns:
            None
        """
        # Basic information
        self.years_range = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)

        # Import basic information
        basics_dict = self.import_basics_site(canonical_row, pop_data, usecase="trace", time_series_rows=time_series_rows)
        data_source_pop = basics_dict["data_source_pop"]
        year_of_data_pop = basics_dict["year_of_data_pop"]
        year_of_data_msw = basics_dict["year_of_data_msw"]
        if (year_of_data_msw is None) or (pd.isna(year_of_data_msw)):
            year_of_data_msw = 2025
        if (year_of_data_pop is None) or (pd.isna(year_of_data_pop)):
            year_of_data_pop = 2025
        population = basics_dict.get("population", 100)
        growth_rate_historic = basics_dict["growth_rate_historic"]
        growth_rate_future = basics_dict["growth_rate_future"]
        population_series = basics_dict.get("population_series")
        waste_mass = basics_dict["waste_mass"]
        waste_per_capita = basics_dict["waste_per_capita"]
        waste_fractions = basics_dict["waste_fractions"]
        waste_mass_defaults = basics_dict["waste_mass_defaults"]
        waste_fractions_defaults = basics_dict["waste_fractions_defaults"]
        mef_compost = basics_dict["mef_compost"]
        precip = basics_dict["precip"]
        precip_zone = basics_dict["precip_zone"]
        temperature = basics_dict["temperature"]
        waste_masses = basics_dict["waste_masses"]
        waste_generated_df = basics_dict["waste_generated_df"]
        self.latitude = self.lat
        self.longitude = self.lon
        #self.rmi_id = row['rmi_id']

        # Import div fractions
        div_dict = self.import_div_fractions_site(
            canonical_row,
            waste_fractions,
            waste_generated_df,
        )
        div_fractions = div_dict["div_fractions"]
        diversion_defaults = div_dict["diversion_defaults"]
        div_component_fractions = div_dict["div_component_fractions"]
        divs = div_dict["divs"]
        non_compostable_not_targeted_total = div_dict[
            "non_compostable_not_targeted_total"
        ]

        city_instance_attrs = {
            "city_name": self.city_name,
            "country": self.country,
            "components": self.components,
            "div_components": self.div_components,
            "waste_types": self.waste_types,
            "unprocessable": self.unprocessable,
            "non_compostable_not_targeted": self.non_compostable_not_targeted,
            "combustion_reject_rate": self.combustion_reject_rate,
            "recycling_reject_rates": self.recycling_reject_rates,
        }

        defaults_used = {
            "Waste Mass": waste_mass_defaults,
            "Waste Fractions": waste_fractions_defaults,
            "Diversion": diversion_defaults,
            "Landfill Fractions": False,
        }

        # Make a CityParameters instance
        baseline = CityParameters(
            waste_fractions=waste_fractions,
            div_fractions=div_fractions,
            div_component_fractions=div_component_fractions,
            precip=precip,
            growth_rate_historic=growth_rate_historic,
            growth_rate_future=growth_rate_future,
            waste_per_capita=waste_per_capita,
            precip_zone=precip_zone,
            mef_compost=mef_compost,
            waste_mass=pd.Series(waste_mass, index=self.years_range),
            waste_masses=waste_masses,
            year_of_data_pop=year_of_data_pop,
            year_of_data_msw=year_of_data_msw,
            scenario=0,
            implement_year=None,
            divs_df=None,
            city_instance_attrs=city_instance_attrs,
            population=population,
            temp=temperature,
            temperature=temperature,
            waste_burning_emissions=None,
            non_compostable_not_targeted_total=non_compostable_not_targeted_total,
            source_pop=data_source_pop,
            waste_generated_df=waste_generated_df,
            divs=divs,
            defaults_used=defaults_used,
        )
        baseline.population_series = population_series
        self.baseline_parameters = baseline
        baseline._singapore_k(advanced_baseline=True)

        baseline.divs_df = DivsDF.create_advanced_baseline(
            baseline.divs,
            baseline.year_of_data_pop,
            baseline.growth_rate_historic,
            baseline.growth_rate_future,
            baseline.population_series,
        )

        # Set up landfills
        get_site_type_idx = {
            "Sanitary Landfill": 0,
            "Controlled Dumpsite": 1,
            "Dumpsite": 2,
        }
        # Get the most common non-NaN value, or 3 if all are NaN
        depth = canonical_row['waste_depth']
        site_type = canonical_row['type']
        if pd.isna(site_type) or site_type == '':
            site_type = site_type_defaults.default_site_type(
                self.iso3, canonical_row.get("income_id")
            )
        site_type_idx = get_site_type_idx[site_type]
        city_params_dict = baseline.update_cityparams_dict()
        baseline.landfills = []
        if 'landfill_gas_collection' in canonical_row.index:
            gas_capture_presence = canonical_row['landfill_gas_collection']
        else:
            gas_capture_presence = canonical_row['other7']

        gas_capture_presence, oxidation_value, gas_capture_efficiency = _resolve_gas_capture(
            gas_capture_presence, site_type, canonical_row, time_series_rows, self.years_range
        )

        mcf = mcf_defaults.mcf_for_site(site_type_idx, depth)
        open_date, close_date = site_open_and_close_years(canonical_row)
        fraction_of_waste_vector = _intake_years(self.years_range, open_date, close_date)
        id = int(canonical_row['asset_identifier'])
        oxidation_series = _build_oxidation_series(
            oxidation_value, canonical_row, time_series_rows, self.years_range
        )
        # Baseline flaring destruction efficiency, set explicitly to the canonical default
        # (was unset -> fell to model_v2's internal default). No per-site source exists;
        # mitigation raises it to 0.98/0.99 via _gccs_flaring (max/clip).
        # decision: flaring-uniform
        flaring_series = pd.Series(DEFAULT_FLARE_EFFICIENCY, index=self.years_range)
        new_landfill = Landfill(
            open_date=open_date,
            close_date=close_date,
            site_type=site_type,
            mcf=pd.Series(
                mcf, index=self.years_range
            ),
            city_params_dict=city_params_dict,
            city_instance_attrs=baseline.city_instance_attrs,
            landfill_index=0,
            gas_capture=gas_capture_presence,
            scenario=0,
            new_baseline=True,
            gas_capture_efficiency=gas_capture_efficiency,
            flaring=flaring_series,
            # leachate_circulate=leachate_circulate[i],
            fraction_of_waste_vector=fraction_of_waste_vector,
            advanced=True,
            latlon=(self.latitude, self.longitude),
            ks=baseline.ks,
            oxidation_factor=oxidation_series,
            rmi_id=id,
        )
        baseline.landfills.append(new_landfill)

        baseline.repopulate_attr_dicts()
        for i, landfill in enumerate(baseline.landfills):
            # Might be able to do this more efficienctly...i'm looping over the pre implementation years twice sort of
            landfill.waste_mass_df = LandfillWasteMassDF.create_advanced(
                waste_generated_df=baseline.waste_generated_df.df,
                divs_df=baseline.divs_df,
                fraction_of_waste_series=landfill.fraction_of_waste_vector,
            ).df

        # scenario_parameters.repopulate_attr_dicts() # does this need to come sooner? Does anything in the above functions rely on the attr dicts?
        for landfill in baseline.landfills:
            landfill.estimate_emissions(skip_ox=True, trace_monthly=True)

        self.estimate_diversion_emissions(scenario=0)
        self.sum_landfill_emissions(scenario=0, trace_monthly=True)

        for landfill in baseline.landfills:
            landfill.emissions = landfill.emissions.apply(self.convert_methane_m3_to_ton_co2e) / GWP100_CH4

    def citysite_estimate_trace(self, canonical_row=None, time_series_rows=None, citysite_rows=None, pop_data=None):
        """
        For generating estimates for sites only

        Args:
            id (int): The ID of the site.
            df (DataFrame): The DataFrame containing site data.

        Returns:
            None
        """
        # Basic information
        self.years_range = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)

        # The tonnes each linked city sends the site, where Climate TRACE gives them: the
        # site's intake is then their sum, in place of its own figures.
        # decision: cities-set-site-intake
        city_tonnes = _city_site_tonnes(citysite_rows, self.years_range) if citysite_rows is not None else None
        intake_series = None if city_tonnes is None else city_tonnes.sum(axis=1)

        # Import basic information
        basics_dict = self.import_basics_site(
            canonical_row, pop_data, usecase="trace", time_series_rows=time_series_rows,
            intake_series=intake_series,
        )
        data_source_pop = basics_dict["data_source_pop"]
        year_of_data_pop = basics_dict["year_of_data_pop"]
        year_of_data_msw = basics_dict["year_of_data_msw"]
        population = basics_dict.get("population", 100)
        growth_rate_historic = basics_dict["growth_rate_historic"]
        growth_rate_future = basics_dict["growth_rate_future"]
        population_series = basics_dict.get("population_series")
        waste_mass = basics_dict["waste_mass"]
        waste_per_capita = basics_dict["waste_per_capita"]
        waste_fractions = basics_dict["waste_fractions"]
        waste_mass_defaults = basics_dict["waste_mass_defaults"]
        waste_fractions_defaults = basics_dict["waste_fractions_defaults"]
        mef_compost = basics_dict["mef_compost"]
        precip = basics_dict["precip"]
        precip_zone = basics_dict["precip_zone"]
        temperature = basics_dict["temperature"]
        waste_masses = basics_dict["waste_masses"]
        waste_generated_df = basics_dict["waste_generated_df"]
        self.latitude = self.lat
        self.longitude = self.lon
        #self.rmi_id = row['rmi_id']

        # Import div fractions
        div_dict = self.import_div_fractions_site(
            canonical_row,
            waste_fractions,
            waste_generated_df,
        )
        div_fractions = div_dict["div_fractions"]
        diversion_defaults = div_dict["diversion_defaults"]
        div_component_fractions = div_dict["div_component_fractions"]
        divs = div_dict["divs"]
        non_compostable_not_targeted_total = div_dict[
            "non_compostable_not_targeted_total"
        ]

        city_instance_attrs = {
            "city_name": self.city_name,
            "country": self.country,
            "components": self.components,
            "div_components": self.div_components,
            "waste_types": self.waste_types,
            "unprocessable": self.unprocessable,
            "non_compostable_not_targeted": self.non_compostable_not_targeted,
            "combustion_reject_rate": self.combustion_reject_rate,
            "recycling_reject_rates": self.recycling_reject_rates,
        }

        defaults_used = {
            "Waste Mass": waste_mass_defaults,
            "Waste Fractions": waste_fractions_defaults,
            "Diversion": diversion_defaults,
            "Landfill Fractions": False,
        }

        # Make a CityParameters instance
        baseline = CityParameters(
            waste_fractions=waste_fractions,
            div_fractions=div_fractions,
            div_component_fractions=div_component_fractions,
            precip=precip,
            growth_rate_historic=growth_rate_historic,
            growth_rate_future=growth_rate_future,
            waste_per_capita=waste_per_capita,
            precip_zone=precip_zone,
            mef_compost=mef_compost,
            waste_mass=pd.Series(waste_mass, index=self.years_range),
            waste_masses=waste_masses,
            year_of_data_pop=year_of_data_pop,
            year_of_data_msw=year_of_data_msw,
            scenario=0,
            implement_year=None,
            divs_df=None,
            city_instance_attrs=city_instance_attrs,
            population=population,
            temp=temperature,
            temperature=temperature,
            waste_burning_emissions=None,
            non_compostable_not_targeted_total=non_compostable_not_targeted_total,
            source_pop=data_source_pop,
            waste_generated_df=waste_generated_df,
            divs=divs,
            defaults_used=defaults_used,
        )
        baseline.population_series = population_series
        self.baseline_parameters = baseline
        baseline._singapore_k(advanced_baseline=True)

        baseline.divs_df = DivsDF.create_advanced_baseline(
            baseline.divs,
            baseline.year_of_data_pop,
            baseline.growth_rate_historic,
            baseline.growth_rate_future,
            baseline.population_series,
        )

        # Set up landfills
        get_site_type_idx = {
            "Sanitary Landfill": 0,
            "Controlled Dumpsite": 1,
            "Dumpsite": 2,
        }
        # Get the most common non-NaN value, or 3 if all are NaN
        depth = canonical_row['waste_depth']
        site_type = canonical_row['type']
        if pd.isna(site_type) or site_type == '':
            site_type = site_type_defaults.default_site_type(
                self.iso3, canonical_row.get("income_id")
            )
        site_type_idx = get_site_type_idx[site_type]
        city_params_dict = baseline.update_cityparams_dict()
        baseline.landfills = []
        if 'landfill_gas_collection' in canonical_row.index:
            gas_capture_presence = canonical_row['landfill_gas_collection']
        else:
            gas_capture_presence = canonical_row['other7']

        # Was a drifted copy of the block above: it applied the site-type default
        # WITHOUT checking the flag, while still reading the flag for oxidation. Now
        # both paths share `_resolve_gas_capture`, which is where the rule lives.
        gas_capture_presence, oxidation_value, gas_capture_efficiency = _resolve_gas_capture(
            gas_capture_presence, site_type, canonical_row, time_series_rows, self.years_range
        )

        mcf = mcf_defaults.mcf_for_site(site_type_idx, depth)
        open_date, close_date = site_open_and_close_years(canonical_row)

        id = int(canonical_row['asset_identifier'])
        oxidation_series = _build_oxidation_series(
            oxidation_value, canonical_row, time_series_rows, self.years_range
        )
        # Baseline flaring destruction efficiency, set explicitly to the canonical default
        # (see site_only_estimate_trace). Applies to both the single- and multi-city
        # landfill constructors below.
        # decision: flaring-uniform
        flaring_series = pd.Series(DEFAULT_FLARE_EFFICIENCY, index=self.years_range)
        baseline._singapore_k(advanced_baseline=True)
        if city_tonnes is None and isinstance(citysite_rows, pd.DataFrame):
            # A site with one reported link-year arrives as one row, which takes the
            # site's whole intake. Rows added for years sent elsewhere don't change that.
            reported = citysite_rows[~_sent_elsewhere(citysite_rows)]
            if len(reported) == 1:
                citysite_rows = reported.iloc[0]
        if city_tonnes is None and ((citysite_rows is None) or (isinstance(citysite_rows, pd.Series))):
            fraction_of_waste_vector = _intake_years(self.years_range, open_date, close_date)
            new_landfill = Landfill(
                open_date=open_date,
                close_date=close_date,
                site_type=site_type,
                mcf=pd.Series(
                    mcf, index=self.years_range
                ),
                city_params_dict=city_params_dict,
                city_instance_attrs=baseline.city_instance_attrs,
                landfill_index=0,
                gas_capture=gas_capture_presence,
                scenario=0,
                new_baseline=True,
                gas_capture_efficiency=gas_capture_efficiency,
                flaring=flaring_series,
                # leachate_circulate=leachate_circulate[i],
                fraction_of_waste_vector=fraction_of_waste_vector,
                advanced=True,
                latlon=(self.latitude, self.longitude),
                ks=baseline.ks,
                oxidation_factor=oxidation_series,
                rmi_id=id,
                city_id=citysite_rows['city_id']
            )
            baseline.landfills.append(new_landfill)
            baseline.fraction_of_waste_df = pd.DataFrame(1.0, index=self.years_range, columns=[citysite_rows['city_id']])
        else:
            # Calculate a fraction_of_waste_vector for each city's waste contribution to the site
            # Simulates different city sources to the same landfill by making virtual extra landfills
            if city_tonnes is not None:
                # decision: cities-set-site-intake
                # Each city's share is its tonnes over the year's sum, which is the site's
                # intake, so each city's virtual landfill takes exactly its own tonnes.
                fraction_of_waste_df = city_tonnes.div(city_tonnes.sum(axis=1), axis=0).fillna(0.0)
                cities_to_model = fraction_of_waste_df.columns
            else:
                cities_to_model = citysite_rows['city_id'].unique()
                fraction_of_waste_df = _city_shares_of_site(citysite_rows, self.years_range)
            # These per-city fractions are the only deposition gate for the virtual
            # landfills below, so zero them outside the operating window.
            operating_years = _intake_years(self.years_range, open_date, close_date) > 0
            fraction_of_waste_df.loc[~operating_years] = 0.0
            baseline.fraction_of_waste_df = fraction_of_waste_df

            for city_id in cities_to_model:
                new_landfill = Landfill(
                    open_date=open_date,
                    close_date=close_date,
                    site_type=site_type,
                    mcf=pd.Series(mcf, index=self.years_range),
                    city_params_dict=city_params_dict,
                    city_instance_attrs=baseline.city_instance_attrs,
                    landfill_index=0,
                    gas_capture=gas_capture_presence,
                    scenario=0,
                    new_baseline=True,
                    gas_capture_efficiency=gas_capture_efficiency,
                    flaring=flaring_series,
                    # leachate_circulate=leachate_circulate[i],
                    fraction_of_waste_vector=fraction_of_waste_df[city_id],
                    advanced=True,
                    latlon=(self.latitude, self.longitude),
                    ks=baseline.ks,
                    oxidation_factor=oxidation_series,
                    rmi_id=id,
                    city_id=city_id,
                )
                baseline.landfills.append(new_landfill)
        
            
        baseline.repopulate_attr_dicts()
        for i, landfill in enumerate(baseline.landfills):
            # Might be able to do this more efficienctly...i'm looping over the pre implementation years twice sort of
            landfill.waste_mass_df = LandfillWasteMassDF.create_advanced(
                waste_generated_df=baseline.waste_generated_df.df,
                divs_df=baseline.divs_df,
                fraction_of_waste_series=landfill.fraction_of_waste_vector,
            ).df

        # scenario_parameters.repopulate_attr_dicts() # does this need to come sooner? Does anything in the above functions rely on the attr dicts?
        for landfill in baseline.landfills:
            landfill.estimate_emissions(skip_ox=True, trace_monthly=True)

        self.estimate_diversion_emissions(scenario=0)
        self.sum_landfill_emissions(scenario=0, trace_monthly=True)

        for landfill in baseline.landfills:
            landfill.emissions = landfill.emissions.apply(self.convert_methane_m3_to_ton_co2e) / GWP100_CH4

    def import_basics(self, row) -> None:
        """
        Import basic parameters for a city.

        Args:
            row (tuple): row[0] is the index of the row in the dataframe used for input,
            row[1] is the row itself.
        Returns:
            None
        """

        data_source = row["population_data_source"]
        self.country = row["country"]
        self.iso3 = row["iso"]
        self.region = defaults_2019.REGION_LOOKUP[self.country]
        year_of_data_pop = row["population_year"]
        assert np.isnan(year_of_data_pop) == False, "Population year is missing"
        year_of_data_msw = row["msw_collected_year"]
        if np.isnan(year_of_data_msw):
            year_of_data_msw = row["msw_generated_year"]
        if np.isnan(year_of_data_msw):
            year_of_data_msw = row["data_collection_year"].iloc[0]
        year_of_data_msw = int(year_of_data_msw)
        population = float(row["population_count"])
        growth_rate_historic = row["historic_growth_rate"]
        growth_rate_future = row["future_growth_rate"]

        # lat lon
        self.lat = row["latitude"]
        self.lon = row["longitude"]

        # Temperature and precipitation
        temperature = row["mean_yearly_temp_2000_2021"]
        precipitation = float(row["mean_yearly_precip_2000_2021"])
        precip_zone = defaults_2019.get_precipitation_zone(precipitation)

        waste_mass_defaults = False
        # Get waste total
        try:
            # waste_mass_load = float(
            #     row["msw_generated_metric_tons_per_year"]
            # )  # unit is tons
            # if np.isnan(waste_mass_load):
            waste_mass_load = float(row["msw_collected_metric_tons_per_year"])
            waste_per_capita = (
                waste_mass_load * 1000 / population / 365
            )  # unit is kg/person/day
        except:
            # waste_mass_load = float(
            #     row["msw_generated_metric_tons_per_year"].replace(",", "")
            # )
            # if np.isnan(self.waste_mass_load):
            waste_mass_load = float(
                row["msw_collected_metric_tons_per_year"].replace(",", "")
            )
            waste_per_capita = waste_mass_load * 1000 / population / 365
        if waste_mass_load != waste_mass_load:
            # Use per capita default
            waste_mass_defaults = True
            if self.iso3 in defaults_2019.MSW_PER_CAPITA_COUNTRY:
                waste_per_capita = defaults_2019.MSW_PER_CAPITA_COUNTRY[self.iso3]
            else:
                waste_per_capita = defaults_2019.MSW_PER_CAPITA_DEFAULTS[self.region]
            waste_mass_load = waste_per_capita * population / 1000 * 365
            # A rate times this population is already the population year's
            # waste, so the year adjustment below must not move it again.
            year_of_data_msw = int(year_of_data_pop)

        # Subtract mass that is informally collected
        # self.informal_fraction = np.nan_to_num(row['percent_informal_sector_percent_collected_by_informal_sector_percent']) / 100
        # self.waste_mass = self.waste_mass_load * (1 - self.informal_fraction)
        waste_mass = waste_mass_load

        # Adjust waste mass to account for difference in reporting years between msw and population
        # if self.data_source == 'World Bank':
        if year_of_data_msw != year_of_data_pop:
            year_difference = year_of_data_pop - year_of_data_msw
            if year_of_data_msw < year_of_data_pop:
                waste_mass *= growth_rate_historic**year_difference
                waste_per_capita = waste_mass * 1000 / population / 365
            else:
                waste_mass *= growth_rate_future**year_difference
                waste_per_capita = waste_mass * 1000 / population / 365

        # Waste fractions
        waste_fractions = row[
            [
                "composition_food_organic_waste_percent",
                "composition_yard_garden_green_waste_percent",
                "composition_wood_percent",
                "composition_paper_cardboard_percent",
                "composition_plastic_percent",
                "composition_metal_percent",
                "composition_glass_percent",
                "composition_other_percent",
                "composition_rubber_leather_percent",
                "composition_textiles_percent",
            ]
        ]

        waste_fractions.rename(
            index={
                "composition_food_organic_waste_percent": "food",
                "composition_yard_garden_green_waste_percent": "green",
                "composition_wood_percent": "wood",
                "composition_paper_cardboard_percent": "paper_cardboard",
                "composition_plastic_percent": "plastic",
                "composition_metal_percent": "metal",
                "composition_glass_percent": "glass",
                "composition_other_percent": "other",
                "composition_rubber_leather_percent": "rubber",
                "composition_textiles_percent": "textiles",
            },
            inplace=True,
        )
        waste_fractions /= 100

        # Add zeros where there are no values unless all values are nan, in which case use defaults
        waste_fractions_defaults = False
        if waste_fractions.isna().all():
            waste_fractions_defaults = True
            waste_fractions = defaults_2019.waste_composition_for(self.iso3, self.region)
        else:
            waste_fractions.fillna(0, inplace=True)
            # waste_fractions['textiles'] = 0

        if (waste_fractions.sum() < 0.98) or (waste_fractions.sum() > 1.02):
            waste_fractions_defaults = True
            # print('waste fractions do not sum to 1')
            waste_fractions = defaults_2019.waste_composition_for(self.iso3, self.region)

        waste_fractions = waste_fractions.to_dict()

        # Normalize waste fractions to sum to 1
        s = sum([x for x in waste_fractions.values()])
        waste_fractions = {x: waste_fractions[x] / s for x in waste_fractions.keys()}
        self.years_range = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
        waste_fractions = pd.DataFrame(waste_fractions, index=self.years_range)
        waste_masses = waste_mass * waste_fractions

        try:
            # Calculate MEF for compost -- emissions from composted waste
            mef_compost = defaults_2019.compost_emission_factor(waste_fractions["food"], waste_fractions["green"])
            mef_compost = mef_compost.at[2000]
        except:
            mef_compost = 0

        # Model components
        self.components = WasteTypeSet(DEGRADABLE_TYPES)
        self.compost_components = DIVERSION_ELIGIBILITY["compost"]  # Double check we don't want to include paper
        self.anaerobic_components = DIVERSION_ELIGIBILITY["anaerobic"]
        self.combustion_components = DIVERSION_ELIGIBILITY["combustion"]
        self.recycling_components = DIVERSION_ELIGIBILITY["recycling"]

        self.div_components = {}
        self.div_components["compost"] = self.compost_components
        self.div_components["anaerobic"] = self.anaerobic_components
        self.div_components["combustion"] = self.combustion_components
        self.div_components["recycling"] = self.recycling_components

        # Calculate waste generated, which is like waste masses but adjusts for population growth
        waste_generated_df = WasteGeneratedDF.create(
            waste_masses,
            MODEL_START_YEAR,
            MODEL_END_YEAR,
            year_of_data_pop,
            growth_rate_historic,
            growth_rate_future,
        )

        return {
            "data_source_pop": data_source,
            "year_of_data_pop": year_of_data_pop,
            "year_of_data_msw": year_of_data_msw,
            "population": population,
            "growth_rate_historic": growth_rate_historic,
            "growth_rate_future": growth_rate_future,
            "waste_mass": waste_mass,
            "waste_per_capita": waste_per_capita,
            "waste_fractions": waste_fractions,
            "waste_mass_defaults": waste_mass_defaults,
            "waste_fractions_defaults": waste_fractions_defaults,
            "mef_compost": mef_compost,
            "precip": precipitation,
            "precip_zone": precip_zone,
            "temperature": temperature,
            "waste_masses": waste_masses,
            "waste_generated_df": waste_generated_df,
            "latitude": self.lat,
            "longitude": self.lon,
        }
    
    def import_basics_site(self, canonical_row, pop_data, usecase='wastemap', time_series_rows=None, intake_series=None) -> None:
        """
        Import basic parameters for a city.

        Args:
            row (tuple): row[0] is the index of the row in the dataframe used for input,
            row[1] is the row itself.
            intake_series: trace only. The site's intake in tonnes by year, already grown,
                in place of the one built from its own figures (a site whose linked cities
                set it, see ``citysite_estimate_trace``).
        Returns:
            None
        """
        if usecase == "trace":
            #data_source_waste = row['area_source']
            self.iso3 = canonical_row["iso3_country"]
            iso3s = pd.read_csv(defaults_2019._find_iso3_csv())
            self.country = iso3s[iso3s['iso3'] == self.iso3]['name'].values[0]
            self.region = defaults_2019.REGION_LOOKUP[self.country]
            population = 100

            # WPP2024 per-year population series for this country (None -> the
            # frozen-CAGR growth_rate_* scalars are used instead).
            population_series = _population_series_from_pop_data(pop_data, self.iso3)
            # Climate TRACE may hand in the site's nearby city's population. Where it does,
            # the site grows with that city, and with the country's shape outside the
            # city's years (population.city_population_series).
            city_series = city_population_series(
                parse_city_population(canonical_row.get("city_population_by_year")), population_series
            )
            if city_series is not None:
                population_series = city_series
            # True once waste_generated already carries population growth (the
            # multi-row path bakes it into the projected series below), so the
            # later WasteGeneratedDF.create must not apply growth a second time.
            growth_already_applied = False

            current_year = datetime.now().year
            general_reference_year = current_year - 1

            # Check if row is a single row or multiple rows
            # decision: intake-follows-population
            if intake_series is not None:
                # decision: cities-set-site-intake
                # The tonnes the site's cities send it, summed by year. They already carry
                # the cities' growth, so nothing grows them again below.
                waste_mass_defaults = False
                growth_rate_historic = pop_data.at[self.iso3, 'growth_rate_historic']
                growth_rate_future = pop_data.at[self.iso3, 'growth_rate_future']
                years = np.arange(MODEL_START_YEAR, MODEL_END_YEAR + 1)
                self.waste_time_series = (
                    pd.Series(intake_series, dtype=float).reindex(years).fillna(0.0)
                )
                waste_mass = self.waste_time_series
                waste_per_capita = waste_mass * 1000 / population / 365
                growth_already_applied = True
                # Only labels the result here: growth is already in the series.
                year_of_data_msw = canonical_row.get('incoming_waste_year')
                if year_of_data_msw is None or pd.isna(year_of_data_msw):
                    year_of_data_msw = general_reference_year
            elif (time_series_rows is None) or isinstance(time_series_rows, pd.Series):
                # Single row - use old method
                year_of_data_msw = canonical_row['incoming_waste_year']
                if np.isnan(year_of_data_msw):
                    close_date = canonical_row['site_close_year']
                    if not np.isnan(close_date) and close_date < general_reference_year:
                        year_of_data_msw = close_date
                    else:
                        year_of_data_msw = general_reference_year
                year_of_data_pop = year_of_data_msw
                growth_rate_historic = pop_data.at[self.iso3, 'growth_rate_historic']
                growth_rate_future = pop_data.at[self.iso3, 'growth_rate_future']

                # Get waste total
                waste_mass_defaults = False
                waste_mass_load = float(canonical_row['annual_incoming_waste'])  # unit is tons
                if np.isnan(waste_mass_load):
                    waste_mass_defaults = True
                    if self.iso3 in defaults_2019.MSW_PER_CAPITA_COUNTRY:
                        waste_per_capita = defaults_2019.MSW_PER_CAPITA_COUNTRY[self.iso3]
                        year_of_data_msw = 2019
                    else:
                        waste_per_capita = defaults_2019.MSW_PER_CAPITA_DEFAULTS[self.region]
                        year_of_data_msw = 2019
                    waste_mass_load = waste_per_capita * population / 1000 * 365
                waste_per_capita = waste_mass_load * 1000 / population / 365
                waste_mass = waste_mass_load

                # Adjust waste mass to account for difference in reporting years between msw and population
                if year_of_data_msw != year_of_data_pop:
                    year_difference = year_of_data_pop - year_of_data_msw
                    if year_of_data_msw < year_of_data_pop:
                        waste_mass *= growth_rate_historic**year_difference
                        waste_per_capita = waste_mass * 1000 / population / 365
                    else:
                        waste_mass *= growth_rate_future**year_difference
                        waste_per_capita = waste_mass * 1000 / population / 365
                    
            else:
                # decision: intake-follows-population
                # Multiple rows - create time series
                waste_mass_defaults = False
                year_of_data_msw = time_series_rows['incoming_waste_year'].max()

                # Get growth rates
                growth_rate_historic = pop_data.at[self.iso3, 'growth_rate_historic']
                growth_rate_future = pop_data.at[self.iso3, 'growth_rate_future']

                # Create time series from 1990 to 2050
                years = np.arange(MODEL_START_YEAR, MODEL_END_YEAR + 1)

                # Growth factors relative to the latest observed waste year (2020 when
                # unknown). With a WPP series this is P(year)/P(pivot) -- the UN's
                # decelerating trajectory; without one it is the frozen CAGR
                # (growth_rate_future forward, growth_rate_historic backward).
                pivot = 2020 if pd.isna(year_of_data_msw) else int(year_of_data_msw)

                def growth_factor(at_years):
                    return growth_factors_for_years(
                        at_years, pivot, growth_rate_historic, growth_rate_future, population_series,
                    )

                waste_series = _site_intake_series(
                    time_series_rows['incoming_waste_year'],
                    time_series_rows['annual_incoming_waste'],
                    years,
                    growth_factor,
                    canonical_row['annual_incoming_waste'],
                )

                # Store the time series. This series already carries population
                # growth, so the later WasteGeneratedDF.create must not re-apply it
                # (previously it did -- a double application that inflated growth).
                self.waste_time_series = pd.Series(waste_series, index=years)
                waste_mass = self.waste_time_series
                waste_per_capita = waste_mass * 1000 / population / 365
                growth_already_applied = True
                
            # Location data (canonical_row is typically a Series for TRACE usecase)
            try:
                geometry = canonical_row['location']
                self.lon = float(geometry.x)
                self.lat = float(geometry.y)
            except Exception:
                try:
                    self.lon = float(canonical_row['longitude'])
                    self.lat = float(canonical_row['latitude'])
                except Exception:
                    # Back-compat: some callers pass a 1-row DataFrame
                    self.lon = float(canonical_row.iloc[0]['longitude'])
                    self.lat = float(canonical_row.iloc[0]['latitude'])

            year_of_data_pop = year_of_data_msw  # Assume population data is from the same year as waste data if not provided

            # Temperature and precipitation
            # Prefer caller-provided weather values (e.g., TRACE pipeline already joined
            # precipitation/temperature onto each site). Only fall back to DB lookup
            # for legacy callers that do not provide these fields.

            def _get_canonical_value(row_like, key: str):
                try:
                    if isinstance(row_like, dict):
                        return row_like.get(key)
                    if isinstance(row_like, pd.Series):
                        return row_like.get(key)
                    if isinstance(row_like, pd.DataFrame):
                        if key in row_like.columns and len(row_like) > 0:
                            return row_like.iloc[0][key]
                    # Fallback to __getitem__ for other row-likes
                    return row_like[key]
                except Exception:
                    return None

            _precip_provided = _get_canonical_value(canonical_row, 'precipitation')
            _temp_provided = _get_canonical_value(canonical_row, 'temperature')

            # If either key exists on the input row, treat it as authoritative and
            # skip the DB weather query entirely (even if values are NaN).
            #
            # NOTE: for pandas Series, `'x' in series` checks the index labels;
            # for DataFrame it checks columns; for dict it checks keys.
            _has_precip_key = False
            _has_temp_key = False
            try:
                _has_precip_key = 'precipitation' in canonical_row
                _has_temp_key = 'temperature' in canonical_row
            except Exception:
                _has_precip_key = False
                _has_temp_key = False

            if _has_precip_key or _has_temp_key:
                try:
                    precipitation = float(_precip_provided) if _precip_provided is not None and not pd.isna(_precip_provided) else np.nan
                except Exception:
                    precipitation = np.nan
                try:
                    temperature = float(_temp_provided) if _temp_provided is not None and not pd.isna(_temp_provided) else np.nan
                except Exception:
                    temperature = np.nan
                try:
                    precip_zone = defaults_2019.get_precipitation_zone(precipitation) if not np.isnan(precipitation) else None
                except Exception:
                    precip_zone = None
            else:
                # SQL query to get average precipitation and temperature using provided latitude and longitude
                QUERY_WEATHER = """
                WITH city_selection AS (
                    SELECT
                        'CustomCity' AS name,
                        :latitude AS latitude,
                        :longitude AS longitude
                ),
                global_weather_table AS (
                    SELECT
                        cs.name,
                        ROUND(AVG(value) FILTER (WHERE weather_type = 'precipitation')::numeric, 2) AS avg_total_precip,
                        ROUND(AVG(value) FILTER (WHERE weather_type = 'temperature')::numeric, 2) AS avg_temperature
                    FROM global_weather_data gwd
                    JOIN city_selection cs
                        ON gwd.weather_type IN ('precipitation', 'temperature')
                       AND gwd.bbox_geometry && ST_Buffer(
                            ST_SetSRID(ST_MakePoint(cs.longitude, cs.latitude), 4326),
                            0.5   -- degrees of buffer; tweak smaller/larger as needed
                       )
                       AND ST_Intersects(
                            gwd.bbox_geometry,
                            ST_Buffer(
                                ST_SetSRID(ST_MakePoint(cs.longitude, cs.latitude), 4326),
                                0.5
                            )
                       )
                    GROUP BY cs.name
                )
                SELECT * FROM global_weather_table;
                """
                from dotenv import load_dotenv
                # Try env vars first (Azure sets DB_HOST, DB_USER, etc.)
                DB_SERVER_IP = os.getenv("host") or os.getenv("DB_HOST")
                DB_PORT = int(os.getenv("port") or os.getenv("DB_PORT") or "5432")
                DB_USER = os.getenv("user") or os.getenv("DB_USER")
                DB_PASSWORD = os.getenv("password") or os.getenv("DB_PASSWORD")
                DB_NAME = os.getenv("dbname") or os.getenv("DB_NAME") or "postgres"
                # Fallback: local run, load from env file at known path
                if not all([DB_SERVER_IP, DB_USER, DB_PASSWORD]):
                    load_dotenv('/Users/hugh/Library/CloudStorage/OneDrive-RMI/Documents/RMI/SWEET/hugh.env')
                    DB_SERVER_IP = os.getenv("host") or os.getenv("DB_HOST")
                    DB_PORT = int(os.getenv("port") or os.getenv("DB_PORT") or "5432")
                    DB_USER = os.getenv("user") or os.getenv("DB_USER")
                    DB_PASSWORD = os.getenv("password") or os.getenv("DB_PASSWORD")
                    DB_NAME = os.getenv("dbname") or os.getenv("DB_NAME") or "postgres"
                if not all([DB_SERVER_IP, DB_USER, DB_PASSWORD]):
                    raise ValueError(
                        "Missing database credentials. Set DB_HOST, DB_USER, DB_PASSWORD (or host, user, password)."
                    )
                ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                ssl_context.check_hostname = False
                ssl_context.verify_mode = ssl.CERT_NONE
                DB_SSLMODE = ssl_context

                # Create the SQLAlchemy engine
                def _is_transient_db_error(err: Exception) -> bool:
                    msg = str(err).lower()
                    return (
                        "ssl syscall error" in msg
                        or "eof detected" in msg
                        or "server closed the connection" in msg
                        or "connection reset" in msg
                        or "in recovery mode" in msg
                        or "terminating connection" in msg
                    )

                max_attempts = int(os.getenv("DB_QUERY_MAX_ATTEMPTS", "5"))
                base_sleep_s = float(os.getenv("DB_QUERY_RETRY_BASE_SECONDS", "1.5"))
                statement_timeout_ms = int(os.getenv("DB_STATEMENT_TIMEOUT_MS", "120000"))
                pool_recycle_s = int(os.getenv("DB_POOL_RECYCLE_SECONDS", "1800"))
                connect_timeout_s = int(os.getenv("DB_CONNECT_TIMEOUT_SECONDS", "10"))

                weather_data = None
                last_exc: Exception | None = None
                for attempt in range(1, max_attempts + 1):
                    engine = create_engine(
                        f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_SERVER_IP}:{DB_PORT}/{DB_NAME}",
                        connect_args={
                            "sslmode": "require",
                            "connect_timeout": connect_timeout_s,
                            "keepalives": 1,
                            "keepalives_idle": 30,
                            "keepalives_interval": 10,
                            "keepalives_count": 5,
                        },
                        pool_pre_ping=True,
                        pool_recycle=pool_recycle_s,
                    )
                    try:
                        with engine.connect() as connection:
                            try:
                                connection.execute(text("SET statement_timeout = :t"), {"t": statement_timeout_ms})
                            except Exception:
                                pass
                            result = connection.execute(
                                text(QUERY_WEATHER),
                                {"latitude": self.lat, "longitude": self.lon}
                            )
                            weather_data = result.mappings().fetchone()
                        last_exc = None
                        break
                    except (psycopg2.OperationalError, SQLAlchemyOperationalError) as e:
                        last_exc = e
                        if attempt >= max_attempts or not _is_transient_db_error(e):
                            break
                        sleep_s = base_sleep_s * (2 ** (attempt - 1))
                        print(f"Transient DB error during weather lookup (attempt {attempt}/{max_attempts}): {e}; retrying in {sleep_s:.1f}s")
                        time.sleep(sleep_s)
                    finally:
                        try:
                            engine.dispose()
                        except Exception:
                            pass

                if weather_data is None and last_exc is not None:
                    raise last_exc

                # Process the weather data
                if weather_data:
                    precipitation = float(weather_data["avg_total_precip"])
                    temperature = float(weather_data["avg_temperature"])
                    precip_zone = defaults_2019.get_precipitation_zone(precipitation)
                else:
                    precipitation = np.nan
                    temperature = np.nan
                    precip_zone = None

            # Waste fractions
            waste_fractions_defaults = True
            waste_fractions = defaults_2019.waste_composition_for(self.iso3, self.region)

            # Normalize waste fractions to sum to 1
            wf_norm = waste_fractions / waste_fractions.sum()
            # decision: waste-composition
            waste_fractions = pd.DataFrame(
                np.repeat(wf_norm.values[np.newaxis, :], len(self.years_range), axis=0),
                index=self.years_range,
                columns=wf_norm.index
            )
            waste_fractions = waste_fractions.loc[MODEL_START_YEAR:MODEL_END_YEAR]
            waste_masses = waste_fractions.multiply(waste_mass, axis=0)

            try:
                # Calculate MEF for compost -- emissions from composted waste
                mef_compost = defaults_2019.compost_emission_factor(waste_fractions["food"], waste_fractions["green"])
                mef_compost = mef_compost.at[2000]
            except:
                mef_compost = 0

            # Model components
            self.components = WasteTypeSet(DEGRADABLE_TYPES)
            self.compost_components = DIVERSION_ELIGIBILITY["compost"]  # Double check we don't want to include paper
            self.anaerobic_components = DIVERSION_ELIGIBILITY["anaerobic"]
            self.combustion_components = DIVERSION_ELIGIBILITY["combustion"]
            self.recycling_components = DIVERSION_ELIGIBILITY["recycling"]

            self.div_components = {}
            self.div_components["compost"] = self.compost_components
            self.div_components["anaerobic"] = self.anaerobic_components
            self.div_components["combustion"] = self.combustion_components
            self.div_components["recycling"] = self.recycling_components

            # Calculate waste generated, which is like waste masses but adjusts for
            # population growth. The single-row path holds a flat base-year mass, so
            # growth is applied here (WPP year-by-year, or the CAGR fallback). The
            # multi-row path already baked growth into waste_masses above, so pass
            # identity factors here to avoid the double application.
            if growth_already_applied:
                waste_generated_df = WasteGeneratedDF.create(
                    waste_masses.loc[MODEL_START_YEAR:MODEL_END_YEAR, :],
                    MODEL_START_YEAR,
                    MODEL_END_YEAR,
                    year_of_data_pop,
                    1.0,
                    1.0,
                    population_series=None,
                )
            else:
                waste_generated_df = WasteGeneratedDF.create(
                    waste_masses.loc[MODEL_START_YEAR:MODEL_END_YEAR, :],
                    MODEL_START_YEAR,
                    MODEL_END_YEAR,
                    year_of_data_pop,
                    growth_rate_historic,
                    growth_rate_future,
                    population_series=population_series,
                )

            return {
                "data_source_pop": 'UN',
                "year_of_data_pop": year_of_data_pop,
                "year_of_data_msw": year_of_data_msw,
                "population": population,
                "growth_rate_historic": growth_rate_historic,
                "growth_rate_future": growth_rate_future,
                "waste_mass": waste_mass,
                "waste_per_capita": waste_per_capita,
                "waste_fractions": waste_fractions,
                "waste_mass_defaults": waste_mass_defaults,
                "waste_fractions_defaults": waste_fractions_defaults,
                "mef_compost": mef_compost,
                "precip": precipitation,
                "precip_zone": precip_zone,
                "temperature": temperature,
                "waste_masses": waste_masses,
                "waste_generated_df": waste_generated_df,
                "population_series": population_series,
            }
        else:
            data_source_waste = canonical_row['Data Source: Waste'].values[0]
            self.country = canonical_row["Country"].values[0]
            self.iso3 = canonical_row["Country ISO3"].values[0]
            self.region = defaults_2019.REGION_LOOKUP[self.country]
            year_of_data_pop = 2025 #row["population_year"]
            assert np.isnan(year_of_data_pop) == False, "Population year is missing"
            try:
                year_of_data_msw = int(canonical_row["Waste in Place Year"].values[0])
            except:
                year_of_data_msw = 2025
            population = 100
            growth_rate_historic = pop_data.at[self.iso3, 'growth_rate_historic']
            growth_rate_future = pop_data.at[self.iso3, 'growth_rate_future']

            # lat lon
            self.lon = float(canonical_row['Longitude'].iloc[0])
            self.lat = float(canonical_row['Latitude'].iloc[0])

            # Temperature and precipitation
            # SQL query to get average precipitation and temperature using provided latitude and longitude
            QUERY_WEATHER = """
            WITH city_selection AS (
                SELECT
                    'CustomCity' AS name,
                    :latitude AS latitude,
                    :longitude AS longitude
            ),
            global_weather_table AS (
                SELECT
                    cs.name,
                    ROUND(AVG(value) FILTER (WHERE weather_type = 'precipitation')::numeric, 2) AS avg_total_precip,
                    ROUND(AVG(value) FILTER (WHERE weather_type = 'temperature')::numeric, 2) AS avg_temperature
                FROM global_weather_data gwd
                JOIN city_selection cs
                    ON gwd.weather_type IN ('precipitation', 'temperature')
                   AND gwd.bbox_geometry && ST_Buffer(
                        ST_SetSRID(ST_MakePoint(cs.longitude, cs.latitude), 4326),
                        0.5   -- degrees of buffer; tweak smaller/larger as needed
                   )
                   AND ST_Intersects(
                        gwd.bbox_geometry,
                        ST_Buffer(
                            ST_SetSRID(ST_MakePoint(cs.longitude, cs.latitude), 4326),
                            0.5
                        )
                   )
                GROUP BY cs.name
            )
            SELECT * FROM global_weather_table;
            """
            from dotenv import load_dotenv
            # Try env vars first (Azure sets DB_HOST, DB_USER, etc.)
            DB_SERVER_IP = os.getenv("host") or os.getenv("DB_HOST")
            DB_PORT = int(os.getenv("port") or os.getenv("DB_PORT") or "5432")
            DB_USER = os.getenv("user") or os.getenv("DB_USER")
            DB_PASSWORD = os.getenv("password") or os.getenv("DB_PASSWORD")
            DB_NAME = os.getenv("dbname") or os.getenv("DB_NAME") or "postgres"
            # Fallback: local run, load from env file at known path
            if not all([DB_SERVER_IP, DB_USER, DB_PASSWORD]):
                load_dotenv('/Users/hugh/Library/CloudStorage/OneDrive-RMI/Documents/RMI/SWEET/hugh.env')
                DB_SERVER_IP = os.getenv("host") or os.getenv("DB_HOST")
                DB_PORT = int(os.getenv("port") or os.getenv("DB_PORT") or "5432")
                DB_USER = os.getenv("user") or os.getenv("DB_USER")
                DB_PASSWORD = os.getenv("password") or os.getenv("DB_PASSWORD")
                DB_NAME = os.getenv("dbname") or os.getenv("DB_NAME") or "postgres"
            if not all([DB_SERVER_IP, DB_USER, DB_PASSWORD]):
                raise ValueError(
                    "Missing database credentials. Set DB_HOST, DB_USER, DB_PASSWORD (or host, user, password)."
                )
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
            DB_SSLMODE = ssl_context

            # Create the SQLAlchemy engine
            max_attempts = int(os.getenv("DB_QUERY_MAX_ATTEMPTS", "5"))
            base_sleep_s = float(os.getenv("DB_QUERY_RETRY_BASE_SECONDS", "1.5"))
            statement_timeout_ms = int(os.getenv("DB_STATEMENT_TIMEOUT_MS", "120000"))
            pool_recycle_s = int(os.getenv("DB_POOL_RECYCLE_SECONDS", "1800"))
            connect_timeout_s = int(os.getenv("DB_CONNECT_TIMEOUT_SECONDS", "10"))

            weather_data = None
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                engine = create_engine(
                    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_SERVER_IP}:{DB_PORT}/{DB_NAME}",
                    connect_args={
                        "sslmode": "require",
                        "connect_timeout": connect_timeout_s,
                        "keepalives": 1,
                        "keepalives_idle": 30,
                        "keepalives_interval": 10,
                        "keepalives_count": 5,
                    },
                    pool_pre_ping=True,
                    pool_recycle=pool_recycle_s,
                )
                try:
                    with engine.connect() as connection:
                        try:
                            connection.execute(text("SET statement_timeout = :t"), {"t": statement_timeout_ms})
                        except Exception:
                            pass
                        result = connection.execute(
                            text(QUERY_WEATHER),
                            {"latitude": self.lat, "longitude": self.lon}
                        )
                        weather_data = result.mappings().fetchone()
                    last_exc = None
                    break
                except (psycopg2.OperationalError, SQLAlchemyOperationalError) as e:
                    last_exc = e
                    msg = str(e).lower()
                    transient = (
                        "ssl syscall error" in msg
                        or "eof detected" in msg
                        or "server closed the connection" in msg
                        or "connection reset" in msg
                        or "in recovery mode" in msg
                        or "terminating connection" in msg
                    )
                    if attempt >= max_attempts or not transient:
                        break
                    sleep_s = base_sleep_s * (2 ** (attempt - 1))
                    print(f"Transient DB error during weather lookup (attempt {attempt}/{max_attempts}): {e}; retrying in {sleep_s:.1f}s")
                    time.sleep(sleep_s)
                finally:
                    try:
                        engine.dispose()
                    except Exception:
                        pass

            if weather_data is None and last_exc is not None:
                raise last_exc

            # Process the weather data
            if weather_data:
                precipitation = float(weather_data["avg_total_precip"])
                temperature = float(weather_data["avg_temperature"])
                precip_zone = defaults_2019.get_precipitation_zone(precipitation)
            else:
                precipitation = np.nan
                temperature = np.nan
                precip_zone = None

            # Get waste total
            waste_mass_defaults = False
            waste_mass_load = float(
                canonical_row['Waste Accepted (tons/year)'].values[0]
            )  # unit is tons
            if np.isnan(waste_mass_load):
                waste_mass_defaults = True
                if self.iso3 in defaults_2019.MSW_PER_CAPITA_COUNTRY:
                    waste_per_capita = defaults_2019.MSW_PER_CAPITA_COUNTRY[self.iso3]
                    year_of_data_msw = 2019
                else:
                    waste_per_capita = defaults_2019.MSW_PER_CAPITA_DEFAULTS[self.region]
                    year_of_data_msw = 2019
                waste_mass_load = waste_per_capita * population / 1000 * 365
            waste_per_capita = waste_mass_load * 1000 / population / 365
            waste_mass = waste_mass_load

            # Adjust waste mass to account for difference in reporting years between msw and population
            if year_of_data_msw != year_of_data_pop:
                year_difference = year_of_data_pop - year_of_data_msw
                if year_of_data_msw < year_of_data_pop:
                    waste_mass *= growth_rate_historic**year_difference
                    waste_per_capita = waste_mass * 1000 / population / 365
                else:
                    waste_mass *= growth_rate_future**year_difference
                    waste_per_capita = waste_mass * 1000 / population / 365

            # Waste fractions
            waste_fractions_defaults = True
            waste_fractions = defaults_2019.waste_composition_for(self.iso3, self.region)

            # Normalize waste fractions to sum to 1
            wf_norm = waste_fractions / waste_fractions.sum()
            waste_fractions = pd.DataFrame(
                np.repeat(wf_norm.values[np.newaxis, :], len(self.years_range), axis=0),
                index=self.years_range,
                columns=wf_norm.index
            )
            waste_masses = waste_mass * waste_fractions

            try:
                # Calculate MEF for compost -- emissions from composted waste
                mef_compost = defaults_2019.compost_emission_factor(waste_fractions["food"], waste_fractions["green"])
                mef_compost = mef_compost.at[2000]
            except:
                mef_compost = 0

            # Model components
            self.components = WasteTypeSet(DEGRADABLE_TYPES)
            self.compost_components = DIVERSION_ELIGIBILITY["compost"]  # Double check we don't want to include paper
            self.anaerobic_components = DIVERSION_ELIGIBILITY["anaerobic"]
            self.combustion_components = DIVERSION_ELIGIBILITY["combustion"]
            self.recycling_components = DIVERSION_ELIGIBILITY["recycling"]

            self.div_components = {}
            self.div_components["compost"] = self.compost_components
            self.div_components["anaerobic"] = self.anaerobic_components
            self.div_components["combustion"] = self.combustion_components
            self.div_components["recycling"] = self.recycling_components

            # Calculate waste generated, which is like waste masses but adjusts for population growth
            waste_generated_df = WasteGeneratedDF.create(
                waste_masses,
                MODEL_START_YEAR,
                MODEL_END_YEAR,
                year_of_data_pop,
                growth_rate_historic,
                growth_rate_future,
            )

            return {
                "data_source_pop": 'UN',
                "year_of_data_pop": year_of_data_pop,
                "year_of_data_msw": year_of_data_msw,
                "population": population,
                "growth_rate_historic": growth_rate_historic,
                "growth_rate_future": growth_rate_future,
                "waste_mass": waste_mass,
                "waste_per_capita": waste_per_capita,
                "waste_fractions": waste_fractions,
                "waste_mass_defaults": waste_mass_defaults,
                "waste_fractions_defaults": waste_fractions_defaults,
                "mef_compost": mef_compost,
                "precip": precipitation,
                "precip_zone": precip_zone,
                "temperature": temperature,
                "waste_masses": waste_masses,
                "waste_generated_df": waste_generated_df,
            }

    def import_div_fractions(self, row, waste_fractions, waste_generated_df) -> None:
        """
        Import diversion fractions for a city.

        Args:
            row (tuple): row[0] is the index of the row in the dataframe used for input,
            row[1] is the row itself.
        Returns:
            None
        """

        compost_fraction = 0 if pd.isna(row["waste_treatment_compost_percent"]) else float(row["waste_treatment_compost_percent"]) / 100
        anaerobic_fraction = 0 if pd.isna(row["waste_treatment_anaerobic_digestion_percent"]) else float(row["waste_treatment_anaerobic_digestion_percent"]) / 100
        value1 = float(row["waste_treatment_incineration_percent"])
        value2 = float(row["waste_treatment_advanced_thermal_treatment_percent"])
        if np.isnan(value1) and np.isnan(value2):
            combustion_fraction = 0
        else:
            combustion_fraction = (np.nan_to_num(value1) + np.nan_to_num(value2)) / 100
        recycling_fraction = 0 if pd.isna(row["waste_treatment_recycling_percent"]) else float(row["waste_treatment_recycling_percent"]) / 100

        # First case to check: all diversions and landfills are 0. Use defaults.
        diversion_defaults = False
        if np.isnan(compost_fraction):
            if self.iso3 in defaults_2019.FRACTION_COMPOSTED_COUNTRY:
                compost_fraction = defaults_2019.FRACTION_COMPOSTED_COUNTRY[self.iso3]
                diversion_defaults = True
            elif self.region in defaults_2019.FRACTION_COMPOSTED:
                compost_fraction = defaults_2019.FRACTION_COMPOSTED[self.region]
                diversion_defaults = True
            else:
                compost_fraction = 0.0

        if np.isnan(combustion_fraction):
            if self.iso3 in defaults_2019.FRACTION_INCINERATED_COUNTRY:
                combustion_fraction = defaults_2019.FRACTION_INCINERATED_COUNTRY[
                    self.iso3
                ]
                diversion_defaults = True
            elif self.region in defaults_2019.FRACTION_INCINERATED:
                combustion_fraction = defaults_2019.FRACTION_INCINERATED[self.region]
                diversion_defaults = True
            else:
                combustion_fraction = 0.0

        # Replace diversion NaN values with 0
        div_types = [
            compost_fraction,
            anaerobic_fraction,
            combustion_fraction,
            recycling_fraction,
        ]
        div_types = [0.0 if np.isnan(div) else div for div in div_types]
        (
            compost_fraction,
            anaerobic_fraction,
            combustion_fraction,
            recycling_fraction,
        ) = div_types
        div_fractions = pd.DataFrame(
            {
                "compost": compost_fraction,
                "anaerobic": anaerobic_fraction,
                "combustion": combustion_fraction,
                "recycling": recycling_fraction,
            },
            index=self.years_range,
        )

        def calculate_component_fractions(
            waste_fractions: pd.DataFrame, div_type: str
        ) -> pd.DataFrame:
            components = list(self.div_components[div_type])
            filtered_fractions = waste_fractions.loc[2000, components]
            total = filtered_fractions.sum()
            if total != 0:
                normalized_fractions = filtered_fractions / total
            else:
                normalized_fractions = pd.Series(0.0, index=filtered_fractions.index)
            return pd.DataFrame(
                [normalized_fractions] * len(self.years_range), index=self.years_range
            )

        div_component_fractions = DivComponentFractionsDF(
            compost=calculate_component_fractions(waste_fractions, "compost"),
            anaerobic=calculate_component_fractions(waste_fractions, "anaerobic"),
            combustion=calculate_component_fractions(waste_fractions, "combustion"),
            recycling=calculate_component_fractions(waste_fractions, "recycling"),
        )
        non_compostable_not_targeted_total = sum(
            [
                self.non_compostable_not_targeted[x]
                * div_component_fractions.compost.at[2000, x]
                for x in self.div_components["compost"]
            ]
        )
        non_compostable_not_targeted_total = pd.Series(
            non_compostable_not_targeted_total, index=self.years_range
        )
        if non_compostable_not_targeted_total.isna().all():
            non_compostable_not_targeted_total = pd.Series(0, index=self.years_range)

        diverted_masses = {}
        for div_type, df in div_component_fractions.model_dump().items():
            # Calculate the diverted masses for each waste type
            diverted_masses[div_type] = df.multiply(
                div_fractions.multiply(waste_generated_df.df.sum(axis=1), axis=0)[
                    div_type
                ],
                axis=0,
            )[list(self.div_components[div_type])]

        # Apply rejection rates to the diverted masses
        diverted_masses["compost"] = (
            diverted_masses["compost"]
            .multiply((1 - non_compostable_not_targeted_total), axis=0)
            .multiply((1 - pd.Series(self.unprocessable)), axis=1)
        )
        diverted_masses["combustion"] *= 1 - self.combustion_reject_rate
        for waste in diverted_masses["recycling"].columns:
            diverted_masses["recycling"][waste] *= self.recycling_reject_rates[waste]

        # Convert diverted masses to DivMassesAnnual
        divs = DivMassesAnnual(
            compost=diverted_masses["compost"],
            anaerobic=diverted_masses["anaerobic"],
            combustion=diverted_masses["combustion"],
            recycling=diverted_masses["recycling"],
        )

        return {
            "div_fractions": div_fractions,
            "diversion_defaults": diversion_defaults,
            "div_component_fractions": div_component_fractions,
            "non_compostable_not_targeted_total": non_compostable_not_targeted_total,
            "divs": divs,
        }
    
    def import_div_fractions_site(self, row, waste_fractions, waste_generated_df) -> None:
        """
        Import diversion fractions for a site.

        Args:
            row (tuple): row[0] is the index of the row in the dataframe used for input,
            row[1] is the row itself.
        Returns:
            None
        """

        compost_fraction = 0
        anaerobic_fraction = 0
        combustion_fraction = 0
        recycling_fraction = 0

        # Replace diversion NaN values with 0
        div_types = [
            compost_fraction,
            anaerobic_fraction,
            combustion_fraction,
            recycling_fraction,
        ]
        div_types = [0.0 if np.isnan(div) else div for div in div_types]
        (
            compost_fraction,
            anaerobic_fraction,
            combustion_fraction,
            recycling_fraction,
        ) = div_types
        div_fractions = pd.DataFrame(
            {
                "compost": compost_fraction,
                "anaerobic": anaerobic_fraction,
                "combustion": combustion_fraction,
                "recycling": recycling_fraction,
            },
            index=self.years_range,
        )

        def calculate_component_fractions(
            waste_fractions: pd.DataFrame, div_type: str
        ) -> pd.DataFrame:
            components = list(self.div_components[div_type])
            filtered_fractions = waste_fractions.loc[2000, components]
            total = filtered_fractions.sum()
            if total != 0:
                normalized_fractions = filtered_fractions / total
            else:
                normalized_fractions = pd.Series(0.0, index=filtered_fractions.index)
            return pd.DataFrame(
                [normalized_fractions] * len(self.years_range), index=self.years_range
            )

        div_component_fractions = DivComponentFractionsDF(
            compost=calculate_component_fractions(waste_fractions, "compost"),
            anaerobic=calculate_component_fractions(waste_fractions, "anaerobic"),
            combustion=calculate_component_fractions(waste_fractions, "combustion"),
            recycling=calculate_component_fractions(waste_fractions, "recycling"),
        )
        non_compostable_not_targeted_total = sum(
            [
                self.non_compostable_not_targeted[x]
                * div_component_fractions.compost.at[2000, x]
                for x in self.div_components["compost"]
            ]
        )
        non_compostable_not_targeted_total = pd.Series(
            non_compostable_not_targeted_total, index=self.years_range
        )
        if non_compostable_not_targeted_total.isna().all():
            non_compostable_not_targeted_total = pd.Series(0, index=self.years_range)

        diverted_masses = {}
        for div_type, df in div_component_fractions.model_dump().items():
            # Calculate the diverted masses for each waste type
            diverted_masses[div_type] = df.multiply(
                div_fractions.multiply(waste_generated_df.df.sum(axis=1), axis=0)[
                    div_type
                ],
                axis=0,
            )[list(self.div_components[div_type])]

        # Apply rejection rates to the diverted masses
        diverted_masses["compost"] = (
            diverted_masses["compost"]
            .multiply((1 - non_compostable_not_targeted_total), axis=0)
            .multiply((1 - pd.Series(self.unprocessable)), axis=1)
        )
        diverted_masses["combustion"] *= 1 - self.combustion_reject_rate
        for waste in diverted_masses["recycling"].columns:
            diverted_masses["recycling"][waste] *= self.recycling_reject_rates[waste]

        # Convert diverted masses to DivMassesAnnual
        divs = DivMassesAnnual(
            compost=diverted_masses["compost"],
            anaerobic=diverted_masses["anaerobic"],
            combustion=diverted_masses["combustion"],
            recycling=diverted_masses["recycling"],
        )

        return {
            "div_fractions": div_fractions,
            "diversion_defaults": False,
            "div_component_fractions": div_component_fractions,
            "non_compostable_not_targeted_total": non_compostable_not_targeted_total,
            "divs": divs,
        }

    def _calculate_divs(self, advanced_baseline=False, advanced_dst=False) -> None:
        """
        Calculate the diversion fractions and masses for a set of CityParameters.

        Args:
            advanced_baseline (bool): Whether to use advanced baseline parameters.
            advanced_dst (bool): Whether to use advanced diversion parameters.
        Returns:
            None
        """

        city_parameters = self.baseline_parameters
        city_parameters._singapore_k()

        # Create city-level dataframes
        start_year = MODEL_START_YEAR
        end_year = MODEL_END_YEAR
        years = range(start_year, end_year + 1)

        waste_masses_df = city_parameters.waste_fractions.multiply(
            city_parameters.waste_mass, axis=0
        )

        if isinstance(city_parameters.year_of_data_pop, dict):
            year_of_data_pop = city_parameters.year_of_data_pop["baseline"]
        else:
            year_of_data_pop = city_parameters.year_of_data_pop

        city_parameters.waste_generated_df = WasteGeneratedDF.create(
            waste_masses_df,
            start_year,
            end_year,
            year_of_data_pop,
            city_parameters.growth_rate_historic,
            city_parameters.growth_rate_future,
            population_series=city_parameters.population_series,
        ).df

        # if scenario == 0:
        #     self.baseline_parameters = city_parameters
        # else:
        #     self.scenario_parameters[scenario - 1] = city_parameters

        # Update other calculated attributes
        # self._calculate_waste_masses()
        self._calculate_diverted_masses()
        # city_parameters.divs_df = DivsDF.create(city_parameters.divs, start_year, end_year, city_parameters.year_of_data_pop, city_parameters.growth_rate_historic, city_parameters.growth_rate_future)
        city_parameters.divs_df = city_parameters.divs
        self._calculate_net_masses()

        city_params_dict = self.update_cityparams_dict(city_parameters)

        if not advanced_baseline and not advanced_dst:
            # decision: city-shares-constant
            landfill_w_capture = Landfill(
                open_date=MODEL_START_YEAR,
                close_date=MODEL_END_YEAR,
                site_type="landfill",
                mcf=pd.Series(mcf_defaults.MCF_MANAGED_ANAEROBIC, index=years),
                city_params_dict=city_params_dict,
                city_instance_attrs=city_parameters.city_instance_attrs,
                landfill_index=0,
                fraction_of_waste=city_parameters.split_fractions.landfill_w_capture,
                gas_capture=True,
                fraction_of_waste_vector=pd.Series(city_parameters.split_fractions.landfill_w_capture, index=years),
            )
            landfill_wo_capture = Landfill(
                open_date=MODEL_START_YEAR,
                close_date=MODEL_END_YEAR,
                site_type="landfill",
                mcf=pd.Series(mcf_defaults.MCF_MANAGED_ANAEROBIC, index=years),
                city_params_dict=city_params_dict,
                city_instance_attrs=city_parameters.city_instance_attrs,
                landfill_index=1,
                fraction_of_waste=city_parameters.split_fractions.landfill_wo_capture,
                gas_capture=False,
                gas_capture_efficiency=0.0,
                fraction_of_waste_vector=pd.Series(city_parameters.split_fractions.landfill_wo_capture, index=years),
            )
            dumpsite = Landfill(
                open_date=MODEL_START_YEAR,
                close_date=MODEL_END_YEAR,
                site_type="dumpsite",
                # decision: mcf-by-type-and-depth
                # By the city's dump depth: unknown, the usual case, is the
                # uncategorised MCF (see SWEET_python.mcf).
                mcf=pd.Series(
                    mcf_defaults.mcf_for_site(mcf_defaults.DUMPSITE_TYPE, city_parameters.dump_depth),
                    index=years,
                ),
                city_params_dict=city_params_dict,
                city_instance_attrs=city_parameters.city_instance_attrs,
                landfill_index=2,
                fraction_of_waste=city_parameters.split_fractions.dumpsite,
                gas_capture=False,
                fraction_of_waste_vector=pd.Series(city_parameters.split_fractions.dumpsite, index=years),
            )
            # Last, so the first three keep the places the DST levers index them by.
            # It takes the city's dump depth too, so its MCF is the dumpsite's (see
            # SWEET_python.mcf); its cover oxidises more than an open dump's
            # (SWEET_python.oxidation).
            controlled_dumpsite = Landfill(
                open_date=MODEL_START_YEAR,
                close_date=MODEL_END_YEAR,
                site_type="controlled_dumpsite",
                mcf=pd.Series(
                    mcf_defaults.mcf_for_site(
                        mcf_defaults.CONTROLLED_DUMPSITE_TYPE, city_parameters.dump_depth
                    ),
                    index=years,
                ),
                city_params_dict=city_params_dict,
                city_instance_attrs=city_parameters.city_instance_attrs,
                landfill_index=CONTROLLED_DUMPSITE_LANDFILL,
                fraction_of_waste=city_parameters.split_fractions.controlled_dumpsite,
                gas_capture=False,
                # Stated, as for the landfill without capture: left blank, Landfill
                # would take a controlled dump's default with capture (45%).
                gas_capture_efficiency=0.0,
                fraction_of_waste_vector=pd.Series(
                    city_parameters.split_fractions.controlled_dumpsite, index=years
                ),
            )

            landfills = [landfill_w_capture, landfill_wo_capture, dumpsite, controlled_dumpsite]
            non_zero_landfills = [x for x in landfills if x.fraction_of_waste > 0]

            city_parameters.landfills = landfills
            city_parameters.non_zero_landfills = non_zero_landfills

    # This should probably be a method of CityParameters
    def update_cityparams_dict(self, city_parameters: dict) -> None:
        """
        Updates the city parameters dictionary with new values.

        Args:
            city_params_dict (dict): The dictionary containing the new values.

        Returns:
            None
        """
        city_params_dict = city_parameters.model_dump()
        keys_to_remove = ["landfills", "non_zero_landfills"]
        for key in keys_to_remove:
            if key in city_params_dict:
                del city_params_dict[key]

        if city_parameters.landfills is not None:
            for landfill in city_parameters.landfills:
                landfill.city_params_dict = city_params_dict
                if hasattr(landfill, "model"):
                    landfill.model.city_params_dict = city_params_dict

        return city_params_dict

    def _calculate_waste_masses(self) -> None:
        waste_masses = {
            waste: frac * self.baseline_parameters.waste_mass
            for waste, frac in self.baseline_parameters.waste_fractions.model_dump().items()
        }
        self.baseline_parameters.waste_masses = WasteMasses(**waste_masses)

    def _calculate_diverted_masses(self, scenario: int = 0) -> None:
        """
        Calculate the diverted masses of different types of waste.

        Args:
            scenario (int): The scenario number to use (0 for baseline, or the number of the alternative scenario).
        """
        if scenario == 0:
            parameters = self.baseline_parameters
        else:
            parameters = self.scenario_parameters.get(scenario - 1)
            if parameters is None:
                raise ValueError(
                    f"Scenario '{scenario}' not found in scenario_parameters."
                )

        diverted_masses = {}

        # if isinstance(parameters.div_fractions.combustion, float):
        #     for div in parameters.div_component_fractions.model_dump().keys():
        #         diverted_masses[div] = {}
        #         fracs = getattr(parameters.div_component_fractions, div)
        #         s = sum(fracs.__dict__.values())
        #         # Make sure the component fractions add up to 1
        #         if s != 0 and np.abs(1 - s) > 0.01:
        #             print(s, 'problems', div)
        #         for waste in fracs.__fields__:
        #             diverted_masses[div][waste] = (
        #                 parameters.waste_mass *
        #                 getattr(parameters.div_fractions, div) *
        #                 getattr(fracs, waste)
        #             )
        # else:
        #     for div in ['compost', 'anaerobic', 'recycling']:
        #         diverted_masses[div] = {}
        #         fracs = getattr(parameters.div_component_fractions, div)
        #         s = sum(fracs.__dict__.values())
        #         # Make sure the component fractions add up to 1
        #         if s != 0 and np.abs(1 - s) > 0.01:
        #             print(s, 'problems', div)
        #         for waste in fracs.__fields__:
        #             diverted_masses[div][waste] = (
        #                 parameters.waste_mass *
        #                 getattr(parameters.div_fractions, div) *
        #                 getattr(fracs, waste)
        #             )

        #     diverted_masses['combustion'] = {}
        #     fracs = parameters.div_component_fractions.combustion
        #     s = sum(fracs.__dict__.values())
        #     # Make sure the component fractions add up to 1
        #     if s != 0 and np.abs(1 - s) > 0.01:
        #         print(s, 'problems', div)
        #     for waste in fracs.__fields__:
        #         diverted_masses['combustion'][waste] = {}
        #         for year in parameters.div_fractions.combustion.index:
        #             diverted_masses['combustion'][waste][year] = (
        #                     parameters.waste_mass *
        #                     parameters.div_fractions.combustion.at[year] *
        #                     getattr(fracs, waste)
        #                 )
        #     diverted_masses['combustion'] = pd.DataFrame(diverted_masses['combustion'])

        # Unsure if this is the right place for this...
        if isinstance(parameters.div_component_fractions.combustion, WasteFractions):
            div_component_fractions = parameters.div_component_fractions
            years = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
            compost_dict = div_component_fractions.compost.model_dump()
            compost = pd.DataFrame(compost_dict, index=years)[
                list(self.div_components["compost"])
            ]
            anaerobic_dict = div_component_fractions.anaerobic.model_dump()
            anaerobic = pd.DataFrame(anaerobic_dict, index=years)[
                list(self.div_components["anaerobic"])
            ]
            combustion_dict = div_component_fractions.combustion.model_dump()
            combustion = pd.DataFrame(combustion_dict, index=years)[
                list(self.div_components["combustion"])
            ]
            recycling_dict = div_component_fractions.recycling.model_dump()
            recycling = pd.DataFrame(recycling_dict, index=years)[
                list(self.div_components["recycling"])
            ]
            div_component_fractions = DivComponentFractionsDF(
                compost=compost,
                anaerobic=anaerobic,
                combustion=combustion,
                recycling=recycling,
            )
            parameters.div_component_fractions = div_component_fractions

        if isinstance(parameters.div_fractions, DiversionFractions):
            div_dict = parameters.div_fractions.model_dump()
            df = pd.DataFrame(
                [div_dict] * len(parameters.div_component_fractions.compost.index),
                index=parameters.div_component_fractions.compost.index,
                columns=div_dict.keys(),
            )
            parameters.div_fractions = df

        for div in parameters.div_component_fractions.model_dump().keys():
            # Get the component fractions for the current diversion type
            fracs = getattr(parameters.div_component_fractions, div)
            s = fracs.sum(axis=1).iat[0]

            # Ensure that the component fractions add up to 1 for each year
            if not (np.allclose(s, 1, atol=0.01) or np.all(s == 0)):
                print(f"Problems with {div}: Fractions do not sum to 1 across years.")

            # Calculate the diverted masses for each waste type
            if isinstance(parameters.waste_generated_df, pd.DataFrame):
                try:
                    diverted_masses[div] = fracs.multiply(
                        parameters.div_fractions.multiply(
                            parameters.waste_generated_df.sum(axis=1), axis=0
                        )[div],
                        axis=0,
                    )[list(self.div_components[div])]
                except:
                    diverted_masses[div] = fracs.multiply(
                        getattr(parameters.div_fractions, div)
                        * parameters.waste_generated_df.sum(axis=1),
                        axis=0,
                    )[list(self.div_components[div])]
            else:
                diverted_masses[div] = fracs.multiply(
                    parameters.div_fractions.multiply(
                        parameters.waste_generated_df.df.sum(axis=1), axis=0
                    )[div],
                    axis=0,
                )[list(self.div_components[div])]

        # # Reduce diverted masses by rejection rates
        # for waste in self.div_components['compost']:
        #     diverted_masses['compost'][waste] *= (
        #         1 - parameters.non_compostable_not_targeted_total
        #     ) * (1 - self.unprocessable[waste])
        # for waste in self.div_components['combustion']:
        #     diverted_masses['combustion'][waste] *= (1 - self.combustion_reject_rate)
        # for waste in self.div_components['recycling']:
        #     diverted_masses['recycling'][waste] *= self.recycling_reject_rates[waste]

        # Apply rejection rates to the diverted masses
        diverted_masses["compost"] = (
            diverted_masses["compost"]
            .multiply((1 - parameters.non_compostable_not_targeted_total), axis=0)
            .multiply((1 - pd.Series(self.unprocessable)), axis=1)
        )
        diverted_masses["combustion"] *= 1 - self.combustion_reject_rate
        for waste in diverted_masses["recycling"].columns:
            diverted_masses["recycling"][waste] *= self.recycling_reject_rates[waste]

        # if isinstance(parameters.div_fractions.combustion, float):
        #     divs = DivMasses(
        #         compost=WasteMasses(**diverted_masses['compost']),
        #         anaerobic=WasteMasses(**diverted_masses['anaerobic']),
        #         combustion=WasteMasses(**diverted_masses['combustion']),
        #         recycling=WasteMasses(**diverted_masses['recycling'])
        #     )
        # else:
        #     divs = DivMasses(
        #         compost=WasteMasses(**diverted_masses['compost']),
        #         anaerobic=WasteMasses(**diverted_masses['anaerobic']),
        #         combustion=diverted_masses['combustion'],
        #         recycling=WasteMasses(**diverted_masses['recycling'])
        #     )

        # Convert diverted masses to DivMassesAnnual
        divs = DivMassesAnnual(
            compost=diverted_masses["compost"],
            anaerobic=diverted_masses["anaerobic"],
            combustion=diverted_masses["combustion"],
            recycling=diverted_masses["recycling"],
        )

        # Save the results in the correct attribute
        parameters.divs = divs

    def dst_baseline_blank(
        self,
        country: str,
        population: int,
        precipitation: float,
        temperature: float,
        population_series: Optional[pd.Series] = None,
        income_id: Optional[str] = None,
    ) -> None:
        """
        Initializes the baseline scenario with given parameters for a blank/custom city.

        Args:
            country (str): The country name.
            population (int): Population of the city.
            precipitation (float): Average annual precipitation in mm/year.
            population_series (pd.Series): the country's population by year, worked
                out once by country_population_trajectory and stored. The city's waste
                grows along it instead of along SWEET's own table. Only its shape
                counts: the city's waste is set by ``population``.
            income_id (str): the country's World Bank income group, from the caller,
                for the disposal split's last fallback
                (``defaults_2019.disposal_split_for``). SWEET holds no income table.

        Returns:
            None
        """

        # Initialize a new CityParameters instance with all required fields
        try:
            iso3 = _iso3_for(country)
        except LookupError:
            raise ValueError(f"Country '{country}' not found.")

        region = defaults_2019.REGION_LOOKUP_ISO3.get(iso3)
        if region is None:
            raise ValueError(f"Region for ISO3 code '{iso3}' not found.")

        precip_zone = defaults_2019.get_precipitation_zone(precipitation)
        years = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)

        # The rates for a country SWEET has no population series for.
        growth_rate_historic = FALLBACK_GROWTH_RATE_HISTORIC
        growth_rate_future = FALLBACK_GROWTH_RATE_FUTURE

        # Calculate waste per capita
        # decision: waste-per-capita-default
        waste_per_capita = defaults_2019.MSW_PER_CAPITA_COUNTRY.get(
            iso3, defaults_2019.MSW_PER_CAPITA_DEFAULTS.get(region, 0)
        )
        waste_mass = waste_per_capita * population / 1000 * 365  # in tons/year

        # Retrieve and normalize waste fractions
        waste_fractions_series = defaults_2019.waste_composition_for(iso3, region)

        waste_fractions_normalized = (
            waste_fractions_series / waste_fractions_series.sum()
        )
        waste_fractions = WasteFractions(**waste_fractions_normalized.to_dict())
        waste_fractions_df = pd.DataFrame(
            [waste_fractions_normalized] * len(years), index=years
        )

        year_of_data_pop = CUSTOM_LOCATION_POPULATION_YEAR

        # Calculate MEF for compost
        try:
            food_frac = waste_fractions_normalized["food"]
            green_frac = waste_fractions_normalized["green"]
            mef_compost = defaults_2019.compost_emission_factor(food_frac, green_frac)
        except:
            mef_compost = 0.0

        # Get decomposition rates
        ks = defaults_2019.K_DEFAULTS.get(precip_zone, None)
        ks = DecompositionRates(
            food=pd.Series(ks.get("food", 0.0), index=years),
            green=pd.Series(ks.get("green", 0.0), index=years),
            wood=pd.Series(ks.get("wood", 0.0), index=years),
            paper_cardboard=pd.Series(ks.get("paper_cardboard", 0.0), index=years),
            textiles=pd.Series(ks.get("textiles", 0.0), index=years),
        )

        # Determine waste split fractions, as the cities table does for a city
        # with no landfill data
        split_fractions = SplitFractions(
            **defaults_2019.disposal_split_for(iso3, region, income_id)
        )

        # Instantiate landfill objects
        years_range = range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
        city_instance_attrs = {
            "city_name": self.city_name,
            "country": country,
            "components": self.components,
            "div_components": self.div_components,
            "waste_types": self.waste_types,
            "unprocessable": self.unprocessable,
            "non_compostable_not_targeted": self.non_compostable_not_targeted,
            "combustion_reject_rate": self.combustion_reject_rate,
            "recycling_reject_rates": self.recycling_reject_rates,
        }
        city_params_dict = {}  # Define appropriately or pass as needed

        # Diversion fractions
        # decision: diversion-defaults
        compost_frac = defaults_2019.FRACTION_COMPOSTED_COUNTRY.get(
            iso3, defaults_2019.FRACTION_COMPOSTED.get(region, 0.0)
        )
        combustion_frac = defaults_2019.FRACTION_INCINERATED_COUNTRY.get(
            iso3, defaults_2019.FRACTION_INCINERATED.get(region, 0.0)
        )

        # Create DataFrame with the same values for all years
        div_fractions = pd.DataFrame(
            {
                "compost": compost_frac,
                "anaerobic": 0.0,
                "combustion": combustion_frac,
                "recycling": 0.0,
            },
            index=years,
        )

        def calculate_component_fractions(
            waste_fractions: WasteFractions, div_type: str
        ) -> WasteFractions:
            components = self.div_components[div_type]
            filtered_fractions = {
                waste: getattr(waste_fractions, waste) for waste in components
            }
            total = sum(filtered_fractions.values())
            normalized_fractions = {
                waste: fraction / total
                for waste, fraction in filtered_fractions.items()
            }
            return WasteFractions(
                **{
                    waste: normalized_fractions.get(waste, 0)
                    for waste in waste_fractions.model_dump().keys()
                }
            )

        div_component_fractions = DivComponentFractions(
            compost=calculate_component_fractions(waste_fractions, "compost"),
            anaerobic=calculate_component_fractions(waste_fractions, "anaerobic"),
            combustion=calculate_component_fractions(waste_fractions, "combustion"),
            recycling=calculate_component_fractions(waste_fractions, "recycling"),
        )

        # Calculate diversion component fractions
        compost_dict = div_component_fractions.compost.model_dump()
        compost = pd.DataFrame(compost_dict, index=years)
        anaerobic_dict = div_component_fractions.anaerobic.model_dump()
        anaerobic = pd.DataFrame(anaerobic_dict, index=years)
        combustion_dict = div_component_fractions.combustion.model_dump()
        combustion = pd.DataFrame(combustion_dict, index=years)
        recycling_dict = div_component_fractions.recycling.model_dump()
        recycling = pd.DataFrame(recycling_dict, index=years)
        div_component_fractions = DivComponentFractionsDF(
            compost=compost,
            anaerobic=anaerobic,
            combustion=combustion,
            recycling=recycling,
        )

        # Calculate non_compostable_not_targeted_total
        non_compostable_not_targeted_total = sum(
            [
                self.non_compostable_not_targeted[x]
                * div_component_fractions.model_dump().get("compost", {}).get(x, 0.0)
                for x in self.div_components["compost"]
            ]
        )
        non_compostable_not_targeted_total = pd.Series(
            non_compostable_not_targeted_total, index=years
        )
        if non_compostable_not_targeted_total.isna().all():
            non_compostable_not_targeted_total = pd.Series(0, index=years)

        # Create gas_capture_efficiency Series
        gas_capture_efficiency_value = gas_capture.GAS_CAPTURE_EFFICIENCY["landfill"]
        gas_capture_efficiency_series = pd.Series(
            gas_capture_efficiency_value, index=years_range
        )

        waste_masses = WasteMasses(
            **(waste_fractions_normalized * waste_mass).to_dict()
        )
        waste_masses_df = waste_fractions_df * waste_mass
        # The country's population, year by year. The constants above are one rate for
        # every country; they stand only for a country SWEET has no series for.
        stored_series = population_series
        population_series, growth_rate_historic, growth_rate_future = _country_growth(
            iso3, year_of_data_pop, growth_rate_historic, growth_rate_future
        )
        if stored_series is not None:
            # The two rates stay the ones a person reads; the stored series is the growth.
            population_series = stored_series
        waste_generated_df = WasteGeneratedDF.create(
            waste_masses_df,
            MODEL_START_YEAR,
            MODEL_END_YEAR,
            year_of_data_pop,
            growth_rate_historic,
            growth_rate_future,
            population_series=population_series,
        )

        # Assign to CityParameters
        baseline = CityParameters(
            waste_fractions=waste_fractions_df,
            div_fractions=div_fractions,
            split_fractions=split_fractions,
            div_component_fractions=div_component_fractions,
            precip=precipitation,
            temperature=temperature,
            growth_rate_historic=growth_rate_historic,
            growth_rate_future=growth_rate_future,
            population_series=population_series,
            waste_per_capita=waste_per_capita,
            precip_zone=precip_zone,
            gas_capture_efficiency=gas_capture_efficiency_series,
            mef_compost=mef_compost,
            waste_mass=pd.Series(waste_mass, index=years),
            waste_masses=waste_masses,
            year_of_data_pop=year_of_data_pop,
            scenario=0,
            implement_year=None,
            divs_df=None,
            waste_generated_df=waste_generated_df,
            city_instance_attrs=city_instance_attrs,
            population=population,
            waste_burning_emissions=None,
            non_compostable_not_targeted_total=non_compostable_not_targeted_total,
            ks=ks,
        )
        self.baseline_parameters = baseline

        # Check masses consistency
        self._check_masses_v2(scenario=0)
        if baseline.input_problems:
            print("Input problems detected in baseline parameters.")
            return

        self._calculate_net_masses()
        if (baseline.net_masses < 0).any().any():
            print(f"Invalid new value")
            return

        # Assign the baseline parameters to the city instance
        # baseline.repopulate_attr_dicts()
        self._calculate_divs()

        # landfill_w_capture = Landfill(
        #     open_date=1990,
        #     close_date=2051,
        #     site_type='landfill',
        #     mcf=pd.Series(1.0, index=years_range),
        #     city_params_dict=city_params_dict,
        #     city_instance_attrs=city_instance_attrs,
        #     landfill_index=0,
        #     fraction_of_waste=split_fractions.landfill_w_capture,
        #     gas_capture=True
        # )
        # landfill_wo_capture = Landfill(
        #     open_date=1990,
        #     close_date=2051,
        #     site_type='landfill',
        #     mcf=pd.Series(1.0, index=years_range),
        #     city_params_dict=city_params_dict,
        #     city_instance_attrs=city_instance_attrs,
        #     landfill_index=1,
        #     fraction_of_waste=split_fractions.landfill_wo_capture,
        #     gas_capture=False
        # )
        # dumpsite = Landfill(
        #     open_date=1990,
        #     close_date=2051,
        #     site_type='dumpsite',
        #     mcf=pd.Series(0.4, index=years_range),
        #     city_params_dict=city_params_dict,
        #     city_instance_attrs=city_instance_attrs,
        #     landfill_index=2,
        #     fraction_of_waste=split_fractions.dumpsite,
        #     gas_capture=False
        # )

        # landfills = [landfill_w_capture, landfill_wo_capture, dumpsite]
        # non_zero_landfills = [lf for lf in landfills if lf.fraction_of_waste > 0]

        # self.baseline_parameters.landfills = landfills
        # self.baseline_parameters.non_zero_landfills = non_zero_landfills
        self.baseline_parameters.repopulate_attr_dicts()

        # Estimate emissions for each landfill
        for landfill in baseline.landfills:
            landfill.estimate_emissions()

        # Calculate baseline emissions
        self.estimate_diversion_emissions(scenario=0)
        self.sum_landfill_emissions(scenario=0)

    # def _calculate_component_fractions(self, baseline: Optional['CityParameters'], div_type: Optional[str], waste_fractions: Optional[pd.Series] = None) -> 'DivComponentFractionsDF':
    #     """
    #     Helper function to calculate component fractions for diversions.

    #     Args:
    #         baseline (Optional[CityParameters]): The baseline city parameters. (Unused in this context)
    #         div_type (Optional[str]): The diversion type. (Unused in this context)
    #         waste_fractions (Optional[pd.Series]): The waste fractions series.

    #     Returns:
    #         DivComponentFractionsDF: Normalized waste fractions for all diversion types as DataFrame.
    #     """
    #     # Since div_type is None, calculate for all diversion types based on div_components
    #     if waste_fractions is None:
    #         raise ValueError("waste_fractions must be provided.")

    #     div_component_fractions = {}
    #     for div in self.div_components.keys():
    #         components = self.div_components[div]
    #         # Initialize fractions to 0
    #         component_fractions = {waste: 0.0 for waste in self.waste_types}
    #         # Assign fractions for relevant components
    #         total = 0.0
    #         for waste in components:
    #             component_fractions[waste] = waste_fractions[waste]
    #             total += waste_fractions[waste]
    #         # Normalize if total > 0
    #         if total > 0:
    #             for waste in component_fractions:
    #                 component_fractions[waste] /= total
    #         div_component_fractions[div] = component_fractions

    #     # Convert to DivComponentFractionsDF
    #     return DivComponentFractionsDF(
    #         compost=div_component_fractions['compost'],
    #         anaerobic=div_component_fractions['anaerobic'],
    #         combustion=div_component_fractions['combustion'],
    #         recycling=div_component_fractions['recycling'],
    #     )

    def cityparams_obj_for_blank_site(
        self,
        country: str,
        population: int,
        precipitation: float,
        temperature: float,
        waste_fractions: float,
        waste_mass_year: dict,
        growth_rate_override: Optional[float] = None,
    ) -> None:
        """
        Initializes the baseline scenario with given parameters for a blank/custom city.

        Args:
            country (str): The country name.
            population (int): Population of the city.
            precipitation (float): Average annual precipitation in mm/year.

        Returns:
            None
        """

        # Initialize a new CityParameters instance with all required fields
        try:
            iso3 = _iso3_for(country)
        except LookupError:
            raise ValueError(f"Country '{country}' not found.")

        region = defaults_2019.REGION_LOOKUP_ISO3.get(iso3)
        if region is None:
            raise ValueError(f"Region for ISO3 code '{iso3}' not found.")

        precip_zone = defaults_2019.get_precipitation_zone(precipitation)

        # Calculate growth rates
        # REPLACE WITH ANDRES TABLE
        # population_1950 = 751_000_000
        # population_2020 = 4_300_000_000
        # population_2035 = 5_300_000_000
        # growth_rate_historic = (population_2020 / population_1950) ** (1 / (2020 - 1950))
        # growth_rate_future = (population_2035 / population_2020) ** (1 / (2035 - 2020))

        year_of_data_pop = {
            "baseline": waste_mass_year.baseline,
            "scenario": waste_mass_year.scenario,
        }

        if year_of_data_pop["scenario"] is None:
            year_of_data_pop["scenario"] = year_of_data_pop["baseline"]

        # A rate the user set is compounded as before. Without one, the waste grows with
        # the country's population year by year, and the two rates are its averages.
        if growth_rate_override is None:
            population_series = country_population_series(iso3)
            if population_series is None:
                raise CustomError(
                    "INVALID_PARAMETERS",
                    f"There is no UN population series for {country}. Enter a waste growth rate.",
                )
            growth_rate_historic, growth_rate_future = average_growth_rates(
                population_series, year_of_data_pop["baseline"]
            )
        else:
            population_series = None
            growth_rate_historic = 1 + growth_rate_override
            growth_rate_future = 1 + growth_rate_override

        # Calculate MEF for compost
        try:
            # 0 is food, 1 is green
            food_frac = waste_fractions.baseline[0]
            green_frac = waste_fractions.baseline[1]
            mef_compost = defaults_2019.compost_emission_factor(food_frac, green_frac)
        except:
            mef_compost = 0.0

        city_instance_attrs = {
            "city_name": self.city_name,
            "country": country,
            "components": self.components,
            "div_components": self.div_components,
            "waste_types": self.waste_types,
            "unprocessable": self.unprocessable,
            "non_compostable_not_targeted": self.non_compostable_not_targeted,
            "combustion_reject_rate": self.combustion_reject_rate,
            "recycling_reject_rates": self.recycling_reject_rates,
        }

        # Assign to CityParameters
        baseline = CityParameters(
            precip=precipitation,
            growth_rate_historic=growth_rate_historic,
            growth_rate_future=growth_rate_future,
            population_series=population_series,
            precip_zone=precip_zone,
            mef_compost=mef_compost,
            year_of_data_pop=year_of_data_pop,
            scenario=0,
            city_instance_attrs=city_instance_attrs,
            population=population,
            temperature=temperature,
        )
        self.baseline_parameters = baseline

    def _calc_compost_vol(self, compost_fraction: float, new: bool = False) -> tuple:
        """
        Calculate the mass of compost. Old, still in use a little, should go away.

        Args:
            compost_fraction (float): Fraction of waste that is compostable.
            new (bool): Flag to indicate if it's a new scenario.
        Returns:
            tuple: A tuple containing the compost mass and the compost waste fractions.
        """

        compost_total = compost_fraction * self.baseline_parameters.waste_mass
        fraction_compostable_types = sum(
            [
                self.baseline_parameters.waste_fractions.model_dump()[x]
                for x in self.div_components["compost"]
            ]
        )

        if compost_fraction != 0:
            compost_waste_fractions = {
                x: self.baseline_parameters.waste_fractions.model_dump()[x]
                / fraction_compostable_types
                for x in self.div_components["compost"]
            }
            non_compostable_not_targeted = NON_COMPOSTABLE_NOT_TARGETED
            non_compostable_not_targeted_total = sum(
                [
                    non_compostable_not_targeted[x] * compost_waste_fractions[x]
                    for x in self.div_components["compost"]
                ]
            )

            compost = {}
            if (
                new
                and sum(
                    self.baseline_parameters.div_component_fractions.compost.model_dump().values()
                )
                != 0
            ):
                for waste in self.div_components["compost"]:
                    compost[waste] = (
                        compost_total
                        * (1 - non_compostable_not_targeted_total)
                        * self.baseline_parameters.div_component_fractions.compost.model_dump()[
                            waste
                        ]
                        * (1 - self.unprocessable[waste])
                    )
                compost_waste_fractions = (
                    self.baseline_parameters.div_component_fractions.compost
                )
            else:
                for waste in self.div_components["compost"]:
                    compost[waste] = (
                        compost_total
                        * (1 - non_compostable_not_targeted_total)
                        * compost_waste_fractions[waste]
                        * (1 - self.unprocessable[waste])
                    )
        else:
            compost = {x: 0 for x in self.div_components["compost"]}
            compost_waste_fractions = {x: 0 for x in self.div_components["compost"]}
            non_compostable_not_targeted = {
                "food": 0,
                "green": 0,
                "wood": 0,
                "paper_cardboard": 0,
            }
            non_compostable_not_targeted_total = 0

        self.compost_total = compost_total
        self.fraction_compostable_types = fraction_compostable_types
        # self.non_compostable_not_targeted = non_compostable_not_targeted

        return compost, compost_waste_fractions

    def _calc_anaerobic_vol(
        self, anaerobic_fraction: float, new: bool = False
    ) -> tuple:
        """
        Calculate the mass of anaerobically digested waste.Old, still in use a little, should go away.

        Args:
            anaerobic_fraction (float): Fraction of waste that is anaerobic.
            new (bool): Flag to indicate if it's a new scenario.
        Returns:
            tuple: A tuple containing the anaerobic mass and the anaerobic waste fractions.
        """
        anaerobic_total = anaerobic_fraction * self.baseline_parameters.waste_mass
        fraction_anaerobic_types = sum(
            [
                self.baseline_parameters.waste_fractions.model_dump()[x]
                for x in self.div_components["anaerobic"]
            ]
        )

        if anaerobic_fraction != 0:
            anaerobic_waste_fractions = {
                x: self.baseline_parameters.waste_fractions.model_dump()[x]
                / fraction_anaerobic_types
                for x in self.div_components["anaerobic"]
            }

            if (
                new
                and sum(
                    self.baseline_parameters.div_component_fractions.anaerobic.model_dump().values()
                )
                != 0
            ):
                anaerobic = {
                    x: anaerobic_total
                    * self.baseline_parameters.div_component_fractions.anaerobic.model_dump()[
                        x
                    ]
                    for x in self.div_components["anaerobic"]
                }
                anaerobic_waste_fractions = (
                    self.baseline_parameters.div_component_fractions.anaerobic
                )
            else:
                anaerobic = {
                    x: anaerobic_total * anaerobic_waste_fractions[x]
                    for x in self.div_components["anaerobic"]
                }
        else:
            anaerobic = {x: 0 for x in self.div_components["anaerobic"]}
            anaerobic_waste_fractions = {x: 0 for x in self.div_components["anaerobic"]}

        self.anaerobic_total = anaerobic_total
        return anaerobic, anaerobic_waste_fractions

    def _calc_combustion_vol(
        self, combustion_fraction: float, new: bool = False
    ) -> tuple:
        """
        Calculate the mass of combusted waste. Old, still in use a little, should go away.
        Args:
            combustion_fraction (float): Fraction of waste that is combusted.
            new (bool): Flag to indicate if it's a new scenario.
        Returns:
            tuple: A tuple containing the combustion mass and the combustion waste fractions.
        """
        combustion_total = combustion_fraction * self.baseline_parameters.waste_mass
        fraction_combustion_types = sum(
            [
                self.baseline_parameters.waste_fractions.model_dump()[x]
                for x in self.div_components["combustion"]
            ]
        )
        combustion_waste_fractions = {
            x: self.baseline_parameters.waste_fractions.model_dump()[x]
            / fraction_combustion_types
            for x in self.div_components["combustion"]
        }

        if (
            new
            and sum(
                self.baseline_parameters.div_component_fractions.combustion.model_dump().values()
            )
            != 0
        ):
            combustion = {
                x: combustion_total
                * self.baseline_parameters.div_component_fractions.combustion.model_dump()[
                    x
                ]
                * (1 - self.combustion_reject_rate)
                for x in self.div_components["combustion"]
            }
            combustion_waste_fractions = (
                self.baseline_parameters.div_component_fractions.combustion
            )
        else:
            combustion = {
                x: combustion_total
                * combustion_waste_fractions[x]
                * (1 - self.combustion_reject_rate)
                for x in self.div_components["combustion"]
            }

        return combustion, combustion_waste_fractions

    def _calc_recycling_vol(
        self, recycling_fraction: float, new: bool = False
    ) -> tuple:
        """
        Calculate the mass of recycled waste. Old, still in use a little, should go away.

        Args:
            recycling_fraction (float): Fraction of waste that is recycled.
            new (bool): Flag to indicate if it's a new scenario.
        Returns:
            tuple: A tuple containing the recycling mass and the recycling waste fractions.
        """

        recycling_total = recycling_fraction * self.baseline_parameters.waste_mass
        fraction_recyclable_types = sum(
            [
                self.baseline_parameters.waste_fractions.model_dump()[x]
                for x in self.div_components["recycling"]
            ]
        )
        recycling_reject_rates = self.recycling_reject_rates

        if recycling_fraction != 0:
            recycling_waste_fractions = {
                x: self.baseline_parameters.waste_fractions.model_dump()[x]
                / fraction_recyclable_types
                for x in self.div_components["recycling"]
            }

            if (
                new
                and sum(
                    self.baseline_parameters.div_component_fractions.recycling.model_dump().values()
                )
                != 0
            ):
                recycling = {
                    x: recycling_total
                    * self.baseline_parameters.div_component_fractions.recycling.model_dump()[
                        x
                    ]
                    * recycling_reject_rates[x]
                    for x in self.div_components["recycling"]
                }
                recycling_waste_fractions = (
                    self.baseline_parameters.div_component_fractions.recycling
                )
            else:
                recycling = {
                    x: recycling_total
                    * recycling_waste_fractions[x]
                    * recycling_reject_rates[x]
                    for x in self.div_components["recycling"]
                }
        else:
            recycling = {x: 0 for x in self.div_components["recycling"]}
            recycling_waste_fractions = {x: 0 for x in self.div_components["recycling"]}

        self.recycling_total = recycling_total
        return recycling, recycling_waste_fractions

    def estimate_diversion_emissions(self, scenario: int) -> None:
        """
        Estimates emissions from composted and anaerobically digested waste for a specific scenario.

        Args:
            scenario (int): The scenario number to use (0 for baseline, or the number of the alternative scenario).

        Returns:
            None: Updates the emissions attributes in the scenario parameters.
        """

        if scenario == 0:
            parameters = self.baseline_parameters
        else:
            parameters = self.scenario_parameters[scenario - 1]

        # Two units on purpose, as in the SWEET Excel: mef_compost is already
        # t CO2e per tonne (see advanced_dst_city._mef_compost), mef_anaerobic is
        # t CH4 per tonne and takes the GWP here. sum_landfill_emissions divides
        # the total by 28, so both come out as methane.
        compost_emissions = parameters.divs_df.compost * parameters.mef_compost
        anaerobic_emissions = (
            parameters.divs_df.anaerobic
            * defaults_2019.MEF_ANAEROBIC
            * defaults_2019.CH4_TO_CO2E
        )

        parameters.organic_emissions = compost_emissions.add(
            anaerobic_emissions, fill_value=0
        )

    def sum_landfill_emissions(self, scenario: int, simple=False, trace_monthly=False) -> None:
        """
        Aggregates emissions produced by the landfills for a specific scenario.

        Args:
            scenario (int): The scenario number to use (0 for baseline, or the number of the alternative scenario).
            trace_monthly (bool): The landfills ran on the monthly engine (Climate TRACE). Each
                month then adds a twelfth of its year's diversion emissions.

        Returns:
            None: Updates the emissions attributes in the scenario parameters.
        """

        if scenario == 0:
            parameters = self.baseline_parameters
            organic_emissions = parameters.organic_emissions
            valid_landfills = [
                lf
                for lf in parameters.landfills
                if lf is not None and lf.emissions is not None
            ]
            years_union = valid_landfills[0].emissions.index
            for lf in valid_landfills[1:]:
                years_union = years_union.union(lf.emissions.index)
            landfill_emissions_list = [
                x.emissions.reindex(years_union, fill_value=0).map(
                    self.convert_methane_m3_to_ton_co2e
                )
                / GWP100_CH4
                for x in valid_landfills
            ]
        elif simple:
            parameters = self.scenario_parameters[scenario - 1]
            organic_emissions = parameters.organic_emissions
            # landfill_emissions = [x.emissions.map(self.convert_methane_m3_to_ton_co2e) for x in parameters.landfills]
            years_union = parameters.landfills[0].emissions.index
            # Union the index of each subsequent landfill with the years_union
            for x in parameters.landfills[1:]:
                years_union = years_union.union(x.emissions.index)
            landfill_emissions_list = [
                x.emissions.reindex(years_union, fill_value=0).map(
                    self.convert_methane_m3_to_ton_co2e
                )
                / GWP100_CH4
                for x in parameters.landfills
            ]
        else:
            parameters = self.scenario_parameters[scenario - 1]
            organic_emissions = parameters.organic_emissions
            # landfill_emissions = [x.emissions.map(self.convert_methane_m3_to_ton_co2e) for x in parameters.landfills]
            years_union = parameters.landfills[0].emissions.index
            # Union the index of each subsequent landfill with the years_union
            for x in parameters.landfills[1:]:
                years_union = years_union.union(x.emissions.index)
            landfill_emissions_list = [
                x.emissions.reindex(years_union, fill_value=0).map(
                    self.convert_methane_m3_to_ton_co2e
                )
                / GWP100_CH4
                for x in parameters.landfills
            ]

        # Concatenate all emissions dataframes
        # all_emissions = sum(landfill_emissions)

        # Reindex each landfill DataFrame to the full range of years, filling missing values with zeros
        # landfill_emissions = [
        #     x.emissions.reindex(years_union, fill_value=0).map(self.convert_methane_m3_to_ton_co2e)
        #     for x in parameters.landfills
        # ]

        # Sum the emissions dataframes
        summed_landfill_emissions = sum(landfill_emissions_list)

        # Group by the year index and sum the emissions for each year
        # summed_landfill_emissions = all_emissions.groupby(all_emissions.index).sum()

        # # Remove total
        summed_landfill_emissions.drop("total", axis=1, inplace=True)

        # summed_diversion_emissions = organic_emissions.loc[:, list(self.components)] / 28
        summed_diversion_emissions = (
            organic_emissions.reindex(
                columns=summed_landfill_emissions.columns, fill_value=0
            )
            / GWP100_CH4
        )

        # Repeat with addition of diverted waste emissions
        if trace_monthly:
            # First, convert annual index to datetime if it isn't already
            if not isinstance(summed_diversion_emissions.index, pd.DatetimeIndex):
                summed_diversion_emissions.index = pd.to_datetime(summed_diversion_emissions.index, format='%Y')

            # Each month takes a twelfth of its own year's diversion emissions.
            # decision: monthly-from-decay-model
            # Look the year up rather than resampling: the annual rows are dated
            # 1 January, so a month-start resample ends at January of the last
            # year. February to December 2050 then came out NaN, and 0 in
            # total_emissions, while the landfills were still emitting.
            months = summed_landfill_emissions.index
            monthly_diversion_emissions = (
                summed_diversion_emissions.set_axis(summed_diversion_emissions.index.year)
                .reindex(months.year)
                .set_axis(months)
                / 12
            )
            summed_emissions = sum(
                [
                    summed_landfill_emissions.loc[:, list(self.components)],
                    monthly_diversion_emissions.loc[:, list(self.components)],
                ]
            )
        else:
            summed_emissions = sum(
                [
                    summed_landfill_emissions.loc[:, list(self.components)],
                    summed_diversion_emissions.loc[summed_landfill_emissions.index, :],
                ]
            )
        # summed_emissions = all_emissions.groupby(all_emissions.index).sum()
        # summed_emissions.drop('total', axis=1, inplace=True)
        # summed_emissions /= 28

        summed_landfill_emissions["total"] = summed_landfill_emissions.sum(axis=1)
        summed_diversion_emissions["total"] = summed_diversion_emissions.sum(axis=1)
        summed_emissions["total"] = summed_emissions.sum(axis=1)

        parameters.landfill_emissions = summed_landfill_emissions
        parameters.diversion_emissions = summed_diversion_emissions
        parameters.total_emissions = summed_emissions.astype(float).fillna(0)

    def _check_masses_v2(
        self,
        scenario: int,
        advanced_baseline: bool = False,
        advanced_dst: bool = False,
        implement_year: int = None,
    ) -> None:
        """
        Adjusts diversion waste type fractions/masses if more of a waste type is being diverted than generated.
        We have to make sure we're not trying to compost more food waste than we have, for example.

        Args:
            scenario (int): Scenario index.
            advanced_baseline (bool): Flag for advanced baseline scenario.
            advanced_dst (bool): Flag for advanced diversion scenario.
            implement_year (int): Year of implementation for the scenario.
        Returns:
            None: Updates the parameters in place.
        """
        if scenario == 0:
            parameters = self.baseline_parameters
        else:
            parameters = self.scenario_parameters[scenario - 1]

        if (not advanced_baseline) and (not advanced_dst):
            if isinstance(parameters.div_fractions, pd.DataFrame):
                diversion_fractions_instance = DiversionFractions(
                    compost=parameters.div_fractions.at[2000, "compost"],
                    anaerobic=parameters.div_fractions.at[2000, "anaerobic"],
                    combustion=parameters.div_fractions.at[2000, "combustion"],
                    recycling=parameters.div_fractions.at[2000, "recycling"],
                )
            else:
                diversion_fractions_instance = DiversionFractions(
                    compost=parameters.div_fractions.compost,
                    anaerobic=parameters.div_fractions.anaerobic,
                    combustion=parameters.div_fractions.combustion,
                    recycling=parameters.div_fractions.recycling,
                )
            div_component_fractions_instance = DivComponentFractions(
                compost=WasteFractions(
                    **parameters.div_component_fractions.compost.loc[2000, :]
                ),
                anaerobic=WasteFractions(
                    **parameters.div_component_fractions.anaerobic.loc[2000, :]
                ),
                combustion=WasteFractions(
                    **parameters.div_component_fractions.combustion.loc[2000, :]
                ),
                recycling=WasteFractions(
                    **parameters.div_component_fractions.recycling.loc[2000, :]
                ),
            )
            waste_fractions_instance = WasteFractions(
                **parameters.waste_fractions.loc[2000, :]
            )
            (
                parameters.adjusted_diversion_constituents,
                parameters.input_problems,
                parameters.divs,
                parameters.div_component_fractions,
            ) = self.mass_checker_math(
                div_fractions=diversion_fractions_instance,
                div_component_fractions=div_component_fractions_instance,
                waste_fractions=waste_fractions_instance,
                scenario=scenario,
            )
            self._record_capped_incineration(
                parameters, diversion_fractions_instance.combustion
            )

            return

        else:
            unique_divsets = parameters.div_fractions.drop_duplicates()

            # Initialize empty DataFrames to build the final instances
            div_masses_df = DivsDF(
                compost=pd.DataFrame(
                    index=parameters.div_fractions.index, columns=list(self.waste_types)
                ),
                anaerobic=pd.DataFrame(
                    index=parameters.div_fractions.index, columns=list(self.waste_types)
                ),
                combustion=pd.DataFrame(
                    index=parameters.div_fractions.index, columns=list(self.waste_types)
                ),
                recycling=pd.DataFrame(
                    index=parameters.div_fractions.index, columns=list(self.waste_types)
                ),
            )
            div_component_fractions_df = DivComponentFractionsDF(
                compost=pd.DataFrame(
                    index=parameters.div_fractions.index,
                    columns=parameters.div_component_fractions.compost.columns,
                ),
                anaerobic=pd.DataFrame(
                    index=parameters.div_fractions.index,
                    columns=parameters.div_component_fractions.anaerobic.columns,
                ),
                combustion=pd.DataFrame(
                    index=parameters.div_fractions.index,
                    columns=parameters.div_component_fractions.combustion.columns,
                ),
                recycling=pd.DataFrame(
                    index=parameters.div_fractions.index,
                    columns=parameters.div_component_fractions.recycling.columns,
                ),
            )

            for i, row in unique_divsets.iterrows():
                corresponding_year = row.name
                next_year = (
                    unique_divsets.index[i + 1]
                    if i + 1 < len(unique_divsets)
                    else parameters.div_fractions.index[-1] + 1
                )
                year_range = range(corresponding_year, next_year)

                diversion_fractions_instance = DiversionFractions(
                    compost=parameters.div_fractions.at[corresponding_year, "compost"],
                    anaerobic=parameters.div_fractions.at[
                        corresponding_year, "anaerobic"
                    ],
                    combustion=parameters.div_fractions.at[
                        corresponding_year, "combustion"
                    ],
                    recycling=parameters.div_fractions.at[
                        corresponding_year, "recycling"
                    ],
                )
                div_component_fractions_instance = DivComponentFractions(
                    compost=WasteFractions(
                        **parameters.div_component_fractions.compost.loc[
                            corresponding_year, :
                        ].to_dict()
                    ),
                    anaerobic=WasteFractions(
                        **parameters.div_component_fractions.anaerobic.loc[
                            corresponding_year, :
                        ].to_dict()
                    ),
                    combustion=WasteFractions(
                        **parameters.div_component_fractions.combustion.loc[
                            corresponding_year, :
                        ].to_dict()
                    ),
                    recycling=WasteFractions(
                        **parameters.div_component_fractions.recycling.loc[
                            corresponding_year, :
                        ].to_dict()
                    ),
                )
                waste_fractions_instance = WasteFractions(
                    **parameters.waste_fractions.loc[corresponding_year, :].to_dict()
                )
                (
                    parameters.adjusted_diversion_constituents,
                    parameters.input_problems,
                    divs,
                    div_component_fractions,
                ) = self.mass_checker_math(
                    div_fractions=diversion_fractions_instance,
                    div_component_fractions=div_component_fractions_instance,
                    waste_fractions=waste_fractions_instance,
                    scenario=scenario,
                    corresponding_year=corresponding_year,
                )
                self._record_capped_incineration(
                    parameters, diversion_fractions_instance.combustion, year_range
                )

                # Populate the DataFrames for all years in the range
                # Check at some point if this is actually working right.
                # div_masses_df.loc[year_range, :] = pd.DataFrame([divs] * len(year_range), index=year_range)

                if isinstance(divs, dict):
                    if implement_year in year_range:
                        year_ranges = {}
                        year_ranges["baseline"] = range(year_range[0], implement_year)
                        year_ranges["scenario"] = range(
                            implement_year, year_range[-1] + 1
                        )
                        div_masses_df_split_up = {
                            "baseline": DivsDF(
                                compost=pd.DataFrame(
                                    index=year_ranges["baseline"],
                                    columns=list(self.waste_types),
                                ),
                                anaerobic=pd.DataFrame(
                                    index=year_ranges["baseline"],
                                    columns=list(self.waste_types),
                                ),
                                combustion=pd.DataFrame(
                                    index=year_ranges["baseline"],
                                    columns=list(self.waste_types),
                                ),
                                recycling=pd.DataFrame(
                                    index=year_ranges["baseline"],
                                    columns=list(self.waste_types),
                                ),
                            ),
                            "scenario": DivsDF(
                                compost=pd.DataFrame(
                                    index=year_ranges["scenario"],
                                    columns=list(self.waste_types),
                                ),
                                anaerobic=pd.DataFrame(
                                    index=year_ranges["scenario"],
                                    columns=list(self.waste_types),
                                ),
                                combustion=pd.DataFrame(
                                    index=year_ranges["scenario"],
                                    columns=list(self.waste_types),
                                ),
                                recycling=pd.DataFrame(
                                    index=year_ranges["scenario"],
                                    columns=list(self.waste_types),
                                ),
                            ),
                        }
                        for period in ["baseline", "scenario"]:
                            div_masses_df_split_up[period].compost.loc[
                                year_ranges[period], :
                            ] = pd.DataFrame(
                                [divs[period].compost.model_dump()]
                                * len(year_ranges[period]),
                                index=year_ranges[period],
                            )
                            div_masses_df_split_up[period].anaerobic.loc[
                                year_ranges[period], :
                            ] = pd.DataFrame(
                                [divs[period].anaerobic.model_dump()]
                                * len(year_ranges[period]),
                                index=year_ranges[period],
                            )
                            div_masses_df_split_up[period].combustion.loc[
                                year_ranges[period], :
                            ] = pd.DataFrame(
                                [divs[period].combustion.model_dump()]
                                * len(year_ranges[period]),
                                index=year_ranges[period],
                            )
                            div_masses_df_split_up[period].recycling.loc[
                                year_ranges[period], :
                            ] = pd.DataFrame(
                                [divs[period].recycling.model_dump()]
                                * len(year_ranges[period]),
                                index=year_ranges[period],
                            )

                        div_masses_df.compost.loc[year_range, :] = pd.concat(
                            [
                                div_masses_df_split_up["baseline"].compost,
                                div_masses_df_split_up["scenario"].compost,
                            ]
                        )
                        div_masses_df.anaerobic.loc[year_range, :] = pd.concat(
                            [
                                div_masses_df_split_up["baseline"].anaerobic,
                                div_masses_df_split_up["scenario"].anaerobic,
                            ]
                        )
                        div_masses_df.combustion.loc[year_range, :] = pd.concat(
                            [
                                div_masses_df_split_up["baseline"].combustion,
                                div_masses_df_split_up["scenario"].combustion,
                            ]
                        )
                        div_masses_df.recycling.loc[year_range, :] = pd.concat(
                            [
                                div_masses_df_split_up["baseline"].recycling,
                                div_masses_df_split_up["scenario"].recycling,
                            ]
                        )
                    elif implement_year < year_range[0]:
                        div_masses_df.compost.loc[year_range, :] = pd.DataFrame(
                            [divs["baseline"].compost] * len(year_range),
                            index=year_range,
                        )
                        div_masses_df.anaerobic.loc[year_range, :] = pd.DataFrame(
                            [divs["baseline"].anaerobic] * len(year_range),
                            index=year_range,
                        )
                        div_masses_df.combustion.loc[year_range, :] = pd.DataFrame(
                            [divs["baseline"].combustion] * len(year_range),
                            index=year_range,
                        )
                        div_masses_df.recycling.loc[year_range, :] = pd.DataFrame(
                            [divs["baseline"].recycling] * len(year_range),
                            index=year_range,
                        )
                    else:
                        div_masses_df.compost.loc[year_range, :] = pd.DataFrame(
                            [divs["scenario"].compost] * len(year_range),
                            index=year_range,
                        )
                        div_masses_df.anaerobic.loc[year_range, :] = pd.DataFrame(
                            [divs["scenario"].anaerobic] * len(year_range),
                            index=year_range,
                        )
                        div_masses_df.combustion.loc[year_range, :] = pd.DataFrame(
                            [divs["scenario"].combustion] * len(year_range),
                            index=year_range,
                        )
                        div_masses_df.recycling.loc[year_range, :] = pd.DataFrame(
                            [divs["scenario"].recycling] * len(year_range),
                            index=year_range,
                        )

                    div_component_fractions_df.compost.loc[year_range, :] = (
                        pd.DataFrame(
                            [div_component_fractions.compost.model_dump()]
                            * len(year_range),
                            index=year_range,
                        )
                    )
                    div_component_fractions_df.anaerobic.loc[year_range, :] = (
                        pd.DataFrame(
                            [div_component_fractions.anaerobic.model_dump()]
                            * len(year_range),
                            index=year_range,
                        )
                    )
                    div_component_fractions_df.combustion.loc[year_range, :] = (
                        pd.DataFrame(
                            [div_component_fractions.combustion.model_dump()]
                            * len(year_range),
                            index=year_range,
                        )
                    )
                    div_component_fractions_df.recycling.loc[year_range, :] = (
                        pd.DataFrame(
                            [div_component_fractions.recycling.model_dump()]
                            * len(year_range),
                            index=year_range,
                        )
                    )
                else:
                    try:
                        div_masses_df["compost"].loc[year_range, :] = pd.DataFrame(
                            [divs["compost"]] * len(year_range), index=year_range
                        )
                        div_masses_df["anaerobic"].loc[year_range, :] = pd.DataFrame(
                            [divs["anaerobic"]] * len(year_range), index=year_range
                        )
                        div_masses_df["combustion"].loc[year_range, :] = pd.DataFrame(
                            [divs["combustion"]] * len(year_range), index=year_range
                        )
                        div_masses_df["recycling"].loc[year_range, :] = pd.DataFrame(
                            [divs["recycling"]] * len(year_range), index=year_range
                        )

                        div_component_fractions_df["compost"].loc[year_range, :] = (
                            pd.DataFrame(
                                [div_component_fractions["compost"]] * len(year_range),
                                index=year_range,
                            )
                        )
                        div_component_fractions_df["anaerobic"].loc[year_range, :] = (
                            pd.DataFrame(
                                [div_component_fractions["anaerobic"]]
                                * len(year_range),
                                index=year_range,
                            )
                        )
                        div_component_fractions_df["combustion"].loc[year_range, :] = (
                            pd.DataFrame(
                                [div_component_fractions["combustion"]]
                                * len(year_range),
                                index=year_range,
                            )
                        )
                        div_component_fractions_df["recycling"].loc[year_range, :] = (
                            pd.DataFrame(
                                [div_component_fractions["recycling"]]
                                * len(year_range),
                                index=year_range,
                            )
                        )
                    except:
                        div_masses_df.compost.loc[year_range, :] = pd.DataFrame(
                            [divs.compost.model_dump()] * len(year_range),
                            index=year_range,
                        )
                        div_masses_df.anaerobic.loc[year_range, :] = pd.DataFrame(
                            [divs.anaerobic.model_dump()] * len(year_range),
                            index=year_range,
                        )
                        div_masses_df.combustion.loc[year_range, :] = pd.DataFrame(
                            [divs.combustion.model_dump()] * len(year_range),
                            index=year_range,
                        )
                        div_masses_df.recycling.loc[year_range, :] = pd.DataFrame(
                            [divs.recycling.model_dump()] * len(year_range),
                            index=year_range,
                        )

                        div_component_fractions_df.compost.loc[year_range, :] = (
                            pd.DataFrame(
                                [div_component_fractions.compost.model_dump()]
                                * len(year_range),
                                index=year_range,
                            )
                        )
                        div_component_fractions_df.anaerobic.loc[year_range, :] = (
                            pd.DataFrame(
                                [div_component_fractions.anaerobic.model_dump()]
                                * len(year_range),
                                index=year_range,
                            )
                        )
                        div_component_fractions_df.combustion.loc[year_range, :] = (
                            pd.DataFrame(
                                [div_component_fractions.combustion.model_dump()]
                                * len(year_range),
                                index=year_range,
                            )
                        )
                        div_component_fractions_df.recycling.loc[year_range, :] = (
                            pd.DataFrame(
                                [div_component_fractions.recycling.model_dump()]
                                * len(year_range),
                                index=year_range,
                            )
                        )

            try:
                # Create the final instances
                final_div_masses_annual = DivMassesAnnual(
                    compost=div_masses_df["compost"],
                    anaerobic=div_masses_df["anaerobic"],
                    combustion=div_masses_df["combustion"],
                    recycling=div_masses_df["recycling"],
                )

                final_div_component_fractions_df = DivComponentFractionsDF(
                    compost=div_component_fractions_df["compost"],
                    anaerobic=div_component_fractions_df["anaerobic"],
                    combustion=div_component_fractions_df["combustion"],
                    recycling=div_component_fractions_df["recycling"],
                )
            except:
                # Create the final instances
                final_div_masses_annual = DivMassesAnnual(
                    compost=div_masses_df.compost.loc[
                        :, list(self.div_components["compost"])
                    ],
                    anaerobic=div_masses_df.anaerobic.loc[
                        :, list(self.div_components["anaerobic"])
                    ],
                    combustion=div_masses_df.combustion.loc[
                        :, list(self.div_components["combustion"])
                    ],
                    recycling=div_masses_df.recycling.loc[
                        :, list(self.div_components["recycling"])
                    ],
                )

                final_div_component_fractions_df = DivComponentFractionsDF(
                    compost=div_component_fractions_df.compost.loc[
                        :, list(self.div_components["compost"])
                    ],
                    anaerobic=div_component_fractions_df.anaerobic.loc[
                        :, list(self.div_components["anaerobic"])
                    ],
                    combustion=div_component_fractions_df.combustion.loc[
                        :, list(self.div_components["combustion"])
                    ],
                    recycling=div_component_fractions_df.recycling.loc[
                        :, list(self.div_components["recycling"])
                    ],
                )

            parameters.divs = final_div_masses_annual
            parameters.div_component_fractions = final_div_component_fractions_df

            return

    # decision: diversion-eligibility
    @staticmethod
    def _record_capped_incineration(parameters, burned: float, years=None) -> None:
        """Record the incineration `mass_checker_math` burned as the city's share.

        A share can be more than the burnable waste left: data that counts the metal
        and glass sent to the incinerator, or a site tool's incinerator taking all it
        is sent. `mass_checker_math` then burns all the burnable waste left, and the
        city's incineration is that, so what a caller reads, and what
        `_calculate_diverted_masses` multiplies, is what was burned. A share that
        fitted is left alone.
        """
        from SWEET_python.dst_allocation import ACCEPT_TOLERANCE

        fractions = parameters.div_fractions
        if isinstance(fractions, pd.DataFrame):
            rows = fractions.index if years is None else fractions.index.intersection(list(years))
            column = fractions.loc[rows, "combustion"]
            if (column > burned + ACCEPT_TOLERANCE).any():
                fractions.loc[rows, "combustion"] = burned
        elif isinstance(getattr(fractions, "combustion", None), (int, float)):
            if fractions.combustion > burned + ACCEPT_TOLERANCE:
                fractions.combustion = burned

    # decision: diversion-split
    def mass_checker_math(
        self,
        div_fractions: DiversionFractions,
        div_component_fractions: DivComponentFractions,
        waste_fractions: WasteFractions,
        scenario: int,
        corresponding_year: int = 2000,
    ) -> tuple:
        """
        This function has the actual math for check_masses_v2.

        Args:
            div_fractions (DiversionFractions): Diversion fractions.
            div_component_fractions (DivComponentFractions): Component fractions for each diversion type.
            waste_fractions (WasteFractions): Waste fractions.
            scenario (int): Scenario index.
            corresponding_year (int): Year of the scenario.
        Returns:
            tuple: A tuple containing adjusted diversion constituents, input problems, divs, and div component fractions.
        """
        from SWEET_python import dst_allocation

        three = dst_allocation.NON_COMBUSTION
        waste_dict = waste_fractions.model_dump()
        targets = {div: getattr(div_fractions, div) for div in dst_allocation.TREATMENTS}
        components_multiplied_through = {
            div: {
                waste: targets[div] * share
                for waste, share in getattr(div_component_fractions, div).model_dump().items()
            }
            for div in three
        }

        # Composting, digestion and recycling take their own mixes as they are, when
        # those fit: no type over-drawn, and each mix adding up to its share.
        over_drawn = any(
            waste_dict[waste]
            - sum(components_multiplied_through[div].get(waste, 0) for div in three)
            < -MASS_CHECK_TOLERANCE
            for waste in waste_dict
        )
        # Under-delivery: a requested treatment whose proportional component
        # fractions don't actually sum to its target (e.g. an empty/insufficient
        # eligible pool -> 0-ton "silent accept"). Such cases must NOT pass as they
        # are; route them through the re-split, which reallocates or raises.
        under_delivery = any(
            np.abs(targets[div] - sum(components_multiplied_through[div].values()))
            > MASS_CHECK_TOLERANCE
            for div in three
        )
        adjusted_diversion_constituents = bool(over_drawn or under_delivery)

        if adjusted_diversion_constituents:
            # --- The re-split (SWEET_python/dst_allocation.py) ---
            # Keep each of the three's mix where the waste allows: an over-drawn
            # type is shared among the diversions that take it, and each makes up
            # the rest from its other types in its own proportions. Where nothing is
            # over-drawn this gives the mixes as they are, so a slider moving into
            # this branch doesn't jump, and raising a slider never diverts less of
            # any type.
            alloc_result = dst_allocation.proportional_allocation(
                waste_dict,
                targets,
                mixes={
                    div: getattr(div_component_fractions, div).model_dump()
                    for div in three
                },
                eligibility=self.div_components,
            )

            if not alloc_result["feasible"]:
                # Build an actionable message naming a specific slider + its cap.
                support = alloc_result["support"]

                def _cap(t, others, treatments):
                    return dst_allocation.max_feasible_target(
                        t, waste_dict, others, eligibility=support, treatments=treatments
                    )

                # Stage 1: a slider that on its own exceeds its eligible-waste pool
                # (clearest message -- a fixed, city-specific ceiling).
                for t in three:
                    if targets[t] <= 0:
                        continue
                    standalone = _cap(t, {}, (t,))
                    if targets[t] > standalone + 1e-6:
                        raise CustomError(
                            "INVALID_PARAMETERS",
                            f"{t.capitalize()} can be at most {standalone * 100:.1f}% "
                            f"of this city's waste (only that much is eligible for "
                            f"{t}), but {targets[t] * 100:.1f}% was requested.",
                        )
                # Stage 2: each fits alone but the combination over-draws a shared
                # waste type -- name a slider whose reduction restores feasibility.
                for t in three:
                    if targets[t] <= 0:
                        continue
                    cond = _cap(t, {k: targets[k] for k in three if k != t}, three)
                    if targets[t] > cond + 1e-6:
                        raise CustomError(
                            "INVALID_PARAMETERS",
                            f"{t.capitalize()} can be at most {cond * 100:.1f}% given "
                            f"the other diversion selections for this city, but "
                            f"{targets[t] * 100:.1f}% was requested. Reduce "
                            f"{t} or the other diversion sliders.",
                        )
                raise CustomError(
                    "INVALID_PARAMETERS",
                    "The requested diversion combination cannot be met by this "
                    "city's waste composition. Reduce one or more diversion sliders.",
                )

            # Overwrite the three with the re-split (fraction-of-total-waste units,
            # exactly what components_multiplied_through holds).
            for div in three:
                components_multiplied_through[div] = {w: 0.0 for w in self.waste_types}
                for w, val in alloc_result["allocation"].get(div, {}).items():
                    components_multiplied_through[div][w] = val

            # Defensive invariants -> actionable CustomError instead of bare assert
            # (asserts are stripped under `python -O` and would surface as 500s).
            for d in three:
                if np.abs(targets[d] - sum(components_multiplied_through[d].values())) > 1e-3:
                    raise CustomError(
                        "INVALID_PARAMETERS",
                        f"Could not satisfy the requested {d} fraction with this "
                        f"city's waste composition. Adjust the diversion sliders.",
                    )
                for w in components_multiplied_through[d]:
                    if abs(components_multiplied_through[d][w]) < 1e-9:
                        components_multiplied_through[d][w] = 0
                    if components_multiplied_through[d][w] < 0:
                        raise CustomError(
                            "INVALID_PARAMETERS",
                            f"Could not satisfy the requested diversion mix for "
                            f"'{w}'. Reduce composting, recycling, or anaerobic "
                            f"digestion.",
                        )

        # Incineration burns what the three leave: the same share of every burnable
        # type left, so it gives up food in proportion as composting grows. load_csv_new
        # works out a published city's mix the same way, so its baseline matches.
        left = dst_allocation.left_after(waste_dict, components_multiplied_through)
        if targets["combustion"] > sum(left.values()) + dst_allocation.ACCEPT_TOLERANCE:
            raise CustomError(
                "INVALID_PARAMETERS",
                f"Incineration can be at most {sum(left.values()) * 100:.1f}% of waste "
                f"after the requested compost, anaerobic digestion, and "
                f"recycling, but {targets['combustion'] * 100:.1f}% was "
                f"requested. Reduce incineration or the other diversion sliders.",
            )
        # decision: diversion-eligibility
        # A share within what is left but above its burnable part sends metal and
        # glass to the incinerator: data that counts them, or a site tool's
        # incinerator taking everything it is sent. They don't burn, so it burns all
        # the burnable waste left, and _check_masses_v2 records that as the share.
        most = dst_allocation.max_incineration(waste_dict, components_multiplied_through)
        if targets["combustion"] > most + dst_allocation.ACCEPT_TOLERANCE:
            targets["combustion"] = most
            div_fractions.combustion = most
        burned = dst_allocation.incineration_mix(waste_dict, components_multiplied_through)

        component_fractions = {}
        for div in three:
            if adjusted_diversion_constituents:
                component_fractions[div] = {
                    waste: (mass / targets[div] if targets[div] != 0 else 0)
                    for waste, mass in components_multiplied_through[div].items()
                }
            else:
                component_fractions[div] = getattr(div_component_fractions, div).model_dump()
        component_fractions["combustion"] = {
            waste: burned.get(waste, 0.0) for waste in self.waste_types
        }
        div_component_fractions = DivComponentFractions(**component_fractions)

        divs = self._divs_from_component_fractions(
            div_fractions, div_component_fractions, scenario=scenario
        )
        input_problems = False

        return (
            adjusted_diversion_constituents,
            input_problems,
            divs,
            div_component_fractions,
        )

        # else:

        #     # Here we check and adjust diversion components. We have four things to consider:
        #     # The waste mass/fractions before and after implement year (they only change once),
        #     # And the diversion fractions before and after implement year. Luckily, they change at the same time!
        #     # So, ideally, we would check the first combination during baseline, and then the second during dst.

        #     if advanced_baseline:
        #         div_fractions = parameters.div_fractions.loc[:, implement_year-1]
        #         div_component_fractions = parameters.div_component_fractions.loc[:, implement_year-1]
        #     else:
        #         div_fractions = parameters.div_fractions.loc[:, implement_year+1]
        #         div_component_fractions = parameters.div_component_fractions.loc[:, implement_year+1]

        #     unique_divsets = parameters.divs_df.drop_duplicates()

        #     components_multiplied_through = {}
        #     for div in div_component_fractions.model_dump().keys():
        #         components_multiplied_through[div] = {}
        #         for waste in getattr(div_component_fractions, div).model_dump().keys():
        #             components_multiplied_through[div][waste] = getattr(div_fractions, div) * getattr(getattr(div_component_fractions, div), waste)

        #     components_multiplied_through['combustion'] = pd.DataFrame(components_multiplied_through['combustion'])
        #     unique_divsets = components_multiplied_through['combustion'].drop_duplicates()

        #     div_component_fractions_adjusted = []
        #     divs = []

        #     for i in range(unique_divsets.shape[0]):
        #         divset = unique_divsets.iloc[i,:]
        #         components_multiplied_through_dummy = components_multiplied_through.copy()
        #         components_multiplied_through_dummy['combustion'] = {x: float(divset.at[x]) for x in divset.index}

        #         net = {}
        #         negative_catcher = False
        #         for waste in parameters.waste_fractions.model_dump().keys():
        #             s = sum(components_multiplied_through_dummy[div].get(waste, 0) for div in div_fractions.model_dump().keys())
        #             net[waste] = getattr(parameters.waste_fractions, waste) - s
        #             if net[waste] < -1e-3:
        #                 negative_catcher = True

        #         if not negative_catcher:
        #             #divs = self._divs_from_component_fractions(div_fractions, div_component_fractions, scenario=scenario)
        #             #parameters.divs = divs
        #             parameters.adjusted_diversion_constituents = False
        #             parameters.input_problems = False
        #             return

        #         if sum(getattr(div_fractions, div) for div in div_fractions.model_dump().keys()) > 1:
        #             raise CustomError("INVALID_PARAMETERS", f"Diversions sum to {sum(getattr(div_fractions, div) for div in div_fractions.model_dump().keys())}, but they must sum to 1 or less.")

        #         compostables = sum(getattr(parameters.waste_fractions, waste) for waste in ['food', 'green', 'wood', 'paper_cardboard'])
        #         if div_fractions.compost + div_fractions.anaerobic > compostables:
        #             raise CustomError("INVALID_PARAMETERS", f"Only food, green, wood, and paper/cardboard can be composted or anaerobically digested. Those waste types sum to {compostables}, but input values of compost and anaerobic digestion sum to {div_fractions.compost + div_fractions.anaerobic}.")

        #         for div in div_fractions.model_dump().keys():
        #             fraction = getattr(div_fractions, div)
        #             s = sum(getattr(parameters.waste_fractions, waste) for waste in self.div_components[div])
        #             if s < fraction:
        #                 components = self.div_components[div]
        #                 values = [getattr(parameters.waste_fractions, x) for x in components]
        #                 raise CustomError("INVALID_PARAMETERS", f"{div} too high. {div} applies to {components}, which are {values} of total waste--the sum of these is {sum(values)}, so only that much waste can be {div}, but input value was {fraction}.")

        #         non_combustables = sum(getattr(parameters.waste_fractions, waste) for waste in ['glass', 'metal', 'other'])
        #         if div_fractions.compost + div_fractions.anaerobic + div_fractions.combustion > (1 - non_combustables):
        #             s = div_fractions.compost + div_fractions.anaerobic + div_fractions.combustion
        #             raise CustomError("INVALID_PARAMETERS", f"Glass, metal, and other account for {non_combustables:.3f} of waste, and they can only be recycled. {div_fractions.compost} compost, {div_fractions.anaerobic} anaerobic, and {div_fractions.combustion} incineration were specified, summing to {s}, but only {1 - non_combustables} of waste can be diverted to these diversion types.")

        #         non_combustion = {}
        #         combustion_all = {}
        #         keys_of_interest = ['compost', 'anaerobic', 'recycling']
        #         for waste in parameters.waste_fractions.model_dump().keys():
        #             s = sum(components_multiplied_through_dummy[div].get(waste, 0) for div in keys_of_interest)
        #             non_combustion[waste] = s
        #             combustion_all[waste] = getattr(parameters.waste_fractions, waste) - s

        #         adjust_non_combustion = False
        #         for waste, frac in non_combustion.items():
        #             if frac > getattr(parameters.waste_fractions, waste):
        #                 adjust_non_combustion = True

        #         if adjust_non_combustion:
        #             div_component_fractions_adjusted = DivComponentFractions(**div_component_fractions.model_dump())

        #             dont_add_to = {waste for waste, frac in parameters.waste_fractions.model_dump().items() if frac == 0}
        #             problems = [set(waste for waste, frac in non_combustion.items() if frac > getattr(parameters.waste_fractions, waste))]
        #             dont_add_to.update(problems[0])

        #             while problems:
        #                 probs = problems.pop(0)
        #                 for waste in probs:
        #                     remove = {}
        #                     distribute = {}
        #                     overflow = {}
        #                     can_be_adjusted = []
        #                     div_total = sum(getattr(div_fractions, div) * getattr(getattr(div_component_fractions_adjusted, div), waste) for div in keys_of_interest if waste in getattr(div_component_fractions_adjusted, div).model_dump().keys())
        #                     div_target = getattr(parameters.waste_fractions, waste)
        #                     diff = (div_total - div_target) / div_total

        #                     for div in keys_of_interest:
        #                         if getattr(div_fractions, div) == 0:
        #                             continue
        #                         distribute[div] = {}
        #                         component = getattr(getattr(div_component_fractions_adjusted, div), waste, 0)
        #                         to_be_removed = diff * component

        #                         to_distribute_to = [x for x in self.div_components[div] if x not in dont_add_to]
        #                         to_distribute_to_sum = sum(getattr(getattr(div_component_fractions_adjusted, div), x, 0) for x in to_distribute_to)
        #                         if to_distribute_to_sum == 0:
        #                             overflow[div] = 1
        #                             continue

        #                         for w in to_distribute_to:
        #                             add_amount = to_be_removed * (getattr(getattr(div_component_fractions_adjusted, div), w, 0) / to_distribute_to_sum)
        #                             if w not in distribute[div]:
        #                                 distribute[div][w] = [add_amount]
        #                             else:
        #                                 distribute[div][w].append(add_amount)

        #                         remove[div] = to_be_removed
        #                         can_be_adjusted.append(div)

        #                     for div in overflow:
        #                         component = getattr(getattr(div_component_fractions_adjusted, div), waste, 0)
        #                         to_be_removed = diff * component
        #                         to_distribute_to = [x for x in distribute.keys() if waste in self.div_components[x] and x not in overflow]
        #                         to_distribute_to_sum = sum(getattr(div_fractions, x) for x in to_distribute_to)
        #                         if to_distribute_to_sum == 0:
        #                             raise CustomError("INVALID_PARAMETERS", f"Combination of compost, anaerobic digestion, and recycling is too high")

        #                         for d in to_distribute_to:
        #                             to_be_removed_component = to_be_removed * (getattr(div_fractions, d) / to_distribute_to_sum) / getattr(div_fractions, d)
        #                             to_distribute_to_component = [x for x in getattr(div_component_fractions_adjusted, d).model_dump().keys() if x not in dont_add_to]
        #                             to_distribute_to_sum_component = sum(getattr(getattr(div_component_fractions_adjusted, d), x, 0) for x in to_distribute_to_component)
        #                             if to_distribute_to_sum_component == 0:
        #                                 raise CustomError("INVALID_PARAMETERS", f"Combination of compost, anaerobic digestion, and recycling is too high")

        #                             for w in to_distribute_to_component:
        #                                 add_amount = to_be_removed_component * getattr(getattr(div_component_fractions_adjusted, d), w, 0) / to_distribute_to_sum_component
        #                                 if w in distribute[d]:
        #                                     distribute[d][w].append(add_amount)

        #                             remove[d] += to_be_removed_component

        #                     for div in distribute:
        #                         for w in distribute[div]:
        #                             setattr(getattr(div_component_fractions_adjusted, div), w, getattr(getattr(div_component_fractions_adjusted, div), w) + sum(distribute[div][w]))

        #                     for div in remove:
        #                         setattr(getattr(div_component_fractions_adjusted, div), waste, getattr(getattr(div_component_fractions_adjusted, div), waste) - remove[div])

        #                 new_probs = {waste for waste in parameters.waste_fractions.model_dump().keys() if sum(getattr(div_fractions, div) * getattr(getattr(div_component_fractions_adjusted, div), waste, 0) for div in keys_of_interest) > getattr(parameters.waste_fractions, waste) + 0.001}
        #                 if new_probs:
        #                     problems.append(new_probs)
        #                 dont_add_to.update(new_probs)

        #             components_multiplied_through_dummy = {
        #                 div: {waste: getattr(div_fractions, div) * getattr(getattr(div_component_fractions_adjusted, div), waste) for waste in getattr(div_component_fractions_adjusted, div).model_dump().keys()}
        #                 for div in div_component_fractions_adjusted.model_dump().keys()
        #             }

        #         non_combustion = {}
        #         combustion_all = {}
        #         for waste in parameters.waste_fractions.model_dump().keys():
        #             s = sum(components_multiplied_through_dummy[div].get(waste, 0) for div in keys_of_interest)
        #             non_combustion[waste] = s
        #             combustion_all[waste] = getattr(parameters.waste_fractions, waste) - s

        #         adjust_non_combustion = False
        #         for waste, frac in non_combustion.items():
        #             if frac > (getattr(parameters.waste_fractions, waste) + 1e-5):
        #                 adjust_non_combustion = True
        #                 raise CustomError("INVALID_PARAMETERS", f"Combination of compost, anaerobic digestion, and recycling is too high")

        #         all_divs = sum(getattr(div_fractions, div) for div in div_fractions.model_dump().keys())

        #         assert np.abs(div_fractions.recycling - sum(components_multiplied_through_dummy['recycling'].values())) < 1e-3

        #         remainder = sum(fraction for waste_type, fraction in combustion_all.items() if waste_type in self.div_components['combustion'])
        #         combustion_fraction_of_remainder = div_fractions.combustion / remainder
        #         if combustion_fraction_of_remainder > (1 + 1e-5):
        #             non_combustables = [x for x in parameters.waste_fractions.model_dump().keys() if x not in self.div_components['combustion']]
        #             for waste in non_combustables:
        #                 if getattr(parameters.waste_fractions, waste) == 0:
        #                     continue
        #                 new_val = getattr(parameters.waste_fractions, waste) * all_divs
        #                 components_multiplied_through_dummy['recycling'][waste] = new_val

        #             available_div = sum(v for k, v in components_multiplied_through_dummy['recycling'].items() if k not in non_combustables)
        #             available_div_target = div_fractions.recycling - sum(v for k, v in components_multiplied_through_dummy['recycling'].items() if k in non_combustables)
        #             if available_div_target < 0:
        #                 too_much_frac = (sum(v for k, v in components_multiplied_through_dummy['recycling'].items() if k in non_combustables) - div_fractions.recycling) / sum(v for k, v in components_multiplied_through_dummy['recycling'].items() if k in non_combustables)
        #                 for key, value in components_multiplied_through_dummy['recycling'].items():
        #                     if key in non_combustables:
        #                         components_multiplied_through_dummy['recycling'][key] = value * (1 - too_much_frac)
        #                     else:
        #                         components_multiplied_through_dummy['recycling'][key] = 0
        #                 assert np.abs(div_fractions.recycling - sum(v for v in components_multiplied_through_dummy['recycling'].values())) < 1e-5

        #             else:
        #                 reduce_frac = (available_div - available_div_target) / available_div
        #                 for key, value in components_multiplied_through_dummy['recycling'].items():
        #                     if key not in non_combustables:
        #                         components_multiplied_through_dummy['recycling'][key] = value * (1 - reduce_frac)
        #                 assert np.abs(div_fractions.recycling - sum(v for v in components_multiplied_through_dummy['recycling'].values())) < 1e-5

        #             non_combustion = {}
        #             combustion_all = {}
        #             for waste in parameters.waste_fractions.model_dump().keys():
        #                 s = sum(components_multiplied_through_dummy[div].get(waste, 0) for div in keys_of_interest)
        #                 non_combustion[waste] = s
        #                 combustion_all[waste] = getattr(parameters.waste_fractions, waste) - s

        #             remainder = sum(fraction for waste_type, fraction in combustion_all.items() if waste_type in self.div_components['combustion'])
        #             combustion_fraction_of_remainder = div_fractions.combustion / remainder
        #             assert combustion_fraction_of_remainder < (1 + 1e-5)
        #             if combustion_fraction_of_remainder > 1:
        #                 combustion_fraction_of_remainder = 1

        #         for waste in self.div_components['combustion']:
        #             components_multiplied_through_dummy['combustion'][waste] = combustion_fraction_of_remainder * combustion_all[waste]

        #         for d in div_fractions.model_dump().keys():
        #             assert np.abs(getattr(div_fractions, d) - sum(components_multiplied_through_dummy[d].values())) < 1e-3
        #             for w in components_multiplied_through_dummy[d]:
        #                 if abs(components_multiplied_through_dummy[d][w]) < 1e-5:
        #                     components_multiplied_through_dummy[d][w] = 0
        #                 assert components_multiplied_through_dummy[d][w] >= 0

        #         adjusted_div_component_fractions = {
        #             div: {waste: components_multiplied_through_dummy[div][waste] / getattr(div_fractions, div) if getattr(div_fractions, div) != 0 else 0 for waste in components_multiplied_through_dummy[div]}
        #             for div in components_multiplied_through_dummy
        #         }

        #         adjusted_div_component_fractions = DivComponentFractions(**adjusted_div_component_fractions)

        #         divs_adj = self._divs_from_component_fractions(div_fractions, adjusted_div_component_fractions, scenario=scenario)
        #         divs.append(divs_adj)
        #         div_component_fractions_adjusted.append(adjusted_div_component_fractions)

        #     parameters.div_component_fractions = adjusted_div_component_fractions
        #     parameters.divs = divs
        #     parameters.adjusted_diversion_constituents = True
        #     parameters.input_problems = False

    def _divs_from_component_fractions(
        self,
        div_fractions: DiversionFractions,
        div_component_fractions: DivComponentFractions,
        scenario: int,
        advanced: bool = False,
        year: int = 2000,
    ) -> dict:
        """
        Calculates diverted masses from diversion fractions and component fractions,
        incorporating rejection rates.
        Currently only used as part of _check_masses_v2

        Args:
            div_fractions (DiversionFractions): Fractions of waste diverted to diversion types.
            div_component_fractions (DivComponentFractions): Waste type fractions of each diversion type.

        Returns:
            dict: Dictionary containing the resulting masses of waste components diverted to each diversion type.
        """
        if scenario == 0:
            parameters = self.baseline_parameters
        else:
            parameters = self.scenario_parameters[scenario - 1]

        non_compostable_not_targeted_total = sum(
            [
                self.non_compostable_not_targeted[x]
                * div_component_fractions.model_dump().get("compost", {}).get(x, 0.0)
                for x in self.div_components["compost"]
            ]
        )
        parameters.non_compostable_not_targeted_total = pd.Series(
            non_compostable_not_targeted_total, np.arange(MODEL_START_YEAR, MODEL_END_YEAR + 1)
        )
        if parameters.non_compostable_not_targeted_total.isna().all():
            parameters.non_compostable_not_targeted_total = pd.Series(
                0, index=np.arange(MODEL_START_YEAR, MODEL_END_YEAR + 1)
            )

        # Deal with waste mass that changes at implement_date first.
        waste_mass = parameters.waste_mass
        if isinstance(waste_mass, Variant) and (
            waste_mass["scenario"] != waste_mass["baseline"]
        ):
            compost_masses = {"baseline": {}, "scenario": {}}
            anaerobic_masses = {"baseline": {}, "scenario": {}}
            combustion_masses = {"baseline": {}, "scenario": {}}
            recycling_masses = {"baseline": {}, "scenario": {}}
            for period in ["baseline", "scenario"]:
                for waste in self.waste_types:
                    compost_masses[period][waste] = (
                        waste_mass[period]
                        * getattr(div_fractions, "compost", 0)
                        * getattr(
                            getattr(div_component_fractions, "compost", {}), waste, 0
                        )
                        * (1 - non_compostable_not_targeted_total)
                        * (1 - self.unprocessable.get(waste, 0))
                    )
                    anaerobic_masses[period][waste] = (
                        waste_mass[period]
                        * getattr(div_fractions, "anaerobic", 0)
                        * getattr(
                            getattr(div_component_fractions, "anaerobic", {}), waste, 0
                        )
                    )
                    combustion_masses[period][waste] = (
                        waste_mass[period]
                        * getattr(div_fractions, "combustion", 0)
                        * getattr(
                            getattr(div_component_fractions, "combustion", {}), waste, 0
                        )
                        * (1 - self.combustion_reject_rate)
                    )
                    recycling_masses[period][waste] = (
                        waste_mass[period]
                        * getattr(div_fractions, "recycling", 0)
                        * getattr(
                            getattr(div_component_fractions, "recycling", {}), waste, 0
                        )
                        * self.recycling_reject_rates.get(waste, 0)
                    )

            divs = {}
            divs["baseline"] = DivMasses(
                compost=WasteMasses(**compost_masses["baseline"]),
                anaerobic=WasteMasses(**anaerobic_masses["baseline"]),
                combustion=WasteMasses(**combustion_masses["baseline"]),
                recycling=WasteMasses(**recycling_masses["baseline"]),
            )
            divs["scenario"] = DivMasses(
                compost=WasteMasses(**compost_masses["scenario"]),
                anaerobic=WasteMasses(**anaerobic_masses["scenario"]),
                combustion=WasteMasses(**combustion_masses["scenario"]),
                recycling=WasteMasses(**recycling_masses["scenario"]),
            )

            return divs

        if isinstance(waste_mass, Variant):
            waste_mass = waste_mass["scenario"]
        if isinstance(waste_mass, pd.Series):
            waste_mass = waste_mass.iat[0]

        compost_masses = {}
        anaerobic_masses = {}
        combustion_masses = {}
        recycling_masses = {}

        # if advanced:
        #     waste_mass = waste_mass.at[year]
        #     try:
        #         non_compostable_not_targeted_total = non_compostable_not_targeted_total.at[year]
        #     except:
        #         pass

        for waste in self.waste_types:
            compost_masses[waste] = (
                waste_mass
                * getattr(div_fractions, "compost", 0)
                * getattr(getattr(div_component_fractions, "compost", {}), waste, 0)
                * (1 - non_compostable_not_targeted_total)
                * (1 - self.unprocessable.get(waste, 0))
            )
            anaerobic_masses[waste] = (
                waste_mass
                * getattr(div_fractions, "anaerobic", 0)
                * getattr(getattr(div_component_fractions, "anaerobic", {}), waste, 0)
            )
            combustion_masses[waste] = (
                waste_mass
                * getattr(div_fractions, "combustion", 0)
                * getattr(getattr(div_component_fractions, "combustion", {}), waste, 0)
                * (1 - self.combustion_reject_rate)
            )
            recycling_masses[waste] = (
                waste_mass
                * getattr(div_fractions, "recycling", 0)
                * getattr(getattr(div_component_fractions, "recycling", {}), waste, 0)
                * self.recycling_reject_rates.get(waste, 0)
            )

        divs = DivMasses(
            compost=WasteMasses(**compost_masses),
            anaerobic=WasteMasses(**anaerobic_masses),
            combustion=WasteMasses(**combustion_masses),
            recycling=WasteMasses(**recycling_masses),
        )

        return divs

    @staticmethod
    def calculate_reduction(
        value: float, limit: float, excess: float, total_reducible: float
    ) -> float:
        """
        Calculate the reduction of a diverted waste type based on a given limit.
        This method is used in calculating parameters from UN Habitat data.

        Args:
            value (float): Current value of the waste component.
            limit (float): Minimum allowable value of the waste component.
            excess (float): Diverted waste above limit for that type.
            total_reducible (float): Total reducible waste from all components.

        Returns:
            float: Amount by which the waste component should be reduced.
        """
        reducible = value - limit  # the amount we can reduce this component by
        reduction = min(
            reducible, excess * (reducible / total_reducible)
        )  # proportional reduction
        return reduction

    # def _create_divs_dataframe(self, baseline_divs, scenario_divs):
    #    """
    #    Create a DataFrame that merges baseline and scenario diversion data based on the implementation year.

    #    Args:
    #        baseline_divs (object): Baseline diversion data.
    #        scenario_divs (object): Scenario diversion data.
    #        implement_year (int): The year when the scenario diversions start being implemented.

    #    Returns:
    #        DataFrame: A DataFrame with years as the index and diversion data as the columns.
    #    """

    #    implement_year = self.scenario_parameters[0].implement_year

    #    baseline_data = {year: {waste: getattr(baseline_divs, waste) for waste in baseline_divs.model_dump()} for year in range(1990, implement_year)}
    #    scenario_data = {year: {waste: getattr(scenario_divs, waste) for waste in scenario_divs.model_dump()} for year in range(implement_year, 2051)}

    #    df = pd.concat([pd.DataFrame(baseline_data).T, pd.DataFrame(scenario_data).T])

    #    return df

    # def _create_waste_fractions_dataframe(self, advanced_dst: bool=False) -> pd.DataFrame:
    #    """
    #    Create a DataFrame that merges baseline and scenario waste fractions data based on the implementation year.

    #    Args:
    #        baseline_waste_fractions (object): Baseline waste fractions data.
    #        scenario_waste_fractions (object): Scenario waste fractions data.
    #        implement_year (int): The year when the scenario waste fractions start being implemented.

    #    Returns:
    #        DataFrame: A DataFrame with years as the index and waste fractions data as the columns.
    #    """
    #    # Come back to this, waste fractions should already be dataframe for advanced_dst
    #    if not advanced_dst:
    #        baseline_waste_fractions = self.baseline_parameters.waste_fractions
    #        scenario_waste_fractions = self.scenario_parameters[0].waste_fractions
    #    implement_year = self.scenario_parameters[0].implement_year

    #    baseline_data = {year: {waste: getattr(baseline_waste_fractions, waste) for waste in baseline_waste_fractions.model_dump()} for year in range(1990, implement_year)}
    #    scenario_data = {year: {waste: getattr(scenario_waste_fractions, waste) for waste in scenario_waste_fractions.model_dump()} for year in range(implement_year, 2051)}

    #    df = pd.concat([pd.DataFrame(baseline_data).T, pd.DataFrame(scenario_data).T])

    #    return df

    def _calculate_net_masses(
        self,
        scenario: int = 0,
        advanced_baseline: bool = False,
        advanced_dst: bool = False,
    ) -> None:
        """
        Calculate the net masses of different types of waste after diversion.

        Args:
            scenario (int): The scenario number to use (0 for baseline, or the number of the alternative scenario).
            advanced_baseline (bool): Flag to indicate if advanced baseline calculations are needed.
            advanced_dst (bool): Flag to indicate if advanced diversion scenario calculations are needed.

        Returns:
            None
        """
        if scenario == 0:
            parameters = self.baseline_parameters
        else:
            parameters = self.scenario_parameters.get(scenario - 1)
            if parameters is None:
                raise ValueError(
                    f"Scenario '{scenario}' not found in scenario_parameters."
                )

        divs = parameters.divs
        implement_year = parameters.implement_year

        # if advanced_dst:
        #     # Combine all divs DataFrames
        #     combined_divs = divs.compost.add(divs.anaerobic, fill_value=0)
        #     combined_divs = combined_divs.add(divs.combustion, fill_value=0)
        #     combined_divs = combined_divs.add(divs.recycling, fill_value=0)

        #     # Subtract the combined divs from waste_masses
        #     new_masses_df = parameters.waste_masses.sub(combined_divs, fill_value=0)

        #     # Assign the result to parameters.net_masses
        #     parameters.net_masses = new_masses_df

        #     return

        if advanced_baseline or advanced_dst:
            # Combine all divs DataFrames
            combined_divs = divs.compost.add(divs.anaerobic, fill_value=0)
            combined_divs = combined_divs.add(divs.combustion, fill_value=0)
            combined_divs = combined_divs.add(divs.recycling, fill_value=0)

            # Subtract the combined divs from waste_masses
            if not isinstance(parameters.waste_masses, pd.DataFrame):
                waste_masses = pd.DataFrame(
                    parameters.waste_masses.model_dump(), index=self.years_range
                )
            else:
                waste_masses = parameters.waste_masses
            new_masses_df = waste_masses.sub(combined_divs, fill_value=0)

            # Assign the result to parameters.net_masses, rounding noise set to 0
            parameters.net_masses = _zero_accepted_deficits(
                new_masses_df, waste_masses.sum(axis=1)
            )

            return

        # net_masses = {waste: parameters.waste_masses.model_dump()[waste] - (
        #                 getattr(divs.compost, waste) +
        #                 getattr(divs.anaerobic, waste) +
        #                 getattr(divs.combustion, waste) +
        #                 getattr(divs.recycling, waste)
        #             ) for waste in parameters.waste_fractions.model_dump()}

        # net = WasteMasses(**net_masses)
        if not parameters.waste_masses:
            waste_mass_dict = {}
            for col in self.waste_types:
                fraction = parameters.waste_fractions.at[MODEL_START_YEAR, col]
                waste_mass_dict[col] = parameters.waste_mass.iloc[0] * fraction
            parameters.waste_masses = WasteMasses(**waste_mass_dict)

        try:
            combined_diversions = (
                pd.concat(
                    [divs.compost, divs.anaerobic, divs.combustion, divs.recycling],
                    axis=1,
                )
                .T.groupby(level=0)
                .sum()
                .T
            )
        except:
            diverted = {
                waste: divs.compost.model_dump().get(waste, 0)
                + divs.anaerobic.model_dump().get(waste, 0)
                + divs.combustion.model_dump().get(waste, 0)
                + divs.recycling.model_dump().get(waste, 0)
                for waste in self.waste_types
            }

        try:
            net_masses = parameters.waste_generated_df - combined_diversions
            total = parameters.waste_generated_df.sum(axis=1)
        except:
            masses = parameters.waste_masses.model_dump()
            net = {
                waste: masses[waste] - diverted.get(waste, 0)
                for waste in self.waste_types
            }
            net_masses = pd.Series(net)
            total = sum(masses[waste] for waste in self.waste_types)
        # Rounding noise the mass check accepted is 0, not a deficit.
        parameters.net_masses = _zero_accepted_deficits(net_masses, total)

        # return net

    @staticmethod
    def convert_methane_m3_to_ton_co2e(volume_m3: float) -> float:
        """
        Convert methane volume in m^3 to equivalent tons of CO2e.

        Args:
            volume_m3 (float): Volume of methane in cubic meters.

        Returns:
            float: Equivalent CO2e in tons.
        """
        density_kg_per_m3 = CH4_DENSITY_KG_PER_M3
        mass_kg = volume_m3 * density_kg_per_m3
        mass_ton = mass_kg / 1000
        mass_co2e = mass_ton * GWP100_CH4
        return mass_co2e

    @staticmethod
    def convert_co2e_to_methane_m3(mass_co2e: float) -> float:
        """
        Convert CO2e in tons to equivalent methane volume in m^3.

        Args:
            mass_co2e (float): CO2e in tons.

        Returns:
            float: Equivalent volume of methane in cubic meters.
        """
        density_kg_per_m3 = CH4_DENSITY_KG_PER_M3
        mass_ton = mass_co2e / GWP100_CH4
        mass_kg = mass_ton * 1000
        volume_m3 = mass_kg / density_kg_per_m3
        return volume_m3

    def implement_dst_changes_simple(
        self,
        new_div_fractions: DiversionFractions,
        new_landfill_pct: float,
        new_gas_pct: float,
        implement_year: int,
        scenario: int,
        food_waste_prevention: float = 0,
    ) -> None:
        """
        API endpoint function for implementing CDST changes.

        Args:
            new_div_fractions (DiversionFractions): New diversion fractions.
            new_landfill_pct (float): New landfill percentage.
            new_gas_pct (float): New gas percentage.
            implement_year (int): Year of implementation.
            scenario (int): Scenario number.
            food_waste_prevention (float): Food waste prevention percentage.
        Returns:
            None
        """

        scenario_parameters = copy.deepcopy(self.baseline_parameters)
        self.scenario_parameters[scenario - 1] = scenario_parameters
        scenario_parameters.div_fractions = new_div_fractions

        food_fraction = scenario_parameters.waste_fractions.at[MODEL_START_YEAR, "food"]
        food_waste_prevented = (
            food_waste_prevention * food_fraction * scenario_parameters.waste_mass
        )
        scenario_parameters.waste_mass -= food_waste_prevented
        scenario_parameters.waste_masses.food -= food_waste_prevented * food_fraction
        new_total_waste_fracs = 1 - food_waste_prevention * food_fraction
        if food_waste_prevention > 0:
            for frac in scenario_parameters.waste_fractions.columns:
                old_val = scenario_parameters.waste_fractions.at[MODEL_START_YEAR, frac]
                new_val = old_val / new_total_waste_fracs
                scenario_parameters.waste_fractions.loc[:, frac] = new_val

        # Set new split fractions

        scenario_parameters.split_fractions.dumpsite = 1 - new_landfill_pct
        pct_landfill = 1 - scenario_parameters.split_fractions.dumpsite
        scenario_parameters.split_fractions.landfill_w_capture = (
            new_gas_pct * pct_landfill
        )
        scenario_parameters.split_fractions.landfill_wo_capture = (
            1 - new_gas_pct
        ) * pct_landfill
        scenario_parameters.landfills[0].fraction_of_waste = (
            scenario_parameters.split_fractions.landfill_w_capture
        )
        scenario_parameters.landfills[1].fraction_of_waste = (
            scenario_parameters.split_fractions.landfill_wo_capture
        )
        scenario_parameters.landfills[2].fraction_of_waste = (
            scenario_parameters.split_fractions.dumpsite
        )
        # This lever sets the whole split: what is not landfill goes to the dumpsite,
        # so a controlled dumpsite share would make it sum to more than 1.
        scenario_parameters.split_fractions.controlled_dumpsite = 0.0
        scenario_parameters.landfills[CONTROLLED_DUMPSITE_LANDFILL].fraction_of_waste = 0.0
        for lf in scenario_parameters.landfills:
            lf.scenario = 1
        scenario_parameters.non_zero_landfills = [
            lf for lf in scenario_parameters.landfills if lf.fraction_of_waste > 0
        ]
        scenario_parameters.implement_year = implement_year

        # Recalculate div_component_fractions
        waste_fractions = scenario_parameters.waste_fractions
        waste_fractions = WasteFractions(**waste_fractions.iloc[0].to_dict())

        # Check if any of the div component fractions are all zero. If so, recalculate so they sum to 1.
        try:
            for div in self.div_components.keys():
                div_component_fractions = getattr(
                    scenario_parameters.div_component_fractions, div
                )
                fractions_sum = div_component_fractions.iloc[0, :].sum()
                if fractions_sum == 0:
                    sum_relevant_fractions = scenario_parameters.waste_fractions.loc[
                        2000, list(self.div_components[div])
                    ].sum()
                    for waste in self.waste_types:
                        if waste in self.div_components[div]:
                            div_component_fractions.loc[:, waste] = (
                                scenario_parameters.waste_fractions.at[2000, waste]
                                / sum_relevant_fractions
                            )
                        else:
                            div_component_fractions.loc[:, waste] = (
                                scenario_parameters.waste_fractions.at[2000, waste]
                                / sum_relevant_fractions
                            )

                # Set the div_component_fractions in the scenario_parameters
                setattr(
                    scenario_parameters.div_component_fractions,
                    div,
                    div_component_fractions,
                )
        except:
            pass

        scenario_parameters.div_component_fractions = DivComponentFractions(
            compost=WasteFractions(
                **{
                    waste: scenario_parameters.div_component_fractions.compost.at[
                        2000, waste
                    ]
                    for waste in scenario_parameters.div_component_fractions.compost.columns
                }
            ),
            anaerobic=WasteFractions(
                **{
                    waste: scenario_parameters.div_component_fractions.anaerobic.at[
                        2000, waste
                    ]
                    for waste in scenario_parameters.div_component_fractions.anaerobic.columns
                }
            ),
            combustion=WasteFractions(
                **{
                    waste: scenario_parameters.div_component_fractions.combustion.at[
                        2000, waste
                    ]
                    for waste in scenario_parameters.div_component_fractions.combustion.columns
                }
            ),
            recycling=WasteFractions(
                **{
                    waste: scenario_parameters.div_component_fractions.recycling.at[
                        2000, waste
                    ]
                    for waste in scenario_parameters.div_component_fractions.recycling.columns
                }
            ),
        )
        scenario_parameters.non_compostable_not_targeted_total = sum(
            [
                self.non_compostable_not_targeted[x]
                * getattr(scenario_parameters.div_component_fractions.compost, x)
                for x in self.div_components["compost"]
            ]
        )
        if np.isnan(scenario_parameters.non_compostable_not_targeted_total):
            scenario_parameters.non_compostable_not_targeted_total = 0.0
        self._calculate_diverted_masses(
            scenario=scenario
        )  # This function could be moved to cityparameters class, and then it doesn't need scenario argument

        # scenario_parameters.repopulate_attr_dicts()
        self._check_masses_v2(scenario=scenario)

        if scenario_parameters.input_problems:
            raise CustomError("INVALID_PARAMETERS", "Invalid new value")

        self._calculate_net_masses(scenario=scenario)
        for w in scenario_parameters.net_masses.index:
            mass = scenario_parameters.net_masses.at[w]
            if mass < 0:
                raise CustomError(
                    "INVALID_PARAMETERS",
                    f"Negative mass for {w} in scenario {scenario}: {mass}",
                )

        scenario_parameters.divs_df = DivsDF(
            compost=scenario_parameters.divs_df.compost,
            anaerobic=scenario_parameters.divs_df.anaerobic,
            combustion=scenario_parameters.divs_df.combustion,
            recycling=scenario_parameters.divs_df.recycling,
        )

        # Convert divs to a DivMasses object
        compost_dict = self.baseline_parameters.divs.compost.iloc[0].to_dict()
        anaerobic_dict = self.baseline_parameters.divs.anaerobic.iloc[0].to_dict()
        combustion_dict = self.baseline_parameters.divs.combustion.iloc[0].to_dict()
        recycling_dict = self.baseline_parameters.divs.recycling.iloc[0].to_dict()

        def fill_missing_fields(d: dict) -> dict:
            return {field: d.get(field, 0.0) for field in self.waste_types}

        compost_dict_complete = fill_missing_fields(compost_dict)
        anaerobic_dict_complete = fill_missing_fields(anaerobic_dict)
        combustion_dict_complete = fill_missing_fields(combustion_dict)
        recycling_dict_complete = fill_missing_fields(recycling_dict)

        compost_wm = WasteMasses(**compost_dict_complete)
        anaerobic_wm = WasteMasses(**anaerobic_dict_complete)
        combustion_wm = WasteMasses(**combustion_dict_complete)
        recycling_wm = WasteMasses(**recycling_dict_complete)

        baseline_divs = DivMasses(
            compost=compost_wm,
            anaerobic=anaerobic_wm,
            combustion=combustion_wm,
            recycling=recycling_wm,
        )

        try:
            yr_pop = scenario_parameters.year_of_data_pop["baseline"]
        except:
            yr_pop = scenario_parameters.year_of_data_pop

        scenario_parameters.divs_df = DivsDF.create_simple(
            baseline_divs=baseline_divs,
            scenario_divs=scenario_parameters.divs,
            start_year=MODEL_START_YEAR,
            end_year=MODEL_END_YEAR,
            implement_year=implement_year,
            year_of_data_pop=yr_pop,
            growth_rate_historic=scenario_parameters.growth_rate_historic,
            growth_rate_future=scenario_parameters.growth_rate_future,
        )

        # combine these two loops maybe...though it still does six things, maybe doesn't matter
        scenario_parameters.repopulate_attr_dicts()
        for i, landfill in enumerate(scenario_parameters.landfills):
            # Might be able to do this more efficienctly...i'm looping over the pre implementation years twice sort of
            landfill.waste_mass_df = LandfillWasteMassDF.create(
                scenario_parameters.waste_generated_df,
                scenario_parameters.divs_df,
                landfill.fraction_of_waste,
                self.components,
            ).df
            landfill.waste_mass_df.loc[: (implement_year - 1), :] = (
                self.baseline_parameters.landfills[i].waste_mass_df.loc[
                    : (implement_year - 1), :
                ]
            )
            # print(landfill.waste_mass_df)

        # scenario_parameters.repopulate_attr_dicts() # does this need to come sooner? Does anything in the above functions rely on the attr dicts?
        for landfill in scenario_parameters.landfills:
            landfill.estimate_emissions()
            # print(landfill.emissions)

        self.estimate_diversion_emissions(scenario=scenario)
        self.sum_landfill_emissions(scenario=scenario, simple=True)

    def implement_dst_changes_simple_v1_5(
        self,
        new_div_fractions: DiversionFractions,
        add_gas: bool,
        move_gas: bool,
        new_gas_pct: float,
        existing_gas_pct: float,
        implement_year: int,
        scenario: int,
        food_waste_prevention: float = 0,
    ) -> None:
        """
        API endpoint function for implementing CDST changes.

        Args:
            new_div_fractions (DiversionFractions): New diversion fractions.
            new_landfill_pct (float): New landfill percentage.
            new_gas_pct (float): New gas percentage.
            implement_year (int): Year of implementation.
            scenario (int): Scenario number.
            food_waste_prevention (float): Food waste prevention percentage.
        Returns:
            None
        """

        scenario_parameters = copy.deepcopy(self.baseline_parameters)
        self.scenario_parameters[scenario - 1] = scenario_parameters
        scenario_parameters.div_fractions = new_div_fractions
        waste_fractions_sum = scenario_parameters.waste_fractions.sum(axis=1).iat[0]
        food_fraction = scenario_parameters.waste_fractions["food"].iat[0]
        # decision: food-waste-prevention
        food_waste_prevented = (
            food_waste_prevention * food_fraction * scenario_parameters.waste_mass
        ).iat[0]
        scenario_parameters.waste_mass -= food_waste_prevented
        scenario_parameters.waste_masses.food -= food_waste_prevented
        # Food prevention removes food mass and shrinks the total; every other
        # type's mass is unchanged. Rescale ALL fractions by the same
        # total-reduction factor (the factor waste_mass was just reduced by,
        # above) so the invariant waste_fractions[w] * waste_mass == waste_masses[w]
        # stays true. The previous non-food-only rescale (old_nonfood/new_nonfood)
        # over-inflated non-food shares, so the allocator believed more
        # metal/glass/other existed than the unchanged masses actually hold ->
        # spurious "Negative mass for <type>".
        total_scale = 1 - food_waste_prevention * food_fraction  # reduced_total / original_total
        if food_waste_prevention > 0:
            for frac in scenario_parameters.waste_fractions.columns:
                if frac == "food":
                    scenario_parameters.waste_fractions.loc[:, "food"] = (
                        food_fraction * (1 - food_waste_prevention) / total_scale
                    )
                    continue
                old_val = scenario_parameters.waste_fractions[frac].iat[0]
                scenario_parameters.waste_fractions.loc[:, frac] = old_val / total_scale

        if np.abs(scenario_parameters.waste_fractions.sum(axis=1).iat[0] - 1) > 1e-2:
            raise CustomError(
                "INVALID_PARAMETERS",
                f"Invalid waste fractions: {scenario_parameters.waste_fractions}",
            )

        # Set new split fractions

        # scenario_parameters.split_fractions.dumpsite = 1 - new_landfill_pct
        # pct_landfill = 1 - scenario_parameters.split_fractions.dumpsite
        # scenario_parameters.split_fractions.landfill_w_capture = new_gas_pct * pct_landfill
        # scenario_parameters.split_fractions.landfill_wo_capture = (1 - new_gas_pct) * pct_landfill
        # scenario_parameters.landfills[0].fraction_of_waste = scenario_parameters.split_fractions.landfill_w_capture
        # scenario_parameters.landfills[1].fraction_of_waste = scenario_parameters.split_fractions.landfill_wo_capture
        # scenario_parameters.landfills[2].fraction_of_waste = scenario_parameters.split_fractions.dumpsite
        # for lf in scenario_parameters.landfills:
        #    lf.scenario = 1
        # scenario_parameters.non_zero_landfills = [lf for lf in scenario_parameters.landfills if lf.fraction_of_waste > 0]
        # scenario_parameters.implement_year = implement_year

        if not scenario_parameters.sites_method:
            skip_ox = False
            if add_gas:
                scenario_parameters.landfills[0].gas_capture_efficiency = pd.Series(
                    gas_capture.GAS_CAPTURE_EFFICIENCY["landfill"], index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
                )
                scenario_parameters.landfills[0].oxidation_factor = pd.Series(
                    oxidation.OX_WITH_CAPTURE["landfill"], index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
                )
                scenario_parameters.landfills[0].mcf = pd.Series(
                    mcf_defaults.MCF_MANAGED_ANAEROBIC, index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
                )

                scenario_parameters.landfills[1].gas_capture_efficiency = pd.Series(
                    gas_capture.GAS_CAPTURE_EFFICIENCY["landfill"], index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
                )
                scenario_parameters.landfills[1].gas_capture_efficiency.loc[
                    :implement_year
                ] = 0.0
                scenario_parameters.landfills[1].oxidation_factor = pd.Series(
                    oxidation.OX_WITH_CAPTURE["landfill"], index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
                )
                scenario_parameters.landfills[1].oxidation_factor.loc[
                    :implement_year
                ] = oxidation.OX_NO_CAPTURE["landfill"]
                scenario_parameters.landfills[1].mcf = pd.Series(
                    mcf_defaults.MCF_MANAGED_ANAEROBIC, index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
                )
                # Here we convert the dumpsite to a controlled dumpsite w gas capture
                scenario_parameters.landfills[2].gas_capture_efficiency = pd.Series(
                    gas_capture.CONVERTED_DUMP_CAPTURE_EFFICIENCY, index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
                )
                scenario_parameters.landfills[2].gas_capture_efficiency.loc[
                    :implement_year
                ] = 0.0
                scenario_parameters.landfills[2].oxidation_factor = pd.Series(
                    oxidation.OX_WITH_CAPTURE["controlled_dumpsite"], index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1)
                )
                scenario_parameters.landfills[2].oxidation_factor.loc[
                    :implement_year
                ] = oxidation.OX_NO_CAPTURE["dumpsite"]
                # Converting the dumpsite to a controlled dumpsite leaves MCF
                # unchanged: at the same depth both dump types take the same MCF
                # (see SWEET_python.mcf). The conversion's benefit here comes from
                # the gas capture and oxidation set just above.
                scenario_parameters.landfills[2].mcf = pd.Series(
                    mcf_defaults.mcf_for_site(
                        mcf_defaults.CONTROLLED_DUMPSITE_TYPE, scenario_parameters.dump_depth
                    ),
                    index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1),
                )
                # The controlled dumpsite gets gas capture and stays a controlled
                # dumpsite: a controlled dump's capture with a system (45%) and its
                # oxidation with one, from the year after implementation. Its MCF
                # is unchanged.
                controlled_dumpsite = scenario_parameters.landfills[CONTROLLED_DUMPSITE_LANDFILL]
                controlled_dumpsite.gas_capture_efficiency = pd.Series(
                    gas_capture.GAS_CAPTURE_EFFICIENCY["controlled_dumpsite"],
                    index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1),
                )
                controlled_dumpsite.gas_capture_efficiency.loc[:implement_year] = 0.0
                controlled_dumpsite.oxidation_factor = pd.Series(
                    oxidation.OX_WITH_CAPTURE["controlled_dumpsite"],
                    index=range(MODEL_START_YEAR, MODEL_END_YEAR + 1),
                )
                controlled_dumpsite.oxidation_factor.loc[:implement_year] = (
                    oxidation.OX_NO_CAPTURE["controlled_dumpsite"]
                )
                # Keep these oxidation factors: Landfill.estimate_emissions would
                # reset them from gas_capture, which is still False for the three
                # converted sites, to 0.1, 0 and 0.05.
                skip_ox = True

            if move_gas:
                scenario_parameters.split_fractions = _move_to_existing_gas_capture(
                    scenario_parameters.split_fractions, existing_gas_pct
                )
                # Each landfill's waste comes from its own fraction_of_waste
                # (LandfillWasteMassDF.create below), not from split_fractions.
                split = scenario_parameters.split_fractions
                scenario_parameters.landfills[0].fraction_of_waste = (
                    split.landfill_w_capture
                )
                scenario_parameters.landfills[1].fraction_of_waste = (
                    split.landfill_wo_capture
                )
                scenario_parameters.landfills[2].fraction_of_waste = split.dumpsite
                scenario_parameters.landfills[
                    CONTROLLED_DUMPSITE_LANDFILL
                ].fraction_of_waste = split.controlled_dumpsite

            if new_gas_pct > 0:
                # Appended after the controlled dumpsite, so it is not landfills[3].
                new_w_capture = copy.deepcopy(scenario_parameters.landfills[0])
                scenario_parameters.landfills.append(new_w_capture)
                scenario_parameters.split_fractions.new_w_capture = new_gas_pct
                scenario_parameters.split_fractions.landfill_w_capture *= (
                    1 - new_gas_pct
                )
                scenario_parameters.split_fractions.landfill_wo_capture *= (
                    1 - new_gas_pct
                )
                scenario_parameters.split_fractions.dumpsite *= 1 - new_gas_pct
                scenario_parameters.split_fractions.controlled_dumpsite *= 1 - new_gas_pct
                total = sum(scenario_parameters.split_fractions.model_dump().values())
                if abs(total - 1.0) > 1e-3:
                    raise CustomError(
                        "INVALID_PARAMETERS",
                        f"Invalid split fractions: {scenario_parameters.split_fractions}",
                    )
                scenario_parameters.landfills[0].fraction_of_waste = (
                    scenario_parameters.split_fractions.landfill_w_capture
                )
                scenario_parameters.landfills[1].fraction_of_waste = (
                    scenario_parameters.split_fractions.landfill_wo_capture
                )
                scenario_parameters.landfills[2].fraction_of_waste = (
                    scenario_parameters.split_fractions.dumpsite
                )
                scenario_parameters.landfills[
                    CONTROLLED_DUMPSITE_LANDFILL
                ].fraction_of_waste = scenario_parameters.split_fractions.controlled_dumpsite
                new_w_capture.fraction_of_waste = (
                    scenario_parameters.split_fractions.new_w_capture
                )

            for lf in scenario_parameters.landfills:
                lf.scenario = 1

        else:
            skip_ox = True
            if add_gas:
                for lf in scenario_parameters.landfills:
                    if lf.site_type == "Sanitary Landfill":
                        lf.gas_capture_efficiency.loc[implement_year:] = (
                            gas_capture.GAS_CAPTURE_EFFICIENCY["landfill"]
                        )
                        lf.oxidation_factor.loc[implement_year:] = (
                            oxidation.OX_WITH_CAPTURE["landfill"]
                        )
                        lf.mcf.loc[implement_year:] = mcf_defaults.MCF_MANAGED_ANAEROBIC

            if move_gas:
                # 1) grab the 2024 fractions and gas-flags as numpy arrays
                fracs24 = np.array(
                    [
                        lf.fraction_of_waste_vector.at[2024]
                        for lf in self.baseline_parameters.landfills
                    ]
                )
                is_gas = np.array(
                    [
                        lf.gas_capture_efficiency.at[2024] > 0
                        for lf in self.baseline_parameters.landfills
                    ]
                )

                # 2) compute the total baseline shares for gas vs no-gas
                sum_gas = fracs24[is_gas].sum()
                sum_nogas = fracs24[~is_gas].sum()

                if sum_gas == 0:
                    raise CustomError(
                        f"Invalid gas capture percentage: {existing_gas_pct}"
                    )

                if sum_nogas != 0:
                    # 3) build the two scale-factors
                    r_g = existing_gas_pct / sum_gas
                    r_ng = (1 - existing_gas_pct) / sum_nogas

                    # 4) apply them
                    ratios = np.where(is_gas, r_g, r_ng)
                    for lf, scale in zip(scenario_parameters.landfills, ratios):
                        lf.fraction_of_waste_vector.loc[implement_year:] *= scale

            if new_gas_pct > 0:
                current_gas_pct = 0
                gascap_lfs = []
                nogas_lfs = []
                for i, lf in enumerate(scenario_parameters.landfills):
                    if isinstance(lf.gas_capture_efficiency, pd.Series):
                        existing_gascap = lf.gas_capture_efficiency.at[2024]
                    else:
                        existing_gascap = lf.gas_capture_efficiency
                    if lf.gas_capture_efficiency > 0:
                        current_gas_pct += lf.fraction_of_waste_vector.at[2024]
                        gascap_lfs.append(i)
                    else:
                        nogas_lfs.append(i)

                new_nongas_pct = 1 - new_gas_pct
                for i in nogas_lfs:
                    scenario_parameters.landfills[i].fraction_of_waste_vector.loc[
                        implement_year:
                    ] *= new_nongas_pct

                fraction_of_waste_vector = pd.Series(0.0, index=self.years_range)
                fraction_of_waste_vector.loc[implement_year:] = new_gas_pct
                new_landfill = Landfill(
                    open_date=implement_year,
                    close_date=MODEL_END_YEAR,
                    site_type="Sanitary Landfill",
                    mcf=pd.Series(
                        mcf_defaults.MCF_MANAGED_ANAEROBIC,
                        index=range(implement_year, MODEL_END_YEAR + 1),
                    ),
                    city_params_dict=scenario_parameters.landfills[i].city_params_dict,
                    city_instance_attrs=scenario_parameters.landfills[
                        i
                    ].city_instance_attrs,
                    landfill_index=i + 1,
                    # fraction_of_waste=new_landfill_fracs[i],
                    gas_capture=True,
                    scenario=0,
                    new_baseline=False,
                    gas_capture_efficiency=pd.Series(
                        gas_capture.GAS_CAPTURE_EFFICIENCY["landfill"],
                        index=range(implement_year, MODEL_END_YEAR + 1),
                    ),
                    # flaring=pd.Series(flaring, index=year_range),
                    # leachate_circulate=leachate_circulate[i],
                    fraction_of_waste_vector=fraction_of_waste_vector,
                    advanced=True,
                    latlon=lf.latlon,
                    ks=scenario_parameters.ks,
                    oxidation_factor=pd.Series(
                        oxidation.OX_WITH_CAPTURE["landfill"],
                        index=range(implement_year, MODEL_END_YEAR + 1),
                    ),
                    rmi_id=999999999,
                )
                scenario_parameters.landfills.append(new_landfill)

        # Recalculate div_component_fractions
        waste_fractions = scenario_parameters.waste_fractions
        waste_fractions = WasteFractions(**waste_fractions.iloc[0].to_dict())

        # Check if any of the div component fractions are all zero. If so, recalculate so they sum to 1.

        for div in self.div_components.keys():
            div_component_fractions = getattr(
                scenario_parameters.div_component_fractions, div
            )
            fractions_sum = div_component_fractions.iloc[0, :].sum()
            if fractions_sum == 0:
                sum_relevant_fractions = scenario_parameters.waste_fractions.loc[
                    2000, list(self.div_components[div])
                ].sum()
                for waste in self.waste_types:
                    if waste in self.div_components[div]:
                        div_component_fractions.loc[:, waste] = (
                            scenario_parameters.waste_fractions.at[2000, waste]
                            / sum_relevant_fractions
                        )
                    else:
                        # A type the diversion can't take gets none of it.
                        div_component_fractions.loc[:, waste] = 0.0

                # Set the div_component_fractions in the scenario_parameters
                setattr(
                    scenario_parameters.div_component_fractions,
                    div,
                    div_component_fractions,
                )

        scenario_parameters.div_component_fractions = DivComponentFractions(
            compost=WasteFractions(
                **{
                    waste: scenario_parameters.div_component_fractions.compost.at[
                        2000, waste
                    ]
                    for waste in scenario_parameters.div_component_fractions.compost.columns
                }
            ),
            anaerobic=WasteFractions(
                **{
                    waste: scenario_parameters.div_component_fractions.anaerobic.at[
                        2000, waste
                    ]
                    for waste in scenario_parameters.div_component_fractions.anaerobic.columns
                }
            ),
            combustion=WasteFractions(
                **{
                    waste: scenario_parameters.div_component_fractions.combustion.at[
                        2000, waste
                    ]
                    for waste in scenario_parameters.div_component_fractions.combustion.columns
                }
            ),
            recycling=WasteFractions(
                **{
                    waste: scenario_parameters.div_component_fractions.recycling.at[
                        2000, waste
                    ]
                    for waste in scenario_parameters.div_component_fractions.recycling.columns
                }
            ),
        )
        scenario_parameters.non_compostable_not_targeted_total = sum(
            [
                self.non_compostable_not_targeted[x]
                * getattr(scenario_parameters.div_component_fractions.compost, x)
                for x in self.div_components["compost"]
            ]
        )
        if isinstance(scenario_parameters.sites_method, pd.Series):
            if scenario_parameters.non_compostable_not_targeted_total.isna().sum() > 0:
                scenario_parameters.non_compostable_not_targeted_total.loc[:] = 0.0
        else:
            if np.isnan(scenario_parameters.non_compostable_not_targeted_total):
                scenario_parameters.non_compostable_not_targeted_total = 0.0

        self._calculate_diverted_masses(
            scenario=scenario
        )  # This function could be moved to cityparameters class, and then it doesn't need scenario argument

        # scenario_parameters.repopulate_attr_dicts()
        self._check_masses_v2(scenario=scenario)

        if scenario_parameters.input_problems:
            raise CustomError("INVALID_PARAMETERS", "Invalid new value")

        self._calculate_net_masses(scenario=scenario)
        for w in scenario_parameters.net_masses.index:
            mass = scenario_parameters.net_masses.at[w]
            if mass < 0:
                raise CustomError(
                    "INVALID_PARAMETERS",
                    f"Negative mass for {w} in scenario {scenario}: {mass}",
                )

        try:
            yr_pop = scenario_parameters.year_of_data_pop["baseline"]
        except:
            yr_pop = scenario_parameters.year_of_data_pop

        compost_dict = self.baseline_parameters.divs.compost.loc[yr_pop, :].to_dict()
        anaerobic_dict = self.baseline_parameters.divs.anaerobic.loc[
            yr_pop, :
        ].to_dict()
        combustion_dict = self.baseline_parameters.divs.combustion.loc[
            yr_pop, :
        ].to_dict()
        recycling_dict = self.baseline_parameters.divs.recycling.loc[
            yr_pop, :
        ].to_dict()

        def fill_missing_fields(d: dict) -> dict:
            return {field: d.get(field, 0.0) for field in self.waste_types}

        compost_dict_complete = fill_missing_fields(compost_dict)
        anaerobic_dict_complete = fill_missing_fields(anaerobic_dict)
        combustion_dict_complete = fill_missing_fields(combustion_dict)
        recycling_dict_complete = fill_missing_fields(recycling_dict)

        baseline_divs = DivMasses(
            compost=WasteMasses(**compost_dict_complete),
            anaerobic=WasteMasses(**anaerobic_dict_complete),
            combustion=WasteMasses(**combustion_dict_complete),
            recycling=WasteMasses(**recycling_dict_complete),
            waste_change_flag=False,
        )

        scenario_parameters.divs_df = DivsDF.create_simple(
            baseline_divs=baseline_divs,
            scenario_divs=scenario_parameters.divs,
            start_year=MODEL_START_YEAR,
            end_year=MODEL_END_YEAR,
            implement_year=implement_year,
            year_of_data_pop=yr_pop,
            growth_rate_historic=scenario_parameters.growth_rate_historic,
            growth_rate_future=scenario_parameters.growth_rate_future,
            population_series=scenario_parameters.population_series,
        )

        pos = self.years_range.index(implement_year)
        waste_masses_df = pd.concat(
            [
                pd.DataFrame(
                    self.baseline_parameters.waste_masses.model_dump(),
                    index=self.years_range[:pos],
                ),
                pd.DataFrame(
                    scenario_parameters.waste_masses.model_dump(),
                    index=self.years_range[pos:],
                ),
            ]
        )

        scenario_parameters.waste_generated_df = WasteGeneratedDF.create(
            waste_masses_df,
            MODEL_START_YEAR,
            MODEL_END_YEAR,
            scenario_parameters.year_of_data_pop,
            scenario_parameters.growth_rate_historic,
            scenario_parameters.growth_rate_future,
            population_series=scenario_parameters.population_series,
        )

        scenario_parameters.repopulate_attr_dicts()
        if scenario_parameters.sites_method:
            for i, landfill in enumerate(scenario_parameters.landfills):
                landfill.waste_mass_df = LandfillWasteMassDF.create_advanced(
                    waste_generated_df=scenario_parameters.waste_generated_df.df,
                    divs_df=scenario_parameters.divs_df,
                    fraction_of_waste_series=landfill.fraction_of_waste_vector,
                ).df
        else:
            for i, landfill in enumerate(scenario_parameters.landfills):
                landfill.waste_mass_df = LandfillWasteMassDF.create(
                    scenario_parameters.waste_generated_df.df,
                    scenario_parameters.divs_df,
                    landfill.fraction_of_waste,
                    self.components,
                ).df
                # A landfill the baseline does not have (the new one with gas
                # capture) opens at implementation, so takes no waste before it.
                if i >= len(self.baseline_parameters.landfills):
                    landfill.waste_mass_df.loc[: (implement_year - 1), :] *= 0.0
                else:
                    landfill.waste_mass_df.loc[: (implement_year - 1), :] = (
                        self.baseline_parameters.landfills[i].waste_mass_df.loc[
                            : (implement_year - 1), :
                        ]
                    )

        # scenario_parameters.repopulate_attr_dicts() # does this need to come sooner? Does anything in the above functions rely on the attr dicts?
        # skip_ox comes from the branch above, so the oxidation it set is kept.
        for landfill in scenario_parameters.landfills:
            landfill.estimate_emissions(skip_ox=skip_ox)
            # print(landfill.emissions)

        self.estimate_diversion_emissions(scenario=scenario)
        self.sum_landfill_emissions(scenario=scenario, simple=True)

    def implement_dst_changes_advanced(
        self,
        population: float,
        precipitation: float,
        new_waste_mass: Dict,
        new_waste_fractions: Dict,
        new_div_fractions: Dict,
        new_landfill_types: Dict,
        new_landfill_open_close_dates: Dict,
        implement_year: float,
        scenario: int,
        # new_baseline: int,
        landfill_split_timeline: Dict,
        new_gas_efficiency: Dict,  # 0 means no gas capture, blank means figure out the efficiency for me
        new_landfill_fracs: Dict = None,
        new_landfill_flaring: Dict = None,
        new_landfill_cover: Dict = None,
        leachate_circulate: Dict = None,
        new_landfill_latlons: Dict = None,
        new_landfill_areas: Dict = None,
        new_covertypes: Dict = None,
        new_coverthicknesses: Dict = None,
        waste_burning: Dict = None,
        fancy_ox: Dict = {"baseline": False, "scenario": False},
        new_waste_mass_per_capita: bool = False,
        depths: Dict = None,
        k_values: Dict = None,
        waste_mass_year: int = None,
        ks_overrides: Dict = None,
        biocover: Dict = {"baseline": 0.0, "scenario": 0.0},
        oxidation_override: Dict = None,
    ) -> None:
        """
        API endpoint function for implementing advanced diversion scenario changes.
        Args:
            Lots
        Returns:
            None
        """

        scenario_parameters = copy.deepcopy(self.baseline_parameters)
        self.scenario_parameters[scenario - 1] = scenario_parameters
        scenario_parameters.div_fractions = new_div_fractions
        scenario_parameters.waste_fractions = new_waste_fractions
        scenario_parameters._singapore_k(
            implement_year=implement_year, advanced_dst=True
        )
        scenario_parameters.implement_year = implement_year

        pd.set_option("display.max_rows", None)

        if new_waste_mass:
            pass
        elif new_waste_mass_per_capita:
            new_waste_mass = {}
            new_waste_mass["baseline"] = new_waste_mass_per_capita * population
            new_waste_mass["scenario"] = new_waste_mass_per_capita * population
        else:
            new_waste_mass = {}
            new_waste_mass["baseline"] = scenario_parameters.waste_mass.iat[0]
            new_waste_mass["scenario"] = scenario_parameters.waste_mass.iat[0]
        scenario_parameters.waste_mass = new_waste_mass

        years = pd.Index(range(MODEL_START_YEAR, MODEL_END_YEAR + 1))
        waste_mass_series = pd.Series(index=years)
        waste_mass_series.loc[: waste_mass_year - 1] = new_waste_mass["baseline"]
        waste_mass_series.loc[waste_mass_year:] = new_waste_mass["scenario"]

        # Adjust for waste burning
        waste_burned = {}
        wb = None
        if waste_burning["baseline"] > 0:
            waste_burned["baseline"] = waste_burning["baseline"] * waste_mass_series
            waste_mass_series.loc[: waste_mass_year - 1] -= waste_burned[
                "baseline"
            ].loc[: waste_mass_year - 1]

            # Adjust the waste burning for growth rates to get real time series
            t = (
                waste_mass_series.index.values
                - scenario_parameters.year_of_data_pop["baseline"]
            )

            # Create growth rate array, using growth_rate_historic for years before year_of_data_pop and growth_rate_future after
            growth_rate = np.where(
                waste_mass_series.index.values
                < scenario_parameters.year_of_data_pop["baseline"],
                scenario_parameters.growth_rate_historic,
                scenario_parameters.growth_rate_future,
            )
            growth_factors = growth_rate**t

            # Apply growth factors
            waste_burned["baseline"] = waste_burned["baseline"].multiply(
                growth_factors, axis=0
            )
            wb = waste_burned["baseline"]

        if waste_burning["scenario"] > 0:
            waste_burned["scenario"] = waste_burning["scenario"] * waste_mass_series
            waste_mass_series.loc[waste_mass_year:] -= waste_burned["scenario"].loc[
                waste_mass_year:
            ]

            # Adjust the waste burning for growth rates to get real time series
            t = (
                waste_mass_series.index.values
                - scenario_parameters.year_of_data_pop["scenario"]
            )

            # Create growth rate array, using growth_rate_historic for years before year_of_data_pop and growth_rate_future after
            growth_rate = np.where(
                waste_mass_series.index.values
                < scenario_parameters.year_of_data_pop["scenario"],
                scenario_parameters.growth_rate_historic,
                scenario_parameters.growth_rate_future,
            )
            growth_factors = growth_rate**t

            # Apply growth factors
            waste_burned["scenario"] = waste_burned["scenario"].multiply(
                growth_factors, axis=0
            )
            if wb is not None:
                wb.loc[implement_year:] = waste_burned["scenario"].loc[implement_year:]
            else:
                wb = waste_burned["scenario"]
                wb.loc[: implement_year - 1] = 0

        if wb is None:
            wb = pd.Series(0, index=years)

        waste_burned = wb

        # New waste masses
        # waste_masses = {}
        # waste_masses['baseline'] = {waste: frac * new_waste_mass['baseline'] for waste, frac in new_waste_fractions['baseline'].model_dump().items()}
        # waste_masses['scenario'] = {waste: frac * new_waste_mass['scenario'] for waste, frac in new_waste_fractions['scenario'].model_dump().items()}
        # scenario_parameters.waste_masses['baseline'] = WasteMasses(**waste_masses['baseline'])
        # scenario_parameters.waste_masses['scenario'] = WasteMasses(**waste_masses['scenario'])

        # Create an empty DataFrame for waste masses by waste type
        waste_masses_df = pd.DataFrame(
            index=years, columns=new_waste_fractions["baseline"].model_dump().keys()
        )

        # Fill the DataFrame with the calculated waste masses
        for waste in waste_masses_df.columns:
            baseline_frac = new_waste_fractions["baseline"].model_dump()[waste]
            scenario_frac = new_waste_fractions["scenario"].model_dump()[waste]

            waste_masses_df.loc[: waste_mass_year - 1, waste] = (
                baseline_frac * waste_mass_series.loc[: waste_mass_year - 1]
            )
            waste_masses_df.loc[waste_mass_year:, waste] = (
                scenario_frac * waste_mass_series.loc[waste_mass_year:]
            )

        # Assign the DataFrame to scenario_parameters
        scenario_parameters.waste_masses = waste_masses_df

        # Update waste generated
        scenario_parameters.waste_generated_df = WasteGeneratedDF.create_advanced(
            waste_masses_df=waste_masses_df,
            start_year=MODEL_START_YEAR,
            end_year=MODEL_END_YEAR,
            year_of_data_pop=scenario_parameters.year_of_data_pop["baseline"],
            growth_rate_historic=scenario_parameters.growth_rate_historic,
            growth_rate_future=scenario_parameters.growth_rate_future,
            implement_year=waste_mass_year,
        ).df

        # Create a DataFrame for fraction_waste_timeline
        fraction_df = pd.DataFrame(landfill_split_timeline).transpose()
        fraction_df.columns = [f"Landfill_{i}" for i in range(fraction_df.shape[1])]
        fraction_df.index.name = "Year"

        # Set up new landfills
        city_params_dict = self.update_cityparams_dict(scenario_parameters)
        # MCF by landfill type index; see SWEET_python.mcf. A depth of None
        # means the DST caller had no answer, and keeps the uncategorised value.
        gas_capture_efficiencies = {}
        gas_capture_efficiencies["ameliorated"] = list(
            gas_capture.REMEDIATED_CAPTURE_EFFICIENCY_BY_TYPE
        )
        gas_capture_efficiencies["not_ameliorated"] = list(
            gas_capture.GAS_CAPTURE_EFFICIENCY_BY_TYPE
        )
        self.ox_options = oxidation.ox_options()
        landfill_types = ["landfill", "controlled_dumpsite", "dumpsite"]
        scenario_parameters.landfills = []
        for i, lf_type in enumerate(new_landfill_types["scenario"]):
            # Make the MCF, oxidation, and efficiency vectors
            years = pd.Index(range(MODEL_START_YEAR, MODEL_END_YEAR + 1))
            mcf = {}
            ox_value = {}
            gas_eff = {}

            # Get MCF
            old_lf_type = new_landfill_types["baseline"][i]
            mcf["baseline"] = mcf_defaults.mcf_for_site(
                old_lf_type, depths["baseline"][i]
            )
            mcf["scenario"] = mcf_defaults.mcf_for_site(lf_type, depths["scenario"][i])

            # Handle baseline first
            if i >= len(new_gas_efficiency["baseline"]):
                ox_value["baseline"] = 0.0
                gas_eff["baseline"] = 0
            elif new_gas_efficiency["baseline"][i] == 0.0:
                ox_value["baseline"] = self.ox_options["ox_nocap"][
                    landfill_types[old_lf_type]
                ]
                gas_eff["baseline"] = 0
            # If there is gas capture, use the number or figure it out
            elif new_gas_efficiency["baseline"][i] > 0.0:
                ox_value["baseline"] = self.ox_options["ox_cap"][
                    landfill_types[old_lf_type]
                ]
                gas_eff["baseline"] = (
                    new_gas_efficiency["baseline"][i]
                    if new_gas_efficiency["baseline"][i] is not None
                    else gas_capture_efficiencies["not_ameliorated"][old_lf_type]
                )
            else:
                print("invalid gas efficiency value")

            # For scenario, handle no gas capture first
            if new_gas_efficiency["scenario"][i] == 0:
                ox_value["scenario"] = self.ox_options["ox_nocap"][
                    landfill_types[lf_type]
                ]
                gas_eff["scenario"] = 0
            # If there is gas capture, use the number or figure it out
            elif new_gas_efficiency["scenario"][i] > 0.0:
                if (
                    new_landfill_types["scenario"][i]
                    < new_landfill_types["baseline"][i]
                ):
                    ameliorated = True
                    if lf_type == 0:
                        ox_value["scenario"] = oxidation.OX_REMEDIATED_TO_LANDFILL
                    else:
                        ox_value["scenario"] = self.ox_options["ox_cap"][
                            landfill_types[lf_type]
                        ]
                    gas_eff["scenario"] = (
                        new_gas_efficiency["baseline"][i]
                        if new_gas_efficiency["baseline"][i] is not None
                        else gas_capture_efficiencies["ameliorated"][lf_type]
                    )
                else:
                    ameliorated = False
                    ox_value["scenario"] = self.ox_options["ox_cap"][
                        landfill_types[lf_type]
                    ]
                    gas_eff["scenario"] = (
                        new_gas_efficiency["baseline"][i]
                        if new_gas_efficiency["baseline"][i] is not None
                        else gas_capture_efficiencies["not_ameliorated"][lf_type]
                    )
            else:
                print("invalid gas efficiency value")

            if i >= len(new_gas_efficiency["baseline"]):
                pass
            elif new_gas_efficiency["baseline"][i] is not None:
                gas_eff["baseline"] = new_gas_efficiency["baseline"][i]
            if new_gas_efficiency["scenario"][i] is not None:
                gas_eff["scenario"] = new_gas_efficiency["scenario"][i]

            # Create pandas Series for each: mcf, ox_value, and gas_eff
            mcf_series = pd.Series(index=years)
            ox_value_series = pd.Series(index=years)
            gas_eff_series = pd.Series(index=years)

            # Assign baseline values before implement_year and scenario values after
            mcf_series.loc[years < implement_year] = mcf["baseline"]
            mcf_series.loc[years >= implement_year] = mcf["scenario"]

            if biocover["baseline"] > 0:
                ox_value["baseline"] = biocover["baseline"]
            if biocover["scenario"] > 0:
                ox_value["scenario"] = biocover["scenario"]
            ox_value_series.loc[years < implement_year] = ox_value["baseline"]
            ox_value_series.loc[years >= implement_year] = ox_value["scenario"]

            gas_eff_series.loc[years < implement_year] = gas_eff["baseline"]
            gas_eff_series.loc[years >= implement_year] = gas_eff["scenario"]

            doing_fancy_ox = fancy_ox

            if ks_overrides is not None:
                ks_series = pd.Series(
                    [ks_overrides["baseline"]] * len(years), index=years
                )
                ks_series.loc[implement_year:] = ks_overrides["scenario"]
                landfill_ks = DecompositionRates(
                    food=ks_series,
                    green=ks_series,
                    wood=ks_series,
                    paper_cardboard=ks_series,
                    textiles=ks_series,
                )
            else:
                landfill_ks = scenario_parameters.ks

            if oxidation_override:
                if oxidation_override["baseline"]:
                    ox_value_series.loc[: implement_year - 1] = oxidation_override[
                        "baseline"
                    ]
                if oxidation_override["scenario"]:
                    ox_value_series.loc[implement_year:] = oxidation_override[
                        "scenario"
                    ]

            flaring = {}
            for s in ["baseline", "scenario"]:
                if new_landfill_flaring[s][i] is None:
                    flaring[s] = DEFAULT_FLARE_EFFICIENCY
                elif new_landfill_flaring[s][i] == 0:
                    flaring[s] = DEFAULT_FLARE_EFFICIENCY
                elif new_landfill_flaring[s][i] > 0:
                    flaring[s] = new_landfill_flaring[s][i]
            flaring_series = pd.Series(index=years)
            flaring_series.loc[years < implement_year] = flaring["baseline"]
            flaring_series.loc[years >= implement_year] = flaring["scenario"]

            new_landfill = Landfill(
                open_date=new_landfill_open_close_dates["scenario"][i][0],
                close_date=new_landfill_open_close_dates["scenario"][i][1],
                site_type=landfill_types[lf_type],
                mcf=mcf_series,
                city_params_dict=city_params_dict,
                city_instance_attrs=scenario_parameters.city_instance_attrs,
                landfill_index=i,
                # fraction_of_waste=new_landfill_fracs[i],
                gas_capture=False if new_gas_efficiency["scenario"][i] == 0.0 else True,
                scenario=scenario,
                new_baseline=False,
                gas_capture_efficiency=gas_eff_series,
                flaring=flaring_series,
                # leachate_circulate=leachate_circulate['scenario'][i],
                fraction_of_waste_vector=fraction_df[f"Landfill_{i}"],
                advanced=True,
                latlon=new_landfill_latlons["scenario"][i] if doing_fancy_ox else None,
                areas=new_landfill_areas["scenario"][i] if doing_fancy_ox else None,
                cover_types=new_covertypes["scenario"][i] if doing_fancy_ox else None,
                cover_thicknesses=(
                    new_coverthicknesses["scenario"][i] if doing_fancy_ox else None
                ),
                oxidation_factor=ox_value_series if not doing_fancy_ox else None,
                fancy_ox=fancy_ox,
                implementation_year=implement_year,
                ks=landfill_ks,
            )
            scenario_parameters.landfills.append(new_landfill)

        # Recalculate div_component_fractions
        # waste_fractions = scenario_parameters.waste_fractions

        # def calculate_component_fractions(waste_fractions: WasteFractions, div_type: str) -> WasteFractions:
        #     components = self.div_components[div_type]
        #     filtered_fractions = {waste: getattr(waste_fractions, waste) for waste in components}
        #     total = sum(filtered_fractions.values())
        #     normalized_fractions = {waste: fraction / total for waste, fraction in filtered_fractions.items()}
        #     return WasteFractions(**{waste: normalized_fractions.get(waste, 0) for waste in waste_fractions.model_dump().keys()})

        # scenario_parameters.div_component_fractions = {}
        # scenario_parameters.div_component_fractions['baseline'] = DivComponentFractions(
        #     compost=calculate_component_fractions(waste_fractions['baseline'], 'compost'),
        #     anaerobic=calculate_component_fractions(waste_fractions['baseline'], 'anaerobic'),
        #     combustion=calculate_component_fractions(waste_fractions['baseline'], 'combustion'),
        #     recycling=calculate_component_fractions(waste_fractions['baseline'], 'recycling'),
        # )
        # scenario_parameters.div_component_fractions['scenario'] = DivComponentFractions(
        #     compost=calculate_component_fractions(waste_fractions['scenario'], 'compost'),
        #     anaerobic=calculate_component_fractions(waste_fractions['scenario'], 'anaerobic'),
        #     combustion=calculate_component_fractions(waste_fractions['scenario'], 'combustion'),
        #     recycling=calculate_component_fractions(waste_fractions['scenario'], 'recycling'),
        # )

        def calculate_component_fractions(
            waste_fractions: dict, div_type: str, implement_year: int, years
        ) -> pd.DataFrame:
            # Extract the waste types from WasteFractions objects
            baseline_df = pd.DataFrame(
                waste_fractions["baseline"].model_dump(), index=[0]
            )
            scenario_df = pd.DataFrame(
                waste_fractions["scenario"].model_dump(), index=[0]
            )

            # Components are the subset of columns we're interested in
            components = list(self.div_components[div_type])

            # Filter only the relevant columns (components) for both baseline and scenario
            baseline_df = baseline_df[components]
            scenario_df = scenario_df[components]

            # Normalize each row (for baseline and scenario)
            baseline_normalized = baseline_df.div(
                baseline_df.sum(axis=1), axis=0
            ).fillna(0)
            scenario_normalized = scenario_df.div(
                scenario_df.sum(axis=1), axis=0
            ).fillna(0)

            # Create a mask for the years before and after the implement year
            mask = years < implement_year

            # Create a DataFrame with years as the index and assign baseline or scenario fractions
            result_df = pd.DataFrame(index=years, columns=components)

            # Assign baseline values for years before implement_year, scenario values after
            result_df.loc[mask, :] = np.tile(
                baseline_normalized.reindex(columns=result_df.columns).iloc[0].values,
                (mask.sum(), 1),
            )
            result_df.loc[~mask, :] = np.tile(
                scenario_normalized.reindex(columns=result_df.columns).iloc[0].values,
                ((~mask).sum(), 1),
            )

            return result_df

        # Call the function for each diversion type
        scenario_parameters.div_component_fractions = DivComponentFractionsDF(
            compost=calculate_component_fractions(
                scenario_parameters.waste_fractions, "compost", implement_year, years
            ),
            anaerobic=calculate_component_fractions(
                scenario_parameters.waste_fractions, "anaerobic", implement_year, years
            ),
            combustion=calculate_component_fractions(
                scenario_parameters.waste_fractions, "combustion", implement_year, years
            ),
            recycling=calculate_component_fractions(
                scenario_parameters.waste_fractions, "recycling", implement_year, years
            ),
        )
        scenario_parameters.non_compostable_not_targeted_total = sum(
            [
                self.non_compostable_not_targeted[x]
                * getattr(scenario_parameters.div_component_fractions.compost, x)
                for x in self.div_components["compost"]
            ]
        )
        scenario_parameters.non_compostable_not_targeted_total = pd.Series(
            scenario_parameters.non_compostable_not_targeted_total, index=years
        )
        if scenario_parameters.non_compostable_not_targeted_total.isna().all():
            scenario_parameters.non_compostable_not_targeted_total = pd.Series(
                0, index=years
            )
        self._calculate_diverted_masses(scenario=scenario)

        # Split the years for baseline and scenario
        baseline_years = years[years < implement_year]
        scenario_years = years[years >= implement_year]

        scenario_parameters.waste_fractions = pd.concat(
            [
                pd.DataFrame(
                    new_waste_fractions["baseline"].model_dump(), index=baseline_years
                ),
                pd.DataFrame(
                    new_waste_fractions["scenario"].model_dump(), index=scenario_years
                ),
            ]
        )

        # scenario_parameters.repopulate_attr_dicts()
        self._check_masses_v2(
            scenario=scenario,
            advanced_baseline=False,
            advanced_dst=True,
            implement_year=implement_year,
        )

        if scenario_parameters.input_problems:
            print(f"Invalid new value")
            return

        self._calculate_net_masses(scenario=scenario, advanced_dst=True)
        if (scenario_parameters.net_masses < 0).any().any():
            print(f"Invalid new value")
            return

        # This isn't set up yet for year of data pop scenario and implement year being different
        scenario_parameters.divs_df = DivsDF.implement_advanced(
            divs=scenario_parameters.divs,
            year_of_data_pop=scenario_parameters.year_of_data_pop["baseline"],
            growth_rate_historic=scenario_parameters.growth_rate_historic,
            growth_rate_future=scenario_parameters.growth_rate_future,
            implement_year=implement_year,
        )

        # combine these two loops maybe...though it still does six things, maybe doesn't matter
        scenario_parameters.repopulate_attr_dicts()
        for i, landfill in enumerate(scenario_parameters.landfills):
            # Might be able to do this more efficienctly...i'm looping over the pre implementation years twice sort of
            landfill.waste_mass_df = LandfillWasteMassDF.create_advanced(
                waste_generated_df=scenario_parameters.waste_generated_df,
                divs_df=scenario_parameters.divs_df,
                fraction_of_waste_series=landfill.fraction_of_waste_vector,
            ).df
            # print(landfill.waste_mass_df.loc[2028:2032, :])

            # landfill.waste_mass_df.loc[:(implement_year-1), :] = self.baseline_parameters.landfills[i].waste_mass_df.loc[:(implement_year-1), :]
            # landfill.waste_mass_df.to_csv('/Users/hugh/Library/CloudStorage/OneDrive-RMI/Documents/RMI/scratch_paper/new' + str(i) + '.csv')

        # scenario_parameters.repopulate_attr_dicts() # does this need to come sooner? Does anything in the above functions rely on the attr dicts?
        for landfill in scenario_parameters.landfills:
            landfill.estimate_emissions(skip_ox=True)

        self.estimate_diversion_emissions(scenario=scenario)
        self.sum_landfill_emissions(scenario=scenario)

        # ADD WASTE BURNING EMISSIONS
        if (waste_burning["baseline"] > 0) or (waste_burning["scenario"] > 0):
            scenario_parameters.waste_burning_emissions = (
                waste_burned * 3.7 * 1000 / 1000 / 1000
            )  # g ch4 / kg waste to ton ch4 / ton waste
            scenario_parameters.waste_burning_emissions = (
                scenario_parameters.waste_burning_emissions.reindex(
                    scenario_parameters.total_emissions.index, fill_value=0
                )
            )
            scenario_parameters.total_emissions[
                "total"
            ] += scenario_parameters.waste_burning_emissions

        # if waste_burning['scenario'] > 0:
        #     scenario_parameters.waste_burning_emissions = waste_burned['scenario'] * 3.7 * 1000 / 1000 / 1000 # g ch4 / kg waste to ton ch4 / ton waste
        #     scenario_parameters.waste_burning_emissions = scenario_parameters.waste_burning_emissions.reindex(
        #         scenario_parameters.total_emissions.index, fill_value=0
        #     )
        #     scenario_parameters.total_emissions['total'] += scenario_parameters.waste_burning_emissions

    def sdst_v1_5(
        self,
        precipitation: float,
        new_waste_mass: Dict,
        new_waste_fractions: Dict,
        new_landfill_types: Dict,
        new_landfill_open_close_dates: Dict,
        implement_year: float,
        scenario: int,
        landfill_split_timeline: Dict,
        new_gas_efficiency: Dict,  # 0 means no gas capture, blank means figure out the efficiency for me
        new_landfill_fracs: Dict = None,
        new_landfill_flaring: Dict = None,
        new_landfill_cover: Dict = None,
        leachate_circulate: Dict = None,
        new_landfill_latlons: Dict = None,
        new_landfill_areas: Dict = None,
        new_covertypes: Dict = None,
        new_coverthicknesses: Dict = None,
        waste_burning: Dict = None,
        fancy_ox: Dict = {"baseline": False, "scenario": False},
        depths: Dict = None,
        k_values: Dict = None,
        waste_mass_year: int = None,
        ks_overrides: Dict = None,
        biocover: Dict = {"baseline": 0.0, "scenario": 0.0},
        oxidation_override: Dict = None,
        baseline_data: pd.DataFrame = None,
        growth_rate_override: Optional[float] = None,
        country_growth_defaults: List[float] = None,
    ) -> None:
        """
        API endpoint function for implementing advanced diversion scenario changes.
        Args:
            Lots
        Returns:
            None
        """

        scenario_parameters = copy.deepcopy(self.baseline_parameters)
        baseline_parameters = copy.deepcopy(self.baseline_parameters)
        model_year_min = MODEL_YEAR_MIN
        model_year_max = MODEL_END_YEAR

        def _variant_value(value, label):
            try:
                return value[label]
            except Exception:
                return getattr(value, label, None)

        baseline_open_close_dates = _variant_value(
            new_landfill_open_close_dates, "baseline"
        )
        scenario_open_close_dates = _variant_value(
            new_landfill_open_close_dates, "scenario"
        ) or baseline_open_close_dates
        all_open_close_dates = list(baseline_open_close_dates or []) + list(
            scenario_open_close_dates or []
        )
        if not all_open_close_dates:
            raise CustomError("INVALID_PARAMETERS", "Landfill open/close dates are required.")

        open_years = [int(pair[0]) for pair in all_open_close_dates]
        close_years = [int(pair[1]) for pair in all_open_close_dates]
        if min(open_years) < model_year_min:
            raise CustomError(
                "INVALID_PARAMETERS",
                f"Landfill open year must be {model_year_min} or later.",
            )
        # A close year of NEVER_CLOSES (2051) means the site is still open in 2050, and
        # takes that year's waste.
        if (
            min(close_years) < model_year_min
            or max(open_years) > model_year_max
            or max(close_years) > NEVER_CLOSES
        ):
            raise CustomError(
                "INVALID_PARAMETERS",
                f"Landfill years must be between {model_year_min} and {model_year_max}, "
                f"or {NEVER_CLOSES} for a site that never closes.",
            )
        for open_year, close_year in zip(open_years, close_years):
            if close_year < open_year:
                raise CustomError(
                    "INVALID_PARAMETERS",
                    "Landfill close year must be after open year.",
                )
        if implement_year is None:
            implement_year = min(open_years)
        implement_year = int(implement_year)
        if implement_year < min(open_years) or implement_year > model_year_max:
            raise CustomError(
                "INVALID_PARAMETERS",
                f"Implementation year must be between {min(open_years)} and {model_year_max}.",
            )
        scenario_parameters.implement_year = implement_year

        model_start_year = min(open_years)
        years = pd.Index(range(model_start_year, model_year_max + 1))

        def _align_year_df(df: pd.DataFrame) -> pd.DataFrame:
            aligned = df.copy()
            aligned.index = pd.Index(aligned.index).astype(int)
            aligned = aligned.sort_index()
            return aligned.reindex(years).ffill().bfill()

        new_waste_fractions = {
            "baseline": _align_year_df(new_waste_fractions["baseline"]),
            "scenario": _align_year_df(new_waste_fractions["scenario"]),
        }

        waste_year_baseline = int(_variant_value(waste_mass_year, "baseline"))
        waste_year_scenario = _variant_value(waste_mass_year, "scenario")
        waste_year_scenario = (
            waste_year_baseline
            if waste_year_scenario is None
            else int(waste_year_scenario)
        )
        if (
            waste_year_baseline < model_year_min
            or waste_year_baseline > model_year_max
            or waste_year_scenario < model_year_min
            or waste_year_scenario > model_year_max
        ):
            raise CustomError(
                "INVALID_PARAMETERS",
                f"Waste mass year must be between {model_year_min} and {model_year_max}.",
            )

        # A rate the user set is compounded as before. Without one, the waste grows as
        # cityparams_obj_for_blank_site set the site up: by the country's population.
        if growth_rate_override is None:
            population_series = self.baseline_parameters.population_series
            growth_historic = self.baseline_parameters.growth_rate_historic
            growth_future = self.baseline_parameters.growth_rate_future
        else:
            population_series = None
            growth_historic = growth_future = 1 + growth_rate_override

        def _generated_waste_masses() -> tuple[pd.DataFrame, pd.DataFrame]:
            baseline_mass = float(_variant_value(new_waste_mass, "baseline"))
            scenario_mass = _variant_value(new_waste_mass, "scenario")
            scenario_mass = baseline_mass if scenario_mass is None else float(scenario_mass)

            waste_mass_series_baseline = pd.Series(baseline_mass, index=years)
            waste_mass_series_scenario = waste_mass_series_baseline.copy()
            waste_mass_series_scenario.loc[implement_year:] = scenario_mass
            waste_masses_df_baseline_unadjusted = new_waste_fractions[
                "baseline"
            ].mul(waste_mass_series_baseline, axis=0)
            waste_masses_df_scenario_unadjusted = new_waste_fractions[
                "scenario"
            ].mul(waste_mass_series_scenario, axis=0)

            waste_masses_df_baseline = WasteGeneratedDF.create_advanced_2(
                waste_masses_df=waste_masses_df_baseline_unadjusted,
                start_year=model_start_year,
                end_year=model_year_max,
                year_of_data_pop_baseline=waste_year_baseline,
                year_of_data_pop_scenario=waste_year_scenario,
                growth_rate_historic=growth_historic,
                growth_rate_future=growth_future,
                implement_year=None,
                population_series=population_series,
            ).df
            waste_masses_df_scenario = WasteGeneratedDF.create_advanced_2(
                waste_masses_df=waste_masses_df_scenario_unadjusted,
                start_year=model_start_year,
                end_year=model_year_max,
                year_of_data_pop_baseline=waste_year_baseline,
                year_of_data_pop_scenario=waste_year_scenario,
                growth_rate_historic=growth_historic,
                growth_rate_future=growth_future,
                implement_year=implement_year,
                population_series=population_series,
            ).df
            return waste_masses_df_baseline, waste_masses_df_scenario

        generated_waste_masses_baseline, generated_waste_masses_scenario = (
            _generated_waste_masses()
        )

        def _fill_leading_trace_years(
            trace_waste_mass_df: pd.DataFrame,
            ratio: float,
            generated_waste_masses: pd.DataFrame,
        ) -> pd.DataFrame:
            scaled = trace_waste_mass_df.copy().reindex(years) * ratio
            valid_trace_rows = trace_waste_mass_df.dropna(how="all")
            if valid_trace_rows.empty:
                return generated_waste_masses.copy()

            first_trace_year = int(valid_trace_rows.index.min())
            leading_years = scaled.index < first_trace_year
            scaled.loc[leading_years] = scaled.loc[leading_years].combine_first(
                generated_waste_masses.loc[leading_years]
            )
            return scaled

        def _apply_open_close_window(
            waste_masses_df: pd.DataFrame, variant: str
        ) -> pd.DataFrame:
            date_pairs = _variant_value(new_landfill_open_close_dates, variant)
            if date_pairs is None and variant == "scenario":
                date_pairs = baseline_open_close_dates
            open_year, close_year = date_pairs[0]
            windowed = waste_masses_df.copy()
            windowed.loc[int(close_year) + 1 :] = 0  # decision: intake-through-close-year
            windowed.loc[: int(open_year) - 1] = 0
            return windowed

        annoying_missing_incoming = False
        if baseline_data is not None:
            trace_waste_mass_df = baseline_data.get("incoming_waste_df")
            if trace_waste_mass_df is None:
                annoying_missing_incoming = True
                trace_waste_mass_df = pd.DataFrame(index=years, columns=["incoming_waste"])
                trace_waste_mass_df.iloc[:, :] = 10000.0
            else:
                trace_waste_mass_df = trace_waste_mass_df.copy()
                trace_waste_mass_df.index = pd.Index(trace_waste_mass_df.index).astype(int)
                trace_waste_mass_df = trace_waste_mass_df.sort_index()

            # Check if this is a no-FOD site. If it is, incoming_waste_df is total only, not broken out by component, so we have to use default waste fractions
            # to get a full df by waste type
            # Actually some no-FOD sites now have full breakdowns by waste type
            fod_site = bool(baseline_data.get("FOD", False))
            if not fod_site:
                if trace_waste_mass_df.shape[1] > 2:
                    pass
                else:
                    trace_waste_mass_df = new_waste_fractions['baseline'].mul(trace_waste_mass_df["incoming_waste"], axis=0)
                trace_values_around_baseline_year = trace_waste_mass_df.loc[waste_year_baseline-5:waste_year_baseline+5].mean().sum()
                trace_values_around_scenario_year = trace_waste_mass_df.loc[waste_year_scenario-5:waste_year_scenario+5].mean().sum()
                try:
                    if pd.isna(trace_values_around_baseline_year) or trace_values_around_baseline_year == 0:
                        baseline_ratio = 1
                    else:
                        baseline_ratio = new_waste_mass['baseline'] / trace_values_around_baseline_year
                    if pd.isna(trace_values_around_scenario_year) or trace_values_around_scenario_year == 0:
                        trace_waste_mass_df_unadjusted = new_waste_fractions['scenario'].mul(new_waste_mass['scenario'], axis=0)
                        trace_waste_mass_df_unadjusted.loc[:implement_year-1, :] = 0
                        trace_waste_mass_df = WasteGeneratedDF.create_advanced(
                            waste_masses_df=trace_waste_mass_df_unadjusted,
                            start_year=model_start_year,
                            end_year=model_year_max,
                            year_of_data_pop=waste_year_scenario,
                            growth_rate_historic=growth_historic,
                            growth_rate_future=growth_future,
                            implement_year=implement_year,
                            population_series=population_series,
                        ).df
                        scenario_ratio = 1
                    else:
                        scenario_ratio = new_waste_mass['scenario'] / trace_values_around_scenario_year
                except:
                    print('Error in waste mass ratio fudge')
                    baseline_ratio = 1
                    scenario_ratio = 1
                waste_masses_df_baseline = _fill_leading_trace_years(
                    trace_waste_mass_df,
                    baseline_ratio,
                    generated_waste_masses_baseline,
                )
                waste_masses_df_scenario = _fill_leading_trace_years(
                    trace_waste_mass_df,
                    scenario_ratio,
                    generated_waste_masses_scenario,
                )
                waste_masses_df_scenario.loc[:implement_year-1, :] = waste_masses_df_baseline.loc[:implement_year-1, :]
                waste_masses_df_baseline = _apply_open_close_window(
                    waste_masses_df_baseline, "baseline"
                )
                waste_masses_df_scenario = _apply_open_close_window(
                    waste_masses_df_scenario, "scenario"
                )
            else:
                trace_waste_mass_for_ratio = trace_waste_mass_df.reindex(years)
                trace_value_baseline_year = trace_waste_mass_for_ratio.loc[waste_year_baseline, :].sum()
                trace_value_scenario_year = trace_waste_mass_for_ratio.loc[waste_year_scenario, :].sum()
                try:
                    baseline_ratio = (
                        1
                        if pd.isna(trace_value_baseline_year) or trace_value_baseline_year == 0
                        else new_waste_mass['baseline'] / trace_value_baseline_year
                    )
                    scenario_ratio = (
                        1
                        if pd.isna(trace_value_scenario_year) or trace_value_scenario_year == 0
                        else new_waste_mass['scenario'] / trace_value_scenario_year
                    )
                except:
                    baseline_ratio = 1
                    scenario_ratio = 1
                waste_masses_df_baseline = _fill_leading_trace_years(
                    trace_waste_mass_df,
                    baseline_ratio,
                    generated_waste_masses_baseline,
                )
                waste_masses_df_scenario = _fill_leading_trace_years(
                    trace_waste_mass_df,
                    scenario_ratio,
                    generated_waste_masses_scenario,
                )
                waste_masses_df_scenario.loc[:implement_year-1, :] = waste_masses_df_baseline.loc[:implement_year-1, :]
                waste_masses_df_baseline = _apply_open_close_window(
                    waste_masses_df_baseline, "baseline"
                )
                waste_masses_df_scenario = _apply_open_close_window(
                    waste_masses_df_scenario, "scenario"
                )
        else:
            # Before the implementation year nothing has changed, so the scenario
            # landfill must receive exactly the baseline waste -- mass *and*
            # composition. The two trace-reconciled branches above already splice
            # this (waste_masses_df_scenario.loc[:implement_year-1] =
            # waste_masses_df_baseline...); this blank/custom-site branch omitted
            # it, so a scenario that changed the waste composition wrongly
            # back-dated the new composition onto deposits from before
            # implement_year. Mirror the sibling branches (and
            # advanced_dst.run_advanced_dst) by forcing baseline pre-implement.
            generated_waste_masses_scenario.loc[:implement_year - 1, :] = (
                generated_waste_masses_baseline.loc[:implement_year - 1, :]
            )
            waste_masses_df_baseline = _apply_open_close_window(
                generated_waste_masses_baseline, "baseline"
            )
            waste_masses_df_scenario = _apply_open_close_window(
                generated_waste_masses_scenario, "scenario"
            )
        # Adjust for waste burning
        waste_burned = {}
        wb = None
        if waste_burning["baseline"] > 0:
            waste_burned["baseline"] = waste_burning["baseline"] * waste_masses_df_baseline
            waste_masses_df_baseline -= waste_burned["baseline"]
            wb_baseline = waste_burned["baseline"]

        if waste_burning["scenario"] > 0:
            waste_burned["scenario"] = pd.concat([
                waste_burning["baseline"] * waste_masses_df_scenario.loc[:implement_year-1, :],
                waste_burning["scenario"] * waste_masses_df_scenario.loc[implement_year:, :]
            ]) 
            waste_masses_df_scenario -= waste_burned["scenario"]

            wb_scenario = waste_burned["scenario"]
        
        # Make waste fractions dfs
        waste_fractions_df_baseline = new_waste_fractions["baseline"]
        waste_fractions_df_scenario = new_waste_fractions["scenario"]

        baseline_parameters.waste_fractions = waste_fractions_df_baseline
        scenario_parameters.waste_fractions = waste_fractions_df_scenario

        # Create a DataFrame for fraction_waste_timeline
        fraction_df = pd.DataFrame(landfill_split_timeline).transpose()
        fraction_df.columns = [f"Landfill_{i}" for i in range(fraction_df.shape[1])]
        fraction_df.index.name = "Year"

        # Set up new landfills
        city_params_dict = self.update_cityparams_dict(scenario_parameters)
        # MCF by landfill type index; see SWEET_python.mcf. A depth of None
        # means the DST caller had no answer, and keeps the uncategorised value.
        self.ox_options = oxidation.ox_options()
        landfill_types = ["landfill", "controlled_dumpsite", "dumpsite"]
        scenario_parameters.landfills = []

        # trace_mcf = baseline_data.get("mcf")
        # trace_gccs_efficiency = baseline_data.get("gas_capture_efficiency")
        # trace_oxidation_factor = baseline_data.get("oxidation_factor")

        new_lf_type = new_landfill_types["scenario"][0]
        # Make the MCF, oxidation, and efficiency vectors
        mcf = {}
        ox_value = {}
        gas_eff = {}

        # Get MCF
        old_lf_type = new_landfill_types["baseline"][0]
        mcf["baseline"] = mcf_defaults.mcf_for_site(old_lf_type, depths["baseline"][0])
        mcf["scenario"] = mcf_defaults.mcf_for_site(new_lf_type, depths["scenario"][0])

        # Gas capture: the user's efficiency, or, left blank, the default for the
        # site's type. A site upgraded in the scenario (a lower type number) is
        # remediated, and takes the remediated value instead: 30% for a dumpsite
        # made a controlled dumpsite, 50% for a site made a sanitary landfill.
        # decision: gas-capture-efficiency
        def _efficiency(label, baseline_type, site_type):
            stated = new_gas_efficiency[label][0]
            if stated is None:
                return gas_capture.default_capture_efficiency(baseline_type, site_type)
            return stated

        gas_eff["baseline"] = _efficiency("baseline", old_lf_type, old_lf_type)
        gas_eff["scenario"] = _efficiency("scenario", old_lf_type, new_lf_type)

        # Oxidation follows capture: the with-capture value for a site capturing
        # anything, and for a dump upgraded to a landfill with capture, 0.18.
        ox_value["baseline"] = self.ox_options[
            "ox_cap" if gas_eff["baseline"] != 0 else "ox_nocap"
        ][landfill_types[old_lf_type]]
        if gas_eff["scenario"] == 0:
            ox_value["scenario"] = self.ox_options["ox_nocap"][landfill_types[new_lf_type]]
        elif new_lf_type < old_lf_type and new_lf_type == 0:
            ox_value["scenario"] = oxidation.OX_REMEDIATED_TO_LANDFILL
        else:
            ox_value["scenario"] = self.ox_options["ox_cap"][landfill_types[new_lf_type]]

        # Create pandas Series for each: mcf, ox_value, and gas_eff
        mcf_series_baseline = pd.Series(mcf["baseline"], index=years)
        mcf_series_scenario = mcf_series_baseline.copy()
        mcf_series_scenario.loc[implement_year:] = mcf["scenario"]
        # Oxidation factors can be fractional (e.g., biocover oxidation 0.5).
        # Build baseline first, apply baseline-only adjustments, then copy into
        # scenario so baseline/scenario match for all years < implement_year.
        ox_value_series_baseline = pd.Series(
            ox_value["baseline"], index=years, dtype=float
        )
        gas_eff_series_baseline = pd.Series(gas_eff["baseline"], index=years)
        gas_eff_series_scenario = gas_eff_series_baseline.copy()
        gas_eff_series_scenario.loc[implement_year:] = gas_eff["scenario"]

        doing_fancy_ox = fancy_ox

        if ks_overrides is not None:
            ks_series_baseline = pd.Series([ks_overrides["baseline"]] * len(years), index=years)
            ks_series_scenario = ks_series_baseline.copy()
            ks_series_scenario.loc[implement_year:] = ks_overrides["scenario"]
            landfill_ks_baseline = DecompositionRates(
                food=ks_series_baseline,
                green=ks_series_baseline,
                wood=ks_series_baseline,
                paper_cardboard=ks_series_baseline,
                textiles=ks_series_baseline,
            )
            landfill_ks_scenario = DecompositionRates(
                food=ks_series_scenario,
                green=ks_series_scenario,
                wood=ks_series_scenario,
                paper_cardboard=ks_series_scenario,
                textiles=ks_series_scenario,
            )
        else:
            landfill_ks_baseline = scenario_parameters.ks
            landfill_ks_scenario = landfill_ks_baseline.copy()

        if oxidation_override:
            if oxidation_override["baseline"]:
                ox_value_series_baseline.loc[:] = float(oxidation_override["baseline"])

        # Flaring destruction efficiency of captured methane. The endpoint forwards a
        # Variant, {"baseline": [...], "scenario": [...]}, with one value per landfill;
        # sdst models a single landfill (index 0). This block previously referenced an
        # undefined name `flaring`; the resulting NameError was swallowed by a bare
        # `except`, so the user-supplied efficiency was silently ignored and flaring was
        # always forced to the default. Read `new_landfill_flaring`, falling back to the
        # canonical default only when no value is supplied.
        flaring = {}
        for scenario_key in ("baseline", "scenario"):
            value = (
                None
                if new_landfill_flaring is None
                else new_landfill_flaring[scenario_key][0]
            )
            flaring[scenario_key] = (
                DEFAULT_FLARE_EFFICIENCY if value is None else value
            )
        flaring_series_baseline = pd.Series(flaring["baseline"], index=years)
        flaring_series_scenario = flaring_series_baseline.copy()
        flaring_series_scenario.loc[implement_year:] = flaring["scenario"]

        if biocover["baseline"] > 0:
            baseline_biocover = float(biocover["baseline"])
            ox_value_series_baseline.loc[
                ox_value_series_baseline < baseline_biocover
            ] = baseline_biocover

        # Scenario starts as baseline, then applies scenario changes from implement_year onward.
        ox_value_series_scenario = ox_value_series_baseline.copy()
        ox_value_series_scenario.loc[implement_year:] = float(ox_value["scenario"])

        if oxidation_override and oxidation_override["scenario"]:
            ox_value_series_scenario.loc[implement_year:] = float(
                oxidation_override["scenario"]
            )

        if biocover["scenario"] > 0:
            scenario_biocover = float(biocover["scenario"])
            mask_after_implement = ox_value_series_scenario.index >= implement_year
            ox_value_series_scenario.loc[
                mask_after_implement
                & (ox_value_series_scenario < scenario_biocover)
            ] = scenario_biocover

        new_landfill_baseline = Landfill(
            open_date=new_landfill_open_close_dates["baseline"][0][0],
            close_date=new_landfill_open_close_dates["baseline"][0][1],
            site_type=landfill_types[old_lf_type],
            mcf=mcf_series_baseline,
            city_params_dict=city_params_dict,
            city_instance_attrs=scenario_parameters.city_instance_attrs,
            landfill_index=0,
            # fraction_of_waste=new_landfill_fracs[i],
            gas_capture=gas_eff["baseline"] != 0,
            scenario=scenario,
            new_baseline=False,
            gas_capture_efficiency=gas_eff_series_baseline,
            flaring=flaring_series_baseline,
            # leachate_circulate=leachate_circulate['scenario'][i],
            cover_thicknesses=(
                new_coverthicknesses["baseline"][0] if doing_fancy_ox else None
            ),
            oxidation_factor=ox_value_series_baseline if not doing_fancy_ox else None,
            fancy_ox=fancy_ox,
            implementation_year=implement_year,
            ks=landfill_ks_baseline,
            advanced=True,
        )
        baseline_parameters.landfills = [new_landfill_baseline]

        new_landfill_scenario = Landfill(
            open_date=new_landfill_open_close_dates["scenario"][0][0],
            close_date=new_landfill_open_close_dates["scenario"][0][1],
            site_type=landfill_types[new_lf_type],
            mcf=mcf_series_scenario,
            city_params_dict=city_params_dict,
            city_instance_attrs=scenario_parameters.city_instance_attrs,
            landfill_index=0,
            gas_capture=gas_eff["scenario"] != 0,
            scenario=scenario,
            new_baseline=False,
            gas_capture_efficiency=gas_eff_series_scenario,
            flaring=flaring_series_scenario,
            # leachate_circulate=leachate_circulate['scenario'][i],
            cover_thicknesses=(
                new_coverthicknesses["scenario"][0] if doing_fancy_ox else None
            ),
            oxidation_factor=ox_value_series_scenario if not doing_fancy_ox else None,
            fancy_ox=fancy_ox,
            implementation_year=implement_year,
            ks=landfill_ks_scenario,
            advanced=True,
        )
        scenario_parameters.landfills = [new_landfill_scenario]

        baseline_parameters.repopulate_attr_dicts()
        scenario_parameters.repopulate_attr_dicts()
        for landfill in baseline_parameters.landfills:
            landfill.waste_mass_df = waste_masses_df_baseline
            landfill.oxidation_factor = ox_value_series_baseline
        for landfill in scenario_parameters.landfills:
            landfill.waste_mass_df = waste_masses_df_scenario
            landfill.oxidation_factor = ox_value_series_scenario

        for landfill in baseline_parameters.landfills:
            landfill.estimate_emissions(skip_ox=True)
        for landfill in scenario_parameters.landfills:
            landfill.estimate_emissions(skip_ox=True)

        components = list(DEGRADABLE_TYPES)
        baseline_parameters.organic_emissions = pd.DataFrame(0, index=years, columns=components)
        scenario_parameters.organic_emissions = pd.DataFrame(0, index=years, columns=components)
        self.baseline_parameters = baseline_parameters
        self.scenario_parameters[0] = scenario_parameters
        self.sum_landfill_emissions(scenario=0)
        self.sum_landfill_emissions(scenario=1)

        # # Adjust estimates to match previously-generated baseline in 2025 if no-FOD site
        # if baseline_data:
        #     fod_site = bool(baseline_data.get("FOD", False))
        #     if not fod_site:
        #         current_year = datetime.now().year
        #         old_emissions_baseline = baseline_data.get("emissions_df")
        #         old_emissions_baseline = old_emissions_baseline.resample("YS").sum()
        #         old_emissions_baseline.index = old_emissions_baseline.index.year
        #         #old_current_year_value = old_emissions_baseline.loc[current_year]
        #         #new_current_year_value = baseline_parameters.total_emissions.loc[current_year, 'total']
        #         #noFOD_scale_factor = new_current_year_value / old_current_year_value
        #         window = slice(current_year - 5, current_year + 5)
        #         num = old_emissions_baseline.loc[window, "total"]  # Series
        #         den = baseline_parameters.total_emissions.loc[window, "total"]  # Series
        #         valid = den != 0
        #         if valid.any():
        #             ratio = num[valid] / den[valid]
        #             noFOD_scale_factor = ratio.mean()
        #         else:
        #             noFOD_scale_factor = 1
        #         baseline_parameters.total_emissions = baseline_parameters.total_emissions.mul(noFOD_scale_factor, axis=0)
        #         scenario_parameters.total_emissions = scenario_parameters.total_emissions.mul(noFOD_scale_factor, axis=0)

        # ADD WASTE BURNING EMISSIONS
        if (waste_burning["baseline"] > 0) or (waste_burning["scenario"] > 0):
            baseline_parameters.waste_burning_emissions = (
                waste_burned * 3.7 * 1000 / 1000 / 1000
            )  # g ch4 / kg waste to ton ch4 / ton waste
            scenario_parameters.waste_burning_emissions = (
                waste_burned * 3.7 * 1000 / 1000 / 1000
            )  # g ch4 / kg waste to ton ch4 / ton waste

            baseline_parameters.waste_burning_emissions = (
                baseline_parameters.waste_burning_emissions.reindex(
                baseline_parameters.total_emissions.index, fill_value=0
            ))
            scenario_parameters.waste_burning_emissions = (
                scenario_parameters.waste_burning_emissions.reindex(
                scenario_parameters.total_emissions.index, fill_value=0
            ))
            baseline_parameters.total_emissions["total"] += baseline_parameters.waste_burning_emissions
            scenario_parameters.total_emissions["total"] += scenario_parameters.waste_burning_emissions

    def advanced_baseline(
        self,
        population: float,
        precipitation: float,
        new_waste_mass: None,
        new_waste_fractions: WasteFractions,
        new_div_fractions: DiversionFractions,
        new_landfill_types: List,
        new_landfill_open_close_dates: List,
        scenario: int,
        new_baseline: int,
        landfill_split_timeline: Dict,
        new_gas_efficiency: List,  # 0 means no gas capture, blank means figure out the efficiency for me
        new_landfill_fracs: List = None,
        new_landfill_flaring: List = None,
        new_landfill_cover: List = None,
        leachate_circulate: List = None,
        new_landfill_latlons: List = None,
        new_landfill_areas: List = None,
        new_covertypes: List = None,
        new_coverthicknesses: List = None,
        waste_burning: float = 0.0,
        fancy_ox: bool = False,
        new_waste_mass_per_capita: float = None,
        depth: float = None,
        ks_overrides: float = None,
        biocover: float = 0,
        oxidation_override: float = None,
    ) -> None:
        """
        API endpoint function for implementing SDST changes.
        Args:
            Lots
        Returns:
            None
        """

        scenario_parameters = copy.deepcopy(self.baseline_parameters)
        self.scenario_parameters[scenario - 1] = scenario_parameters
        scenario_parameters.div_fractions = new_div_fractions

        years = pd.Index(range(MODEL_START_YEAR, MODEL_END_YEAR + 1))
        waste_fractions_dict = new_waste_fractions.model_dump()
        new_waste_fractions = pd.DataFrame(waste_fractions_dict, index=years)
        scenario_parameters.waste_fractions = new_waste_fractions

        scenario_parameters._singapore_k(advanced_baseline=True)

        if new_waste_mass:
            pass
        elif new_waste_mass_per_capita:
            new_waste_mass = new_waste_mass_per_capita * population
        else:
            new_waste_mass = scenario_parameters.waste_mass
        scenario_parameters.waste_mass = new_waste_mass

        # Adjust for waste burning
        # waste_burned = {}
        if waste_burning > 0:
            waste_burned = pd.DataFrame(waste_burning * new_waste_mass, index=years)
            new_waste_mass -= waste_burning * new_waste_mass

            # Adjust the waste burning for growth rates to get real time series
            t = years - scenario_parameters.year_of_data_pop

            # Create growth rate array, using growth_rate_historic for years before year_of_data_pop and growth_rate_future after
            growth_rate = np.where(
                years < scenario_parameters.year_of_data_pop,
                scenario_parameters.growth_rate_historic,
                scenario_parameters.growth_rate_future,
            )
            growth_factors = growth_rate**t

            # Apply growth factors
            waste_burned = waste_burned.multiply(growth_factors, axis=0)

        # New waste masses
        waste_masses = {}
        waste_masses = pd.DataFrame(
            {
                col: new_waste_fractions.at[2000, col] * new_waste_mass
                for col in new_waste_fractions.columns
            },
            index=new_waste_fractions.index,
        )
        scenario_parameters.waste_masses = waste_masses  # WasteMasses(**waste_masses)

        # Update waste generated
        scenario_parameters.waste_generated_df = WasteGeneratedDF.create(
            waste_masses,
            MODEL_START_YEAR,
            MODEL_END_YEAR,
            scenario_parameters.year_of_data_pop["baseline"],
            scenario_parameters.growth_rate_historic,
            scenario_parameters.growth_rate_future,
        ).df

        # Create a DataFrame for fraction_waste_timeline
        fraction_df = pd.DataFrame(landfill_split_timeline).transpose()
        fraction_df.columns = [f"Landfill_{i}" for i in range(fraction_df.shape[1])]
        fraction_df.index.name = "Year"

        # Set up new landfills
        city_params_dict = self.update_cityparams_dict(scenario_parameters)
        # MCF by landfill type index; see SWEET_python.mcf. A depth of None
        # means the DST caller had no answer, and keeps the uncategorised value.
        # mcfs['ameliorated'] = {}
        # mcf_options['not_ameliorated'] = {}
        # mcfs['ameliorated']['gas_capture'] = [0.18, 0, 0]
        # mcfs['ameliorated']['no_gas_capture'] = [0.1, 0, 0]
        # mcf_options['not_ameliorated']['gas_capture'] = [0.22, 0.1, 0]
        # mcf_options['not_ameliorated']['no_gas_capture'] = [0.1, 0.05, 0]
        gas_capture_efficiencies = {}
        gas_capture_efficiencies["ameliorated"] = list(
            gas_capture.REMEDIATED_CAPTURE_EFFICIENCY_BY_TYPE
        )
        gas_capture_efficiencies["not_ameliorated"] = list(
            gas_capture.GAS_CAPTURE_EFFICIENCY_BY_TYPE
        )
        self.ox_options = oxidation.ox_options()
        landfill_types = ["landfill", "controlled_dumpsite", "dumpsite"]
        scenario_parameters.landfills = []
        for i, lf_type in enumerate(new_landfill_types):
            # Make the MCF, oxidation, and efficiency vectors
            years = pd.Index(range(MODEL_START_YEAR, MODEL_END_YEAR + 1))
            mcf = mcf_defaults.mcf_for_site(lf_type, depth)
            # Handle no gas capture first
            if new_gas_efficiency[i] == 0:
                # mcf = mcf_options['not_ameliorated']['no_gas_capture'][lf_type]
                ox_value = self.ox_options["ox_nocap"][landfill_types[lf_type]]
                gas_eff = 0
            # If there is gas capture, use the number or figure it out
            else:
                # mcf = mcf_options['not_ameliorated']['gas_capture'][lf_type]
                ox_value = self.ox_options["ox_cap"][landfill_types[lf_type]]
                gas_eff = (
                    new_gas_efficiency[i]
                    if new_gas_efficiency[i] is not None
                    else gas_capture_efficiencies["not_ameliorated"][lf_type]
                )

            if new_gas_efficiency[i] is not None:
                gas_eff = new_gas_efficiency[i]

            oxs = [ox_value for year in years]
            mcfs = [mcf for year in years]
            gas_effs = [gas_eff for year in years]

            if biocover > 0:
                oxs = [biocover for year in years]

            # if fancy_ox:
            #     oxs = None

            if ks_overrides is not None:
                landfill_ks = DecompositionRates(
                    food=pd.Series([ks_overrides] * len(years), index=years),
                    green=pd.Series([ks_overrides] * len(years), index=years),
                    wood=pd.Series([ks_overrides] * len(years), index=years),
                    paper_cardboard=pd.Series([ks_overrides] * len(years), index=years),
                    textiles=pd.Series([ks_overrides] * len(years), index=years),
                )
            else:
                landfill_ks = scenario_parameters.ks

            if oxidation_override:
                oxs = [oxidation_override for year in years]

            if new_landfill_flaring[i] is None:
                flaring = [1 for year in years]
            elif new_landfill_flaring[i] == 0:
                flaring = [1 for year in years]
            elif new_landfill_flaring[i] > 0:
                flaring = [new_landfill_flaring[i] for year in years]

            new_landfill = Landfill(
                open_date=new_landfill_open_close_dates[i][0],
                close_date=new_landfill_open_close_dates[i][1],
                site_type=landfill_types[lf_type],
                mcf=pd.Series(mcfs, index=years),
                city_params_dict=city_params_dict,
                city_instance_attrs=scenario_parameters.city_instance_attrs,
                landfill_index=i,
                # fraction_of_waste=new_landfill_fracs[i],
                gas_capture=False if new_gas_efficiency[i] == 0 else True,
                scenario=scenario,
                new_baseline=True,
                gas_capture_efficiency=pd.Series(gas_effs, index=years),
                flaring=pd.Series(flaring, index=years),
                # leachate_circulate=leachate_circulate[i],
                fraction_of_waste_vector=fraction_df[f"Landfill_{i}"],
                advanced=True,
                latlon=new_landfill_latlons[i] if fancy_ox else None,
                areas=new_landfill_areas[i] if fancy_ox else None,
                cover_types=new_covertypes[i] if fancy_ox else None,
                cover_thicknesses=new_coverthicknesses[i] if fancy_ox else None,
                oxidation_factor=pd.Series(oxs, index=years) if not fancy_ox else None,
                fancy_ox=fancy_ox,
                ks=landfill_ks,
            )
            scenario_parameters.landfills.append(new_landfill)

        # Recalculate div_component_fractions
        waste_fractions = scenario_parameters.waste_fractions

        def calculate_component_fractions(
            waste_fractions: WasteFractions, div_type: str
        ) -> WasteFractions:
            components = list(self.div_components[div_type])
            filtered_fractions = waste_fractions.loc[2000, components]
            total = filtered_fractions.sum()
            if total != 0:
                normalized_fractions = filtered_fractions / total
            else:
                normalized_fractions = pd.Series(0.0, index=filtered_fractions.index)
            return WasteFractions(**normalized_fractions.to_dict())

        scenario_parameters.div_component_fractions = DivComponentFractions(
            compost=calculate_component_fractions(waste_fractions, "compost"),
            anaerobic=calculate_component_fractions(waste_fractions, "anaerobic"),
            combustion=calculate_component_fractions(waste_fractions, "combustion"),
            recycling=calculate_component_fractions(waste_fractions, "recycling"),
        )
        scenario_parameters.non_compostable_not_targeted_total = sum(
            [
                self.non_compostable_not_targeted[x]
                * getattr(scenario_parameters.div_component_fractions.compost, x)
                for x in self.div_components["compost"]
            ]
        )
        scenario_parameters.non_compostable_not_targeted_total = pd.Series(
            scenario_parameters.non_compostable_not_targeted_total, index=years
        )
        if scenario_parameters.non_compostable_not_targeted_total.isna().all():
            scenario_parameters.non_compostable_not_targeted_total = pd.Series(
                0, index=years
            )
        self._calculate_diverted_masses(
            scenario=scenario
        )  # This function could be moved to cityparameters class, and then it doesn't need scenario argument

        # scenario_parameters.repopulate_attr_dicts()
        self._check_masses_v2(scenario=scenario, advanced_baseline=True)

        if scenario_parameters.input_problems:
            raise ValueError("Invalid new values")

        self._calculate_net_masses(scenario=scenario, advanced_baseline=True)
        if (scenario_parameters.net_masses < 0).any().any():
            raise ValueError("Invalid new values")
            return

        scenario_parameters.divs_df = DivsDF.create_advanced_baseline(
            scenario_parameters.divs,
            scenario_parameters.year_of_data_pop["baseline"],
            scenario_parameters.growth_rate_historic,
            scenario_parameters.growth_rate_future,
        )

        # combine these two loops maybe...though it still does six things, maybe doesn't matter
        scenario_parameters.repopulate_attr_dicts()
        for i, landfill in enumerate(scenario_parameters.landfills):
            # Might be able to do this more efficienctly...i'm looping over the pre implementation years twice sort of
            landfill.waste_mass_df = LandfillWasteMassDF.create_advanced(
                waste_generated_df=scenario_parameters.waste_generated_df,
                divs_df=scenario_parameters.divs_df,
                fraction_of_waste_series=landfill.fraction_of_waste_vector,
            ).df

        # scenario_parameters.repopulate_attr_dicts() # does this need to come sooner? Does anything in the above functions rely on the attr dicts?
        for landfill in scenario_parameters.landfills:
            landfill.estimate_emissions(skip_ox=True)

        self.estimate_diversion_emissions(scenario=scenario)
        self.sum_landfill_emissions(scenario=scenario)

        # ADD WASTE BURNING EMISSIONS
        if waste_burning > 0:
            scenario_parameters.waste_burning_emissions = (
                waste_burned * 3.7 * 1000 / 1000 / 1000
            )  # g ch4 / kg waste to ton ch4 / ton waste
            scenario_parameters.total_emissions[
                "total"
            ] += scenario_parameters.waste_burning_emissions

    async def sdst_prepopulate(
        self,
        DB_SERVER_IP: str,
        DB_PORT: int,
        DB_USER: str,
        DB_PASSWORD: str,
        DB_NAME: str,
        DB_SSLMODE: str,
        sites_list: pd.DataFrame,
        latlon: Optional[str] = None,
        site_id: Optional[int] = None,
        income_by_iso3: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        API endpoing function to prepopulate the SDST,
        based on locatio or site RMI ID.

        Args:
            DB_SERVER_IP (str): Database server IP address.
            DB_PORT (int): Database server port.
            DB_USER (str): Database username.
            DB_PASSWORD (str): Database password.
            DB_NAME (str): Database name.
            DB_SSLMODE (str): SSL mode for database connection.
            sites_list (pd.DataFrame): DataFrame containing site information.
            latlon (Optional[str]): Latitude and longitude as a string. Defaults to None.
            site_id (Optional[int]): Site ID. Defaults to None.
            income_by_iso3 (Optional[Dict[str, str]]): World Bank income group by
                country, from the caller (WasteMAP reads it from the World Bank list
                the ingestion pipeline loads). Looked up once the point's country is
                known. SWEET holds no income table; a country missing from it gets
                only the region and named-country rules.
        Returns:
            dict: Dictionary containing data for prepopulation.
        """
        parameters = CityParameters()

        # Then in sdst_prepopulate:
        geolocator = create_geolocator()
        if site_id:
            latlon = sites_list.loc[
                sites_list["RMI ID"] == site_id, ["Latitude", "Longitude"]
            ].values[0]
            country = sites_list.loc[sites_list["RMI ID"] == site_id, "Country"].values[
                0
            ]
            iso3 = sites_list.loc[
                sites_list["RMI ID"] == site_id, "Country ISO3"
            ].values[0]
            site_type = sites_list.loc[
                sites_list["RMI ID"] == site_id, "Site Type"
            ].values[0]
            region = defaults_2019.REGION_LOOKUP_ISO3.get(iso3)
            if region is None:
                raise ValueError(f"Region for ISO3 code '{iso3}' not found.")
            income_id = (income_by_iso3 or {}).get(iso3)
        else:
            location = geolocator.reverse((latlon[0], latlon[1]), language="en")
            # geopy gives None where Nominatim can't place the point (open sea), and
            # an address can lack a country (Antarctica).
            address = location.raw.get("address", {}) if location is not None else {}
            country = address.get("country")
            try:
                iso3 = _iso3_at(address)
            except LookupError:
                if country is None:
                    raise ValueError(f"No country at {latlon[0]}, {latlon[1]}.")
                raise ValueError(f"Country '{country}' not found.")
            region = defaults_2019.REGION_LOOKUP_ISO3.get(iso3)
            if region is None:
                raise ValueError(f"Region for ISO3 code '{iso3}' not found.")
            income_id = (income_by_iso3 or {}).get(iso3)
            if site_type_defaults.landfill_is_default(iso3, income_id):
                site_type = "Landfill"
            else:
                site_type = "Dumpsite"
        # A site in the sites list with no recorded type takes the same rule.
        if pd.isna(site_type) or site_type == "":
            site_type = site_type_defaults.default_site_type(iso3, income_id)

        if site_type in ["Landfill", "Sanitary Landfill"]:
            site_type = 0
        elif site_type == "Controlled Dumpsite":
            site_type = 1
        else:
            site_type = 2
        # This path resolves a site type from a location; it never learns a waste
        # depth. None says so. It used to return 100 m for a landfill/controlled
        # dump and 3 m for a dumpsite, which the MCF rule read as a firm claim
        # that the site was deep or shallow (see SWEET_python.mcf).
        depth = None

        # SQL query to get average precipitation and temperature using provided latitude and longitude
        QUERY_WEATHER = """
        WITH city_selection AS (
            SELECT
                'CustomCity' AS name,
                $1::numeric AS latitude,
                $2::numeric AS longitude
        ),
        global_weather_table AS (
            SELECT
                cs.name,
                ROUND(AVG(value) FILTER (WHERE weather_type = 'precipitation')::numeric, 2) AS avg_total_precip,
                ROUND(AVG(value) FILTER (WHERE weather_type = 'temperature')::numeric, 2) AS avg_temperature
            FROM global_weather_data, city_selection cs
            WHERE ST_Covers(
                    bbox_geometry,
                    ST_SetSRID(ST_MakePoint(cs.longitude, cs.latitude), 4326)
                )
            GROUP BY cs.name
        )
        SELECT * FROM global_weather_table;
        """

        # Best-effort reachability check (non-fatal): if DB is unreachable,
        # fall back to default weather values rather than crashing.
        try:
            socket.create_connection((DB_SERVER_IP, DB_PORT), timeout=5)
        except socket.error as e:
            print(
                f"Weather lookup failed (latlon={latlon}, db={DB_SERVER_IP}:{DB_PORT}/{DB_NAME}): cannot reach database: {e}"
            )
            rows = []
            conn = None

        conn = None
        rows = []
        try:
            # Connect asynchronously to the PostgreSQL database using asyncpg
            conn = await asyncpg.connect(
                user=DB_USER,
                password=DB_PASSWORD,
                database=DB_NAME,
                host=DB_SERVER_IP,
                port=DB_PORT,
                ssl=DB_SSLMODE,
            )

            # Execute the query with the latitude and longitude from latlon
            rows = await conn.fetch(QUERY_WEATHER, latlon[0], latlon[1])
        except Exception as exc:
            # Surface enough context to debug weather lookups but keep the service running
            print(
                f"Weather lookup failed (latlon={latlon}, db={DB_SERVER_IP}:{DB_PORT}/{DB_NAME}): {exc}"
            )
            rows = []
        finally:
            if conn:
                try:
                    await conn.close()
                except Exception as close_exc:
                    print(f"Failed to close weather DB connection: {close_exc}")

        # Convert the asyncpg Record objects into a list of dictionaries
        try:
            weather_data = [dict(row) for row in rows][0]
        except IndexError:
            # decision: missing-climate
            weather_data = {
                "avg_total_precip": UNKNOWN_CLIMATE_PRECIPITATION_MM,
                "avg_temperature": UNKNOWN_CLIMATE_TEMPERATURE_C,
            }
            # raise HTTPException(
            #     status_code=500,
            #     detail="No weather data found for the given latitude and longitude.",
            # )

        # Waste fractions
        waste_fractions = defaults_2019.waste_composition_for(iso3, region)

        # Normalize the waste fractions so that they sum to 1.
        waste_fractions = waste_fractions / waste_fractions.sum()
        years = pd.Index(range(MODEL_START_YEAR, MODEL_END_YEAR + 1))
        waste_fractions_df = pd.DataFrame(
            np.tile(waste_fractions.values, (len(years), 1)),
            index=years,
            columns=waste_fractions.index,
        )
        parameters.precip = weather_data["avg_total_precip"]
        parameters.temperature = weather_data["avg_temperature"]

        parameters.waste_fractions = waste_fractions_df
        parameters._singapore_k(advanced_baseline=True)

        wf_out = waste_fractions_df.iloc[0].to_dict()

        # The rate a custom site's form starts from: the country's population
        # projection, which is what the site grows by when no rate is set.
        population_series = country_population_series(iso3)
        if population_series is not None:
            growth_rate = average_growth_rates(population_series, datetime.now().year - 1)[1] - 1
        else:
            growth_rate = defaults_2019.GROWTH_RATE_COUNTRY[iso3] / 100

        if (not isinstance(latlon, list)) and (not isinstance(latlon, tuple)):
            latlon = latlon.tolist()

        # decision: site-tool-prefill-defaults
        if site_id is not None:
            waste_mass = sites_list.loc[
                    sites_list["RMI ID"] == site_id, "Waste Accepted (tons/year)"
                ].fillna(10_000).values[0]
            waste_mass_year = sites_list.loc[
                    sites_list["RMI ID"] == site_id, "Waste in Place Year"
                ].fillna(2024).values[0]
            site_open_year = sites_list.loc[
                    sites_list["RMI ID"] == site_id, "Site Open Year"
                ].fillna(2010).values[0]
            site_close_year = sites_list.loc[
                    sites_list["RMI ID"] == site_id, "Site Close Year"
                ].values[0]
        else:
            waste_mass = 10_000  # Default value if not provided
            waste_mass_year = 2025
            site_open_year = MODEL_START_YEAR
            site_close_year = NEVER_CLOSES
        
        return {
            "iso3": iso3,
            "temperature": parameters.temperature,
            "precipitation": parameters.precip,
            "waste_fractions": wf_out,
            "degredation_constant_k": float(parameters.ks.food.iat[0]),
            "growth_rate": growth_rate,
            "latlon": latlon,
            "site_type": site_type,
            "depth": depth,
            "waste_mass": float(waste_mass),
            "waste_mass_year": int(waste_mass_year),
            'site_open_year': int(site_open_year) if pd.notna(site_open_year) else int(2010),
            'site_close_year': int(site_close_year) if pd.notna(site_close_year) else NEVER_CLOSES
        }

def create_geolocator(
    user_agent: str = "WasteMAP/1.0 (hugh.runyan@rmi.org)",
) -> Nominatim:
    """
    Returns a Nominatim geolocator with:
    • Proper CA bundle via certifi
    • 1s rate limit on both geocode() and reverse()
    • A valid user-agent including a contact email
    """
    # build an SSL context that trusts certifi's root CAs
    ctx = ssl.create_default_context(cafile=certifi.where())

    geo = Nominatim(
        user_agent=user_agent,
        ssl_context=ctx,
        timeout=10,
    )

    # ensure we don't hammer the free API
    geo.geocode = RateLimiter(geo.geocode, min_delay_seconds=1)
    geo.reverse = RateLimiter(geo.reverse, min_delay_seconds=1)
    return geo

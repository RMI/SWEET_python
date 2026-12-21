"""The methane of a city's waste that reached no site we know.

Climate TRACE builds each linked city's waste collected in every year and sends it
to the city's linked sites in the years they are open (its decision ``cities-lead``).
What is left over reached no known site: waste from the years before the city's
sites opened, or after they had all closed. Hugh Runyan decided on 2026-12-18 that
the city keeps that waste's methane and no site gets it.

:func:`methane_at_no_known_site` gives that methane. It models the waste as if it had
gone to a site that nobody recorded, where the city is, using what SWEET assumes for
any such site:

- **Type:** the country's rule for a site with no recorded type
  (:func:`SWEET_python.site_type_defaults.landfill_is_default`): a sanitary landfill
  where the country's disposal is engineered, and an open dump otherwise.
- **MCF:** that type's value at unknown depth (:func:`SWEET_python.mcf.mcf_for_site`):
  1.0, or 0.6.
- **Gas capture:** none. A site with no recorded system captures nothing.
- **Oxidation:** that type's value without capture
  (:data:`SWEET_python.oxidation.OX_NO_CAPTURE`): 0.10, or 0.
- **Decay rate:** from the city's waste mix and climate
  (:func:`SWEET_python.singapore_k.compute_singapore_k`), as at every site.

The site is open in every model year. The annual engine
(:meth:`SWEET_python.model_v2.SWEET.estimate_emissions2`) runs it, with the
waste deposited at mid-year. :func:`methane_at_no_known_site_by_type` gives the
methane of each degradable waste type and their total;
:func:`methane_at_no_known_site` the total alone.
"""
from __future__ import annotations

from typing import Mapping, Optional

import pandas as pd

from SWEET_python import defaults_2019, site_type_defaults
from SWEET_python.constants import (
    CH4_DENSITY_KG_PER_M3,
    DEGRADABLE_TYPES,
    MODEL_END_YEAR,
    MODEL_START_YEAR,
    WASTE_TYPES,
    WasteTypeSet,
)
from SWEET_python.mcf import DUMPSITE_TYPE, LANDFILL_TYPE, SITE_TYPE_NAMES, mcf_for_site
from SWEET_python.model_v2 import SWEET
from SWEET_python.oxidation import OX_NO_CAPTURE
from SWEET_python.singapore_k import compute_singapore_k


def site_type_index(iso3: Optional[str], income_id: Optional[str] = None) -> int:
    """The ``LandfillType`` index of a site nobody typed, in country *iso3*."""
    # decision: site-type-fill
    return LANDFILL_TYPE if site_type_defaults.landfill_is_default(iso3, income_id) else DUMPSITE_TYPE


def _country_code(iso3: Optional[str]) -> Optional[str]:
    """*iso3* as SWEET's country tables key it, upper case and trimmed; ``None`` if blank."""
    if iso3 is None or (not isinstance(iso3, str) and pd.isna(iso3)):
        return None
    return str(iso3).strip().upper() or None


def _mix(waste_fractions: Optional[Mapping[str, float]], iso3: Optional[str]) -> pd.Series:
    """The waste mix over the ten waste types, summing to 1.

    *waste_fractions* as given, where it has any positive share. Otherwise the
    country's default mix, as for a site with no recorded mix.
    """
    given = pd.Series(
        {w: pd.to_numeric((waste_fractions or {}).get(w), errors="coerce") for w in WASTE_TYPES},
        dtype=float,
    ).fillna(0.0).clip(lower=0.0)
    if given.sum() > 0:
        return given / given.sum()
    # decision: waste-composition
    region = defaults_2019.REGION_LOOKUP_ISO3.get(iso3)
    default = defaults_2019.waste_composition_for(iso3, region)
    return pd.Series({w: float(default.get(w, 0.0) or 0.0) for w in WASTE_TYPES}, dtype=float)


#: The columns of :func:`methane_at_no_known_site_by_type`: each degradable waste
#: type, then their sum.
BY_TYPE_COLUMNS: tuple[str, ...] = (*DEGRADABLE_TYPES, "total")


# decision: waste-at-no-known-site
def methane_at_no_known_site_by_type(
    tonnes_by_year: Mapping[int, float] | pd.Series,
    *,
    iso3: Optional[str],
    income_id: Optional[str] = None,
    waste_fractions: Optional[Mapping[str, float]] = None,
    temperature: Optional[float] = None,
    precipitation: Optional[float] = None,
) -> pd.DataFrame:
    """The methane, tonnes a year, of *tonnes_by_year* sent to a site nobody recorded.

    One column for each degradable waste type (:data:`BY_TYPE_COLUMNS`), and
    ``total``, their sum. The arguments are :func:`methane_at_no_known_site`'s.
    """
    # One spelling of the country for every lookup below: type, region and mix.
    iso3 = _country_code(iso3)
    years = pd.RangeIndex(MODEL_START_YEAR, MODEL_END_YEAR + 1)
    tonnes = pd.to_numeric(pd.Series(tonnes_by_year, dtype=object), errors="coerce")
    tonnes.index = pd.to_numeric(pd.Series(tonnes.index), errors="coerce").to_numpy()
    tonnes = tonnes[tonnes.index.notna()]
    tonnes.index = tonnes.index.astype(int)
    tonnes = tonnes.groupby(level=0).sum().reindex(years).astype(float).fillna(0.0).clip(lower=0.0)
    if not (tonnes > 0).any():
        return pd.DataFrame(0.0, index=years, columns=list(BY_TYPE_COLUMNS))

    mix = _mix(waste_fractions, iso3)
    type_index = site_type_index(iso3, income_id)
    fractions = pd.DataFrame([mix.to_numpy()] * len(years), index=years, columns=list(WASTE_TYPES))
    # decision: decay-rate-from-climate
    ks, _ = compute_singapore_k(fractions, temperature, precipitation, advanced_baseline=True)
    components = WasteTypeSet(DEGRADABLE_TYPES)
    landfill = {
        "open_date": MODEL_START_YEAR,
        "close_date": MODEL_END_YEAR,
        "ks": {w: getattr(ks, w) for w in components},
        "waste_mass_df": pd.DataFrame({w: tonnes * mix[w] for w in WASTE_TYPES}, index=years),
        # decision: mcf-by-type-and-depth
        "mcf": pd.Series(mcf_for_site(type_index, None), index=years),
        "gas_capture_efficiency": pd.Series(0.0, index=years),
        # decision: oxidation
        "oxidation_factor": pd.Series(OX_NO_CAPTURE[SITE_TYPE_NAMES[type_index]], index=years),
        "flaring": None,
    }
    model = SWEET(
        city_instance_attrs={"components": components},
        city_params_dict={"year_of_data_pop": None, "growth_rate_historic": None, "growth_rate_future": None},
        landfill_instance_attrs=landfill,
    )
    _, emissions, _, _ = model.estimate_emissions2()
    methane = emissions.reindex(index=years, columns=list(BY_TYPE_COLUMNS)).fillna(0.0)
    return methane * CH4_DENSITY_KG_PER_M3 / 1000.0


def methane_at_no_known_site(
    tonnes_by_year: Mapping[int, float] | pd.Series,
    *,
    iso3: Optional[str],
    income_id: Optional[str] = None,
    waste_fractions: Optional[Mapping[str, float]] = None,
    temperature: Optional[float] = None,
    precipitation: Optional[float] = None,
) -> pd.Series:
    """The methane, tonnes a year, of *tonnes_by_year* sent to a site nobody recorded.

    Args:
        tonnes_by_year: The waste that reached no known site, tonnes by year. A year
            not given, blank or negative sends nothing.
        iso3: The city's country, ISO 3166 alpha-3, in either case. It sets the site
            type, and the mix when *waste_fractions* is blank.
        income_id: The country's World Bank income group, as the caller holds it
            (``site_type_defaults.landfill_is_default``).
        waste_fractions: The city's waste mix, waste type to share; the country's
            default mix when blank.
        temperature: The city's mean temperature, degrees C. Blank is SWEET's
            unknown climate.
        precipitation: The city's mean precipitation, mm a year. Blank is SWEET's
            unknown climate.

    Returns:
        Tonnes of methane emitted in each model year, ``MODEL_START_YEAR`` to
        ``MODEL_END_YEAR``, after oxidation.
    """
    return methane_at_no_known_site_by_type(
        tonnes_by_year,
        iso3=iso3,
        income_id=income_id,
        waste_fractions=waste_fractions,
        temperature=temperature,
        precipitation=precipitation,
    )["total"].rename("ch4_metric_tonnes")

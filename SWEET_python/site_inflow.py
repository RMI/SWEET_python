"""Waste arriving at a disposal site that the city did not send it.

A city-level ADST run shares the city's landfilled residual out across the
city's own sites: ``landfill_split_timeline`` is *fractions that must sum to
1.0* (``advanced_dst_city._validate_shares``), so every ton at every site came
from the city by construction. Real sites are not like that. A regional
landfill takes waste from neighbouring municipalities, from private haulers,
from a catchment the baseline never describes -- and the operator knows the
gate total, not this city's share of it.

So a site may state ``accepted_waste_mass``: everything crossing its weighbridge
in a year, from every source. Whatever that exceeds the city's own allocation is
modeled as a second stream at the same site, or the part of it the caller says
comes from elsewhere (``other_waste_mass``). A total *below* the city's
allocation caps it: the site takes no more than its total, and the rest of the
city's share goes to other landfills (``site_intake``).

Two things then have to be true, and this module is arranged so that both are
structural facts about the code rather than arithmetic that happens to come out
right.

**Other cities' waste does not move the city's emissions.** A city is
answerable for the waste it generates, wherever that waste ends up; a
neighbour's waste is the neighbour's inventory. ``City.sum_landfill_emissions``
sums ``.emissions`` over every entry of ``parameters.landfills`` -- so the
surplus landfills built here are never put in that list. Nothing about the
city's total is recomputed, re-derived or carefully cancelled: it is the same
expression over the same objects, and the test asserts frame equality rather
than a tolerance. (A cap does move the city's emissions, and should: the
city's waste it turns away is buried at other landfills, which may be a
different kind of site.)

**A site's total is its streams, summed exactly.** Deposited mass enters the
first-order-decay kernel once and multiplicatively (``model_v2``:
``ch4_produce = ks_values * L_0[waste] * waste_masses * exp_term * mcf_values``)
and every step after it -- capture, flare, oxidation, the unit conversion -- is
a mass-independent factor. ``E(0)`` is exactly ``0.0``. So emissions superpose,
measured at ~1e-16 relative, and "the city's share of this site's methane" is a
physical quantity rather than an allocation convention somebody had to invent
and defend.

That invariant needs every stream at a site to agree on every parameter but its
mass, which is why the surplus twin is built from the city stream's own kwargs
dict rather than a copy of it. Note what is *not* on that list: composition.
``k`` is computed once per variant from the city's generated mix
(``advanced_dst_city`` around the ``decomposition_rates`` call) and handed
identically to every landfill, so a stream's own mix moves only its
per-component deposited masses -- which the kernel is linear in. Two streams at
one site with entirely different mixes still superpose exactly.

So the surplus carrying the city's post-diversion residual composition is a
**modelling default, not a numerical requirement**. It is the default because it
is the defensible reading of a gate observation -- a landfill's intake is
residual in character whoever sent it, since somebody's diversion happened
upstream of it -- and because the user has no second composition to hand. A
later PR can let a site state its own mix for the surplus, and
``residual_composition`` is the one function it has to replace.

(The 27.2% figure quoted in PR #785 is about blending two mixes into a *single*
kernel run, where one ``k`` has to stand for both. That is not what happens
here: each stream gets its own ``Landfill`` and its own pass.)

The other way to get this wrong is to skip the second kernel run and attribute
by tonnage: ``city tons / site tons * site total``. That is wrong whenever the
city's share moves over time, because this year's emissions come from decades of
deposit cohorts each with their own split -- measured at up to 28% error for a
site with a growing neighbour, and in a direction that looks entirely plausible.
Each stream gets its own ``Landfill`` and its own pass through the kernel.

Why the functions here are free functions rather than ``Landfill`` methods: the
package already separates a landfill's construction from its definition --
``dst_common.build_landfill`` builds a :class:`~SWEET_python.landfill.Landfill`
from a different module and leaves the caller to assign ``waste_mass_df``. This
follows that convention rather than growing either ``landfill.py`` or the
9,000-line ``city_params.py``.
"""

from typing import NamedTuple, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict

from SWEET_python.city_params import City, CustomError
from SWEET_python.constants import GWP100_CH4
from SWEET_python.landfill import Landfill

__all__ = [
    "SiteEmissions",
    "SiteIntake",
    "residual_composition",
    "site_intake",
    "surplus_masses",
    "adopt_city_params",
    "emission_frames",
]


class SiteEmissions(BaseModel):
    """One site's methane, split by whose waste produced it.

    Each frame is years x the model's degradable components plus ``total``, in
    **tons of methane per year** -- the same units and the same conversion
    ``City.sum_landfill_emissions`` applies to the city's own figure, so the two
    outputs can be read side by side.

    ``city`` is the share the city's own headline total is built from; ``other``
    is waste that reached the gate from outside the baseline, and is an all-zero
    frame rather than ``None`` for the ordinary site, so no caller has to
    special-case it.
    """

    city: pd.DataFrame
    other: pd.DataFrame
    total: pd.DataFrame

    model_config = ConfigDict(arbitrary_types_allowed=True)


def residual_composition(
    residual: pd.DataFrame, fractions: pd.DataFrame
) -> pd.DataFrame:
    """Per-year component shares of what the city is left to bury; rows sum to 1.

    The mix the surplus is given. This is the single place that decision is
    made, and the one function a later "a site states its own mix" PR replaces
    -- nothing downstream of it assumes the two streams at a site agree, because
    ``k`` is city-wide and they superpose whether they agree or not.

    Not the *generated* mix. Composting and anaerobic digestion draw only on
    organics and recycling only on recyclables, so the residual differs from
    what the city generates in shape and not merely in scale; splitting a
    gate-observed tonnage by the generated mix overstates its degradable half
    and with it the methane.

    ``fractions`` is the fallback for a year the city buries nothing, which
    would otherwise be 0/0. It must be the city's composition **as shares**, not
    as masses: a year in which the city generates nothing has an all-zero mass
    frame, so a mass fallback is no fallback at all -- it leaves every share at
    zero and the surplus is then deposited as nothing. That is not a hypothetical
    tidy-up. A site taking regional waste while the city it belongs to collects
    none yet is an ordinary shape, and it silently lost every ton of it.
    """
    totals = residual.sum(axis=1)
    shares = residual.div(totals, axis=0)

    empty = totals <= 0
    if empty.any():
        fallback_totals = fractions.sum(axis=1)
        fallback = fractions.div(fallback_totals.where(fallback_totals > 0), axis=0)
        shares.loc[empty, :] = fallback.loc[empty, :]

    return shares.fillna(0.0)


class SiteIntake(NamedTuple):
    """What one site takes in each year, and what it turns away, in tons.

    All three are measured at the *gate*, before combustion and before the
    open/close window, because that is where a stated total is measured: a
    site that burns its intake still accepted all of it.
    """

    #: The city's waste the site takes.
    city: pd.Series
    #: Waste from outside this baseline: other cities, private haulers.
    other: pd.Series
    #: The city's allocation the site has no room for. The caller sends it to
    #: other landfills.
    overflow: pd.Series


def site_intake(
    allocated: pd.Series,
    stated: pd.Series,
    *,
    can_overflow: bool,
    stated_other: Optional[pd.Series] = None,
) -> SiteIntake:
    """Split a site's stated total into the city's waste and everyone else's.

    ``allocated`` is what the city's shares send the site; ``stated`` is the
    site's total, NaN in a year it states none. ``stated_other`` is the part of
    that total from outside the city, where the caller states it, NaN (or
    ``None`` throughout) where it doesn't.

    **The site takes no more than its total.** The city's waste here is its
    allocation, capped at the room the total leaves it. Whatever the city's
    shares send beyond that is ``overflow``, which the caller routes to other
    landfills: a site receives what it receives, and a share the user typed
    doesn't make it bigger. Where the request has nowhere to route it
    (``can_overflow`` is false, no other landfills), the site takes the city's
    whole allocation, as it did before stated totals capped anything.

    **Waste from elsewhere** (``other``) is ``stated_other`` where it is
    stated, up to the total, and the city's room is what is left of the total.
    Elsewhere it is whatever the total exceeds the allocation by, so the room
    is the whole total; a total at or below the allocation is then none.

    Each variant is read on its own: a total is what the site receives in that
    variant. A caller whose plan changes the city's waste, and who wants other
    cities to keep their baseline tonnage, states the plan's total moved by
    that change and states those cities' tonnage as ``stated_other`` --
    WasteMAP's advanced DST does (``siteGateTonsForYear``). Then a tonne the
    city diverts is a tonne the site no longer receives rather than room a
    neighbour fills, and a plan that sends a full site more of the city's
    waste sends the rest on rather than pushing the neighbours' waste out.

    A year with no stated total takes exactly the allocation and nothing else,
    so a series stated for only some years caps only those.
    """
    has_total = stated.notna()
    other = (stated - allocated).clip(lower=0.0).where(has_total, 0.0)
    room = stated
    if stated_other is not None:
        held = has_total & stated_other.notna()
        held_tons = stated_other.clip(lower=0.0).clip(upper=stated)
        other = other.where(~held, held_tons)
        room = stated.where(~held, stated - held_tons)
    if can_overflow:
        city = allocated.where(~has_total, allocated.clip(upper=room)).clip(lower=0.0)
    else:
        city = allocated.copy()
    overflow = (allocated - city).clip(lower=0.0)
    return SiteIntake(city=city, other=other, overflow=overflow)


def surplus_masses(
    surplus: pd.Series, composition: pd.DataFrame
) -> pd.DataFrame:
    """The surplus tonnage split by component, at the city's residual mix."""
    return composition.mul(surplus, axis=0)


def adopt_city_params(source: Landfill, *surplus: Landfill) -> None:
    """Give the surplus landfills their site's own ``city_params_dict``.

    ``CityParameters.repopulate_attr_dicts`` pushes a freshly dumped parameter
    dict onto every landfill in ``parameters.landfills`` just before the engine
    runs. The surplus landfills are deliberately not in that list -- that list is
    what the city's total is summed over -- so they miss that pass, and would
    otherwise decay against whatever dict they were constructed with.

    Copying the object off the site's city-stream landfill, rather than
    rebuilding it, is what makes them exactly equal: two streams at one site
    must agree on every non-mass parameter or they do not superpose, and an
    equality that has to be maintained by hand is one that will eventually drift.

    Mirrors all three attributes ``repopulate_attr_dicts`` sets, not just the
    first. The other two only exist once a landfill has run, which a surplus
    stream has not yet -- but copying one of three is the kind of near-miss that
    survives a refactor and then stops being harmless.
    """
    for landfill in surplus:
        landfill.city_params_dict = source.city_params_dict
        if hasattr(landfill, "model"):
            landfill.model.city_params_dict = source.city_params_dict
            landfill.model.landfill_instance_attrs = landfill.model_dump()


def require_linear(landfill: Landfill) -> None:
    """Refuse to split a site whose emissions are not linear in deposited mass.

    ``Landfill.doing_fancy_ox`` is hardcoded ``False`` and its body derives an
    oxidation factor from one year's available methane and then clips it three
    times -- genuinely nonlinear in mass. Everything here assumes it stays off:
    with it on, two streams at a site stop superposing and "the city's share"
    silently becomes an allocation convention rather than a measurement, with no
    error and no visible symptom.

    So this raises rather than warns, and it is a runtime check rather than a
    test: the flag is an attribute anybody can set, and a test only fails for
    whoever runs the suite.
    """
    if getattr(landfill, "doing_fancy_ox", False):
        raise CustomError(
            "nonlinear_oxidation",
            "This site uses CALMIM oxidation, whose emissions are not linear in "
            "deposited mass, so its waste cannot be split by source.",
        )


def emission_frames(
    city_stream: Landfill, surplus_stream: Optional[Landfill]
) -> SiteEmissions:
    """One site's emissions, split by whose waste produced them."""
    require_linear(city_stream)
    city = _to_tons_ch4(city_stream.emissions)

    if surplus_stream is None or surplus_stream.emissions is None:
        other = city * 0.0
    else:
        # Both streams were built on the same open year, so the kernel gave them
        # the same index -- but reindex rather than trust it, because a silent
        # NaN here would read as a plausible number downstream.
        other = _to_tons_ch4(surplus_stream.emissions).reindex(
            index=city.index, columns=city.columns, fill_value=0.0
        )

    return SiteEmissions(city=city, other=other, total=city + other)


def _to_tons_ch4(emissions: pd.DataFrame) -> pd.DataFrame:
    """m^3 of methane to tons of it, the way the city's own total is converted.

    ``City.sum_landfill_emissions`` converts to tons of CO2e and then divides by
    ``GWP100_CH4`` (28), which lands back on tons of methane. Reproduced rather
    than simplified so that a per-site figure and the city figure it has to
    reconcile with pass through identical arithmetic -- including the same
    rounding.
    """
    return emissions.map(City.convert_methane_m3_to_ton_co2e) / GWP100_CH4

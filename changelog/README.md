# SWEET_python Changelog

All notable changes to **SWEET_python** are documented here. SWEET_python is a
Python port of the methane-emissions portions of the US EPA's Solid Waste
Emissions Estimation Tool (SWEET) — a first-order-decay model of landfill
emissions. It is the modeling library that the WasteMAP backend API depends on,
and this folder tracks notable changes to it.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Entries are filed by **calendar month**: each file covers the changes merged in
one month and is named `YYYY-MM.md`.

## Releases and this changelog

SWEET's releases are git tags named `sweet/YYYY.MM.N`, cut from `main` by the
Release workflow (see the [README](../README.md#releases)). A release and these
files do different jobs:

- **A GitHub Release's notes** are generated when the release is cut: the pull
  requests merged since the previous release, and a link to that month's file
  here. Nobody writes them by hand.
- **The monthly files** keep the human-written entries: what changed, why, and
  what it does to the numbers. Write the entry in the pull request that makes the
  change, under the month it merges in, whichever release ends up shipping it.

A release's link points at its month's file as of the release's commit, so it
shows the month up to that release. Entries are not grouped by release.

## Entries

Newest first:

- [2026-12](2026-12.md) — a site's dated rows can give its gas collection efficiency for the years it did not report (`gas_collection_efficiency_fill`), in place of carrying the nearest report into them; Climate TRACE sets it to the average capture a GHGRP site's emissions and metered gas imply (no output change until a caller sets it); `am-waste-flow` takes `main` through `sweet/2026.12.1`, so the advanced DSTs no longer oxidise the gas a flare misses, burn no metal or glass, and model 15 °C when a request sends no temperature (model-output change)
- [2026-11](2026-11.md) — incineration burns only waste that burns: metal and glass the city does not recycle are landfilled, and a share above the burnable waste left is cut to it (London's 2025 methane −21.6%, all 32 incinerating cities −3.6%; model-output change); the city model sends a controlled-dumpsite share to a fourth disposal bucket, with a dump's MCF (0.6) and a controlled dump's oxidation (0.05; 0.10 and 45% capture under "add gas capture"), instead of dropping it and rescaling the other shares; a city sending 40% to controlled dumps and 60% to open dumps was modelled as 100% open dump (no output change until a caller passes the share); `defaults_2019` keeps generated and disposed country mixes apart, each row with its source: the 28 EU countries' generated mixes from the European Reference Model (2015), and national inventories' disposed mixes (no output change: nothing reads them yet); the advanced DSTs (`dst_common.apply_window`, `advanced_dst_city._accepting_mask`) take a site's waste in its close year, as SWEET#112 made the rule elsewhere; each closed site gains a year of waste (model-output change); the city-level advanced DST can split other landfills' share and methane by why they hold the waste (before a listed site opens, after it closes, unassigned)
- [2026-10](2026-10.md) — Indonesia sizes its waste from its own IPCC per-capita row instead of the South-Eastern Asia default, 2.4× higher (model-output change); a site with no recorded type is guessed by Climate TRACE's rule (income, region and named countries) in every SWEET path, moving 55 countries' unknown sites from open dump to sanitary landfill in the site tool (model-output change); gas collection efficiency and oxidation follow a site's reports year by year on rows that carry their year, and a modelled site keeps its measured efficiency (no output change on current data); `load_csv_new` normalizes a city's composition as the other loaders do, so WasteMAP's city DST runs for São Paulo (99%) and Brasília (87%), whose every scenario it rejected as "Invalid waste fractions"; the city DST of Brazil's precomputed cities scales by 100 ÷ their published sum (Brasília +14.9%, most −0.1%), and the no-change scenario reproduces the baseline (model-output change); a Custom Location city models landfill methane in every country: in 31 (Southern Asia, South-Eastern Asia and Southern Africa, which have no regional disposal row, plus Canada, Germany and Switzerland, whose rows are all zeros) its disposal split was (0, 0, 0), so its landfills took none of its waste; it now gets the cities table's split for a city with no landfill data (model-output change); the City DST's "move waste to existing gas capture" slider changes a city's emissions; it computed a new split and never applied it to the landfills, so every setting returned the no-change scenario for the 7 cities with a live slider (its arithmetic also scaled the shares without capture up, not down) (model-output change); the City DST's "add gas capture" lever applies the oxidation it sets (0.22 for the landfill it fits with gas capture, 0.1 for the dumpsite it converts) instead of resetting both to the no-capture defaults at the end of `implement_dst_changes_simple_v1_5`; its results fall another 10–13% after the implementation year, a city that landfills everything from −60% to −65.3% against no change in 2040 (model-output change); a Custom Location in Kosovo builds: SWEET looks a country up in its own table before asking pycountry, which has no Kosovo, so Kosovo's code XKX no longer raises "Country 'XKX' not found." (WasteMAP answered 500), and the name "Kosovo" no longer resolves to Serbia, which the site tool's prefill for a point in Kosovo returned (model-output change for a country given by name); a blank or junk country is not found instead of being modelled as another country (`""` was the UK, `"None"` Italy), and the site tool's prefill finds the country for a point in Turkey, both Congos and eight more places, and says so for a point in none, where it crashed (model-output change for a point in Sint Maarten); a city with no waste figure of its own generates waste at its country's per-capita default, instead of having that default moved a second time as if it described 2019; the 39 such cities in WasteMAP's cities table change by −8% to +54% (model-output change); a city-level advanced DST site can state its own decay rate (`k_override`) and oxidation rate (`oxidation_override`, used as stated, with null years handed back to the model), and `run_advanced_dst_city_defaults` reports the rates the model uses where a site states none; requests without them are unchanged
- [2026-09](2026-09.md) — A disposal site can accept waste the city did not send it (`accepted_waste_mass`), modelled as a second stream at the same site, with per-site emissions returned split into the city's share and the rest; the city's own total is untouched by construction. WasteMAP's site tool, city tool and Custom Location grow waste with the country's UN population year by year, as Climate TRACE does; big cities keep their own UN city rates (model-output change); model output frames get one fixed waste-type column order instead of a per-process one (a `set` fed the ordering, and Python randomizes set iteration per process), moving values in the last bit only, where a sum runs across the reordered columns; City DST's diversion sum stops passing pandas a keyword pandas is removing, which would have broken the model path on pandas 4 behind a misleading `AttributeError` (no output change); annual model no longer charges a flare's inefficiency twice (a hardcoded 2% slip stacked on the `flaring` destruction efficiency), so it agrees with the monthly model again and a site with gas capture emits ~3.5% less (model-output change); `gas_capture_efficiency` bounded to [0, 1], where an out-of-range value used to produce negative emissions silently; one methane density constant instead of two 9.1% apart
- [2026-08](2026-08.md) — Single-site adst gains optional `depth` (deep-dump MCF bump) and `k_override` (caller-supplied decomposition rate) inputs, restoring the last two site-DST levers; `/sdst` flaring efficiency reaches the model again after a variable-name bug silently forced flare destruction to 0.98; annual model applies cover oxidation by emission year not deposit year, fixing biocover having no effect on closed landfills (WasteMAP #719); `City.sdst_v1_5` custom-site path holds the scenario equal to the baseline before the implementation year even when composition changes (was back-dating the new composition onto pre-implementation deposits) (model-output change); MCF consolidated into a new `SWEET_python.mcf` module and both dump types moved to the IPCC uncategorised-SWDS 0.6 (open dumps up from 0.4, controlled dumps down from 0.7), with a supplied depth now selecting the deep/shallow category (model-output change)
- [2026-07](2026-07.md) — All ten waste types eligible for combustion (metal/glass/other added); methane-only model treats combustion as landfill diversion (model-output change)
- [2026-06](2026-06.md) — New single-site and city-level ADST modeling modules, min-cost max-flow rewrite of the city DST diversion allocator, physical-k fix for cold/dry sites, no more spurious negative food-waste mass
- [2026-05](2026-05.md) — SDST models from a landfill's actual open year (1950–2050), Central Asia/Afghanistan disposal-default fix, auto-Jira issue tooling, professional-comment cleanup
- [2026-04](2026-04.md) — SDST baseline/scenario oxidation hardening against pandas dtype bugs, new PM2.5/PM10 particulate emissions from flared methane
- [2026-03](2026-03.md) — TRACE pipeline integration for the City model: caller-supplied weather, weather-lookup retries, waste-window/reference-year fixes
- [2026-02](2026-02.md) — Singapore (Wang et al. 2024) k-value subpackage, hardened data-file/credential loading for Climate TRACE and Azure, pd.NA gas-capture crash fix
- [2026-01](2026-01.md) — City-parameter loaders realigned with TRACE data, advanced DST per-scenario growth, biocover oxidation floors, new-landfill open/close windowing

## Categories

Each entry groups changes under the standard Keep a Changelog headings. Only
headings with content are shown:

- **Added** — new features, models, modules, or capabilities.
- **Changed** — changes to existing behaviour, modeling, or structure.
- **Deprecated** — features still present but slated for removal.
- **Removed** — features, dependencies, or artifacts that were deleted.
- **Fixed** — bug fixes.
- **Security** — vulnerability fixes or hardening.

## Conventions

- Each bullet links to the pull request (`#NN`) or, where no PR exists, the
  commit it came from.
- Jira ticket references (e.g. `WP-NNN`) are preserved where they appear in the
  source history.
- Entries reference the public repository at
  <https://github.com/RMI/SWEET_python>.

## Adding a new entry

1. If a file for the current month does not exist, copy the heading structure
   from the most recent month and name it `YYYY-MM.md`.
2. Add your change under the appropriate category heading, newest items at the
   top, with a link to the merging PR.
3. Add (or update) the month's line in the **Entries** list above.

> **Note:** The entries for January–June 2026 were reconstructed from the git
> history of the repository and may be less granular than entries written at
> merge time. Going forward, update the relevant month's file as part of each
> PR.

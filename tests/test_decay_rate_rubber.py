"""Rubber counts as non-degradable in the decay-rate composition on every path.

`_compute_kc` bins a waste mix into slow-degrading, fast-degrading and non-degradable
shares and reads the composition factor kc from a lookup. Three branches counted rubber
as non-degradable. The branch that samples the mix in 2000, which Climate TRACE's sites
take, left it out of every share. A mix of 24% non-degradable plus 2% rubber then read
as 24%, one bin lower than the 26% it is.
"""

import pandas as pd
import pytest

from SWEET_python.class_defs import WasteFractions
from SWEET_python.singapore_k.singapore_k import _build_lookup_array, _compute_kc

LOOKUP = _build_lookup_array()

# 24% slow (wood), 50% fast (food), 24% "other" and 2% rubber: non-degradable is 26%,
# bin 2. Leaving rubber out reads 24%, bin 1, and a different kc.
WITH_RUBBER = {
    "food": 0.50, "green": 0.0, "wood": 0.24, "paper_cardboard": 0.0, "textiles": 0.0,
    "plastic": 0.0, "metal": 0.0, "glass": 0.0, "rubber": 0.02, "other": 0.24,
}
AS_OTHER = {**WITH_RUBBER, "rubber": 0.0, "other": 0.26}


def _kc(mix, branch):
    if branch == "trace_reported":
        return _compute_kc(pd.Series(mix), LOOKUP, False, False, True)[0]
    if branch == "advanced_dst":
        wf = WasteFractions(**mix)
        return _compute_kc({"baseline": wf, "scenario": wf}, LOOKUP, False, True, False)[0]["baseline"]
    year = 2000 if branch == "advanced_baseline" else 2025
    frame = pd.DataFrame({k: [v] for k, v in mix.items()}, index=[year])
    return _compute_kc(frame, LOOKUP, branch == "advanced_baseline", False, False)[0]


def test_the_example_mix_crosses_a_bin_when_rubber_is_dropped():
    assert LOOKUP[1, 4, 2] != LOOKUP[1, 4, 1]


@pytest.mark.parametrize("branch", ["trace_reported", "advanced_dst", "advanced_baseline", "city"])
def test_rubber_reads_as_non_degradable(branch):
    assert _kc(WITH_RUBBER, branch) == _kc(AS_OTHER, branch) == LOOKUP[1, 4, 2]

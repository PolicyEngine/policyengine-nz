"""Working for Families helpers on unusual inputs (issue #27).

Today's formulas pass the helpers none of these inputs, except a 32-bit
parameter value, which a reform row changed in memory can hold.
"""

import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.working_for_families import (
    _checked,
    add_cents,
    best_start_sums,
    cents_by_family,
    check_counts,
    credit_sums,
    finite_parts,
    stored,
)

CENT = Fraction(1, 100)
# 7 days of this many children could sum to 2**53 + 3.
TOO_MANY = 2**53 // 7 + 1


def test_the_smallest_int64_sums_exactly_beside_an_empty_family():
    family = SimpleNamespace(count=2, members_entity_id=np.array([0, 0]))
    cents = np.array([-(2**63), -1], dtype=np.int64)
    with np.errstate(all="raise"):
        assert cents_by_family(family, cents).tolist() == [-(2**63) - 1, 0]


def test_narrow_and_mixed_sign_integers_add_exactly():
    with np.errstate(all="raise"):
        narrow = add_cents(np.array([127], np.int8), np.array([1], np.int8))
        mixed = add_cents(np.array([-1], np.int64), np.array([2**53 + 3], np.uint64))
    assert narrow.tolist() == [128]
    # NumPy adds a signed and an unsigned 64-bit integer as 64-bit floats,
    # which would give 2**53 + 4.
    assert mixed.tolist() == [2**53 + 2]


@pytest.mark.parametrize("given", [list, np.array], ids=["sequence", "array"])
def test_stored_divides_each_finite_numerator(given):
    values = stored(given([100, math.inf, math.nan]), 100).tolist()
    assert values[:2] == [1, math.inf] and math.isnan(values[2])


def test_a_sequence_keeps_an_integer_above_2_to_the_53():
    # 2**54 + 2**30 + 1 is just above halfway between two 32-bit floats. A
    # 64-bit float would hold it as 2**54 + 2**30, which is halfway and rounds
    # to the even 2**54.
    values = stored([2**54 + 2**30 + 1, math.inf], 1).tolist()
    assert values == [2**54 + 2**31, math.inf]


def test_a_float_numerator_halfway_between_32_bit_floats_rounds_to_even():
    assert stored(np.array([2.0**24 + 1]), 1).tolist() == [2**24]


def test_a_numerator_of_minus_zero_keeps_its_sign():
    zero = stored([-0.0, math.inf], 100).tolist()[0]
    assert zero == 0 and math.copysign(1, zero) == -1


@pytest.mark.parametrize("shape", [(5,), (1, 5), (5, 1)])
def test_finite_parts_keeps_the_shape_and_reads_numpy_floats(shape):
    counts = np.array(
        [3, 2**70, np.float32("inf"), np.float32("nan"), -math.inf], dtype=object
    ).reshape(shape)
    finite, infinite, missing = finite_parts(counts)
    assert finite.shape == infinite.shape == missing.shape == shape
    assert finite.ravel().tolist() == [3, 2**70, 0, 0, 0]
    assert infinite.ravel().tolist() == [False, False, True, False, False]
    assert missing.ravel().tolist() == [False, False, False, True, False]


def test_finite_parts_keeps_a_finite_float_count():
    finite, infinite, missing = finite_parts(np.array([2.5], dtype=object))
    assert finite.tolist() == [2.5]
    assert not infinite.any() and not missing.any()


def _family_tax_credit_with_eldest_child_row(value):
    """Return the 2026-27 Family Tax Credit with the eldest-child row holding value.

    Core's Parameter.update rejects a 32-bit scalar, so the row changes in
    memory. The parent earns $30,000, below the threshold, and the child is 8.
    """
    system = NewZealandTaxBenefitSystem()
    wff = system.parameters.gov.ird.working_for_families
    eldest = wff.family_tax_credit_rates.rates.eldest_child
    eldest.update(start="2026-04-01", value=0.01)
    row = next(row for row in eldest.values_list if row.instant_str == "2026-04-01")
    row.value = value
    situation = {
        "people": {
            "parent": {"age": {"2027": 35}, "employment_income": {"2027": 30_000}},
            "child": {"age": {"2027": 8}},
        },
        "families": {"family": {"parents": ["parent"], "children": ["child"]}},
        "households": {"household": {"members": ["parent", "child"]}},
    }
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    return float(simulation.calculate("family_tax_credit", "2027")[0])


def test_the_32_bit_float_nearest_a_cent_pays_one_cent():
    cent = np.float32("0.01")
    assert _checked("eldest_child", cent, 10**15, CENT) == float(cent)
    with np.errstate(all="raise"):
        ftc = _family_tax_credit_with_eldest_child_row(cent)
    # One cent, stored in 32 bits.
    assert ftc == float(np.float32(0.01))


def test_the_next_32_bit_float_raises_the_error_that_names_the_parameter():
    above = np.nextafter(np.float32("0.01"), np.float32(1))
    with pytest.raises(ValueError, match="eldest_child"):
        _family_tax_credit_with_eldest_child_row(above)


def test_a_16_bit_value_nearest_a_cent_passes():
    cent = np.float16(0.01)
    assert _checked("amount", cent, 10**15, CENT) == float(cent)
    with pytest.raises(ValueError, match="amount"):
        _checked("amount", np.nextafter(cent, np.float16(1)), 10**15, CENT)


def test_counts_must_sum_below_2_to_the_53():
    check_counts(np.array([[2**53 - 1]]), np.full((1, 7), TOO_MANY - 1))
    with pytest.raises(ValueError, match=r"2\*\*53"):
        check_counts(np.array([[2**53]]))
    with pytest.raises(ValueError, match=r"2\*\*53"):
        check_counts(np.full((1, 7), TOO_MANY))


def _credit_sums(ftc_children, iwtc_children):
    starts = np.zeros((1, 7), dtype=bool)
    starts[:, 0] = True
    zeros = np.zeros(7)
    return credit_sums(starts, ftc_children, iwtc_children, np.zeros(1), *[zeros] * 6)


def _best_start_sums(exempt, abatable):
    zeros = np.zeros(7)
    return best_start_sums(exempt, abatable, np.zeros(1), zeros, zeros, zeros)


@pytest.mark.parametrize("sums", [_credit_sums, _best_start_sums])
@pytest.mark.parametrize("position", [0, 1])
def test_each_sum_of_children_checks_both_counts(sums, position):
    ones = np.ones((1, 7), dtype=np.int64)
    counts = [ones, ones]
    sums(*counts)
    counts[position] = np.full((1, 7), TOO_MANY, dtype=np.int64)
    with pytest.raises(ValueError, match=r"2\*\*53"):
        sums(*counts)

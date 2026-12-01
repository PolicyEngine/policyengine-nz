"""Working for Families helpers on unusual inputs (issue #27).

Today's formulas pass the helpers none of these inputs, except a 16- or
32-bit parameter value, which a reform row changed in memory can hold.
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
    credit_sums,
    exact_counts,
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
        reversed_mixed = add_cents(
            np.array([2**53 + 3], np.uint64), np.array([-1], np.int64)
        )
    assert narrow.tolist() == [128] and narrow.dtype == np.int64
    # NumPy adds a signed and an unsigned 64-bit integer as 64-bit floats,
    # which would give 2**53 + 4.
    assert mixed.tolist() == reversed_mixed.tolist() == [2**53 + 2]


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
    exact_counts(np.array([[2**53 - 1]]), np.full((1, 7), TOO_MANY - 1))
    with pytest.raises(ValueError, match=r"2\*\*53"):
        exact_counts(np.array([[2**53]]))
    with pytest.raises(ValueError, match=r"2\*\*53"):
        exact_counts(np.full((1, 7), TOO_MANY))
    with pytest.raises(ValueError, match=r"2\*\*53"):
        exact_counts(np.array([-(2**53)]))
    with pytest.raises(ValueError, match=r"2\*\*53"):
        exact_counts(np.array([[-(2**53), 0]]))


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


def _nearest_float32(exact):
    """Return the 32-bit float nearest an exact positive number, ties to even."""
    guess = np.float32(float(exact))
    candidates = (
        guess,
        np.nextafter(guess, np.float32(np.inf)),
        np.nextafter(guess, np.float32(0)),
    )
    return float(
        min(
            candidates,
            key=lambda value: (
                abs(Fraction(float(value)) - exact),
                int(np.array(value).view(np.uint32)) % 2,
            ),
        )
    )


def test_stored_keeps_mains_results_for_other_denominators():
    assert stored([100], -100).tolist() == [-1.0]
    assert stored([100], np.int64(100)).tolist() == [1.0]
    assert stored(np.array([100]), 2.5).tolist() == [40.0]


@pytest.mark.parametrize("denominator", [1, 3, -100, np.int64(100), 2.5, 2**60 + 1])
@pytest.mark.parametrize(
    "numerators",
    [[0, 1, -7, 2**24 + 1], [2.0**53 - 1, -0.0, 12.5]],
    ids=["ints", "floats"],
)
def test_a_sequence_and_an_array_give_the_same_bits(numerators, denominator):
    from_sequence = stored(numerators, denominator)
    from_array = stored(np.array(numerators), denominator)
    assert from_sequence.tobytes() == from_array.tobytes()


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")
def test_a_matrix_divides_like_an_array():
    result = stored(np.matrix([[100, 200]]), 100)
    assert type(result) is np.ndarray and result.tolist() == [[1.0, 2.0]]


def test_zeros_and_infinities_take_the_sign_of_the_quotient():
    values = stored([0, -0.0, math.inf, math.nan], -100).tolist()
    assert [math.copysign(1, value) for value in values[:3]] == [-1, 1, -1]
    assert values[2] == -math.inf and math.isnan(values[3])
    # An integer zero divides as a Fraction when the denominator is not whole.
    assert math.copysign(1, stored([0], -2.5)[0]) == -1


@pytest.mark.parametrize("denominator", [0, 0.0, math.inf, math.nan, "100"])
def test_a_denominator_must_be_a_finite_number_other_than_zero(denominator):
    with pytest.raises(ValueError, match="denominator"):
        stored([100], denominator)


def test_a_numerator_must_be_a_number():
    with pytest.raises(ValueError, match="numerators"):
        stored(["100"], 1)


@pytest.mark.parametrize("beside", [[], [math.inf]], ids=["alone", "beside infinity"])
def test_narrow_floats_divide_exactly(beside):
    with np.errstate(all="raise"):
        third = stored(np.array([1, *beside], np.float16), 3)[0]
        small = stored(np.array([1, *beside], np.float32), 2**24 + 1)[0]
        tiny = stored(np.array([1, *beside], np.float16), 100_000)[0]
    assert third == _nearest_float32(Fraction(1, 3))
    assert small == _nearest_float32(Fraction(1, 2**24 + 1)) == 2.0**-24 - 2.0**-48
    assert tiny == _nearest_float32(Fraction(1, 100_000))


def test_a_finite_float_numerator_divides_exactly():
    # Dividing by the 64-bit float nearest the denominator would give
    # 1.9472962617874146.
    exact = Fraction(18014398509482132, 9250979582092683)
    assert stored([18014398509482132.0], 9250979582092683).tolist() == [
        _nearest_float32(exact)
    ]


ABOVE_2_TO_THE_53 = 75097107174575305


@pytest.mark.parametrize(
    "numerators, denominator",
    [
        (np.array([ABOVE_2_TO_THE_53]), 0.3),
        ([Fraction(ABOVE_2_TO_THE_53, 2**10)], 0.3),
        (np.array([4503599627370533.0]), 9250979582092683),
    ],
    ids=["integer above 2**53", "fraction", "denominator above 2**53"],
)
def test_a_value_that_is_not_a_64_bit_float_divides_exactly(numerators, denominator):
    # Rounding the integer, the fraction or the denominator to 64 bits before
    # dividing gives the next 32-bit float.
    numerator = Fraction(np.array(numerators, dtype=object).item())
    exact = numerator / Fraction(denominator)
    rounded = float(numerator) / float(denominator)
    assert float(np.float32(rounded)) != _nearest_float32(exact)
    assert stored(numerators, denominator).tolist() == [_nearest_float32(exact)]


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= 52, reason="long double has 64 bits here"
)
def test_a_wider_float_becomes_the_nearest_64_bit_float_first():
    # 1 + 2**-24 + 2**-60 lies just above the midpoint between 1 and the next
    # 32-bit float. Its nearest 64-bit float is that midpoint, which rounds to
    # even, as stored's docstring says.
    wide = np.longdouble(1) + np.longdouble(2) ** -24 + np.longdouble(2) ** -60
    assert wide != np.longdouble(1 + 2**-24)
    assert stored(np.array([wide]), 1).tolist() == [1.0]
    assert finite_parts(np.array([wide], dtype=object))[0].tolist() == [1 + 2**-24]


def test_a_quotient_just_below_a_32_bit_midpoint_rounds_down():
    # In 64 bits the quotient is the midpoint between 1 + 2**-23 and 1 + 2**-22.
    exact = Fraction(2**54 + 3 * 2**30, 2**54 + 1)
    assert stored([float(2**54 + 3 * 2**30)], 2**54 + 1).tolist() == [
        _nearest_float32(exact)
    ]
    assert _nearest_float32(exact) == 1 + 2.0**-23


def test_the_32_bit_overflow_midpoint_rounds_to_infinity():
    assert stored([float(2**128 - 2**103)]).tolist() == [math.inf]


def test_integers_near_the_32_bit_overflow_midpoint_take_the_quotients_sign():
    # The 64-bit float nearest 2**128 - 2**103 - 1 is the midpoint itself.
    top = 2**128 - 2**103
    largest = float(np.finfo(np.float32).max)
    assert stored([top, top - 1, 1, 0], -1).tolist() == [
        -math.inf,
        -largest,
        -1.0,
        -0.0,
    ]
    assert math.copysign(1, stored([0], -1)[0]) == -1


def test_unsigned_and_float_cents_sum_exactly_beside_an_empty_family():
    family = SimpleNamespace(count=2, members_entity_id=np.array([0, 0]))
    with np.errstate(all="raise"):
        unsigned = cents_by_family(family, np.array([2**53 + 1, 1], np.uint64))
        floats = cents_by_family(family, np.array([2.0**53, 1.0]))
    assert unsigned.tolist() == [2**53 + 2, 0]
    assert floats.tolist() == [2**53 + 1, 0]


def test_booleans_add_as_integers():
    with np.errstate(all="raise"):
        both = add_cents(np.array([True]), np.array([True]))
        held = add_cents(
            np.array([2**63 - 1], dtype=object),
            np.array([np.bool_(True)], dtype=object),
        )
    assert both.tolist() == [2] and both.dtype == np.int64
    assert held.tolist() == [2**63]


def _sum_of(helper, *values):
    if helper == "add_cents":
        return add_cents(*(np.array([value], dtype=object) for value in values))[0]
    family = SimpleNamespace(count=1, members_entity_id=np.zeros(len(values), int))
    return cents_by_family(family, np.array(values, dtype=object))[0]


@pytest.mark.parametrize("helper", ["add_cents", "cents_by_family"])
def test_a_huge_integer_beside_infinities_and_nan(helper):
    assert _sum_of(helper, 10**350, 1) == 10**350 + 1
    assert _sum_of(helper, 10**350, math.inf) == math.inf
    assert _sum_of(helper, 10**350, -math.inf) == -math.inf
    assert math.isnan(_sum_of(helper, 10**350, math.inf, -math.inf))
    assert math.isnan(_sum_of(helper, 10**350, math.nan, math.inf))


@pytest.mark.parametrize(
    "cents",
    [np.array([1.5]), np.array([1.5], dtype=object), [Fraction(1, 2)], ["1"]],
    ids=["float", "object", "fraction", "text"],
)
def test_cents_must_be_whole_numbers(cents):
    family = SimpleNamespace(count=1, members_entity_id=np.array([0]))
    with pytest.raises(ValueError, match="whole numbers"):
        cents_by_family(family, cents)
    with pytest.raises(ValueError, match="whole numbers"):
        add_cents(cents, np.array([1]))


def test_finite_parts_keeps_a_sequences_integers_exact():
    finite, infinite, missing = finite_parts([2**53 + 1, math.inf])
    assert finite.tolist() == [2**53 + 1, 0]
    assert infinite.tolist() == [False, True] and not missing.any()


def test_finite_parts_gives_python_numbers():
    held = np.array([np.uint64(2**63 + 1), np.bool_(True), True], dtype=object)
    finite = finite_parts(held)[0].tolist()
    assert finite == [2**63 + 1, True, True]
    assert [type(value) for value in finite] == [int, bool, bool]


def test_only_a_rows_own_counts_add_together():
    # Each row sums to 2**52, below 2**53, though the largest count times
    # two days, and the two rows together, reach it.
    sparse = np.array([[2**52, 0], [2**52, 0]])
    assert exact_counts(sparse)[0].tolist() == sparse.tolist()
    total, denominator = best_start_sums(
        sparse[:1],
        np.zeros((1, 2), np.int64),
        np.zeros(1),
        np.ones(2),
        *[np.zeros(2)] * 2,
    )
    assert total.tolist() == [2**52 * 100] and denominator == 100 * 365


def test_counts_keep_their_shape_and_need_a_day_axis():
    no_rows, no_days = exact_counts(
        np.zeros((0, 7), np.int64), np.zeros((1, 0), np.int64)
    )
    assert no_rows.shape == (0, 7) and no_days.shape == (1, 0)
    assert exact_counts(np.array([2**53 - 1]))[0].tolist() == [2**53 - 1]
    with pytest.raises(ValueError, match="day axis"):
        exact_counts(np.int64(1))


@pytest.mark.parametrize("count", [2.5, math.inf, math.nan, "1"])
def test_counts_must_be_whole_numbers(count):
    with pytest.raises(ValueError, match="whole numbers"):
        exact_counts(np.array([[count, 0]], dtype=object))


def test_core_counts_stay_as_they_are_and_others_become_64_bit():
    core = np.array([[0, 1, 2]], np.int32)
    assert exact_counts(core)[0] is core
    others = [
        np.array([[-(2**31)]], np.int32),
        np.array([[1]], np.int16),
        np.array([[1]], np.uint64),
        np.array([[True]]),
        np.array([[2.0]]),
        np.array([[1]], dtype=object),
    ]
    for counts in others:
        signed = exact_counts(counts)[0]
        assert signed.dtype == np.int64 and signed.tolist() == counts.tolist()


def _paid_credit_sums(ftc_children, iwtc_children):
    starts = np.zeros((1, 7), dtype=bool)
    starts[:, 0] = True
    amounts = np.full(7, 100.0)
    zeros = np.zeros(7)
    return credit_sums(
        starts, ftc_children, iwtc_children, np.zeros(1), *[amounts] * 4, zeros, zeros
    )


def test_unsigned_counts_give_the_signed_results():
    # No child for the Family Tax Credit and one for a paid week of the
    # In-Work Tax Credit: subtracting a child or three would wrap if unsigned.
    ftc = np.zeros((1, 7), np.int64)
    iwtc = np.ones((1, 7), np.int64)
    with np.errstate(all="raise"):
        signed = _paid_credit_sums(ftc, iwtc)
        unsigned = _paid_credit_sums(ftc.astype(np.uint64), iwtc.astype(np.uint64))
    assert [part.tolist() for part in unsigned[:5]] == [
        part.tolist() for part in signed[:5]
    ]
    assert signed.iwtc.tolist() == [10_000 * 365]


def test_whole_float_counts_sum_exactly():
    exempt = np.array([[2**24, 1]], np.float32)
    total, _ = best_start_sums(
        exempt, np.zeros((1, 2), np.int64), np.zeros(1), np.ones(2), *[np.zeros(2)] * 2
    )
    assert total.tolist() == [(2**24 + 1) * 100]


def test_a_32_bit_value_with_a_step_of_1_must_be_whole():
    assert _checked("age_limit", np.float32(1), 1_200, 1) == 1
    with pytest.raises(ValueError, match="age_limit"):
        _checked("age_limit", np.float32(1.25), 1_200, 1)

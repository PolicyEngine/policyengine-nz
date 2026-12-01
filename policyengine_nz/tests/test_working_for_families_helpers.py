"""Working for Families helpers on unusual inputs (issue #27).

Today's formulas pass the helpers none of these inputs, except a 16- or
32-bit parameter value, which a reform row changed in memory can hold.
"""

import math
import struct
from collections import UserList
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.working_for_families import (
    _checked,
    _quotient,
    add_cents,
    best_start_sums,
    cents_by_family,
    credit_sums,
    exact_counts,
    finite_parts,
    stored,
    whole,
)

CENT = Fraction(1, 100)
LARGEST_FLOAT32 = float(np.finfo(np.float32).max)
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
    # Python cannot print an integer this large in full.
    with pytest.raises(
        ValueError, match=r"at least 2\*\*16609 in a row, which reaches 2\*\*53"
    ):
        exact_counts([[Decimal("1e5000")]])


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
    """Return the 32-bit float nearest an exact positive number, ties to even.

    The number must lie below the 32-bit overflow midpoint, 2**128 - 2**103.
    """
    with np.errstate(all="ignore"):
        guess = np.float32(float(exact))
        candidates = [
            value
            for value in (
                guess,
                np.nextafter(guess, np.float32(np.inf)),
                np.nextafter(guess, np.float32(0)),
            )
            if np.isfinite(value)
        ]
    return float(
        min(
            candidates,
            key=lambda value: (
                abs(Fraction(float(value)) - exact),
                int(np.array(value).view(np.uint32)) % 2,
            ),
        )
    )


def test_the_reference_rounding_raises_no_floating_point_error():
    smallest = float(np.nextafter(np.float32(0), np.float32(1)))
    with np.errstate(all="raise"):
        assert _nearest_float32(Fraction(LARGEST_FLOAT32)) == LARGEST_FLOAT32
        assert _nearest_float32(Fraction(smallest)) == smallest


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


@pytest.mark.parametrize(
    "denominator", [-100, Fraction(-100, 3)], ids=["64-bit", "exact"]
)
def test_zeros_and_infinities_take_the_sign_of_the_quotient(denominator):
    # No 64-bit float holds -100/3, so each value divides on the exact path.
    values = stored([0, -0.0, math.inf, math.nan], denominator).tolist()
    assert [math.copysign(1, value) for value in values[:3]] == [-1, 1, -1]
    assert values[2] == -math.inf and math.isnan(values[3])
    # Both paths give the same stored bits for NaN.
    beside_a_fraction = stored([math.nan, Fraction(1, 3)], -100)[:1]
    assert beside_a_fraction.tobytes() == stored([math.nan], -100).tobytes()


@pytest.mark.parametrize("denominator", [Fraction(100, 3), Fraction(-100, 3)])
def test_the_exact_quotient_keeps_a_nans_bits(denominator):
    # A negative NaN with a payload in its lowest bit. _quotient keeps every
    # bit; stored's 32-bit result keeps the sign and drops that bit.
    bits = 0xFFF8000000000001
    nan = struct.unpack("<d", struct.pack("<Q", bits))[0]
    quotient = _quotient(nan, denominator)
    assert struct.unpack("<Q", struct.pack("<d", quotient))[0] == bits


def _bits(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _nan(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


@pytest.mark.parametrize("path", ["64-bit", "exact"])
@pytest.mark.parametrize("denominator", [100, -100])
@pytest.mark.parametrize(
    "given, kept",
    [
        # The lowest payload bit does not fit in 32 bits; the 30th does.
        (0x7FF8000000000001, 0x7FF8000000000000),
        (0xFFF8000000000001, 0xFFF8000000000000),
        (0x7FF8000020000000, 0x7FF8000020000000),
        (0xFFF8000020000000, 0xFFF8000020000000),
    ],
)
def test_a_stored_nan_keeps_its_sign_and_the_payload_bits_32_bits_hold(
    given, kept, denominator, path
):
    numerators = [_nan(given)] + ([Fraction(1, 3)] if path == "exact" else [])
    assert _bits(stored(numerators, denominator)[0]) == kept


@pytest.mark.parametrize("path", ["64-bit", "exact"])
@pytest.mark.parametrize("denominator", [100, -100])
@pytest.mark.parametrize("text", ["NaN", "-NaN", "sNaN", "-sNaN7", "NaN12"])
def test_a_decimal_nan_keeps_its_sign(text, denominator, path):
    value = Decimal(text)
    numerators = [value] + ([Fraction(1, 3)] if path == "exact" else [])
    result = stored(numerators, denominator)[0]
    assert math.isnan(result)
    assert math.copysign(1, result) == (-1 if value.is_signed() else 1)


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
def test_a_wider_float_is_held_exactly():
    # 1 + 2**-24 + 2**-60 lies just above the midpoint between 1 and the next
    # 32-bit float, and its nearest 64-bit float is that midpoint.
    one = np.longdouble(1)
    above = one + np.ldexp(one, -24) + np.ldexp(one, -60)
    tiny = one + np.ldexp(one, -60)
    assert above != one + np.ldexp(one, -24)
    assert stored(np.array([above]), 1).tolist() == [1 + 2.0**-23]
    assert finite_parts(np.array([tiny], dtype=object))[0].tolist() == [
        Fraction(2**60 + 1, 2**60)
    ]
    # A denominator, a numerator past 64-bit range, and whole or fractional
    # cents and counts.
    over = Fraction(2**24 + 3, 2**24) / Fraction(*tiny.as_integer_ratio())
    assert stored([Fraction(2**24 + 3, 2**24)], tiny).tolist() == [
        _nearest_float32(over)
    ]
    assert stored([0], np.ldexp(one, -1075)).tolist() == [0.0]
    assert stored(np.array([np.ldexp(one, 1024)]), 2.0**1023).tolist() == [2.0]
    assert add_cents(np.array([one * 2**53 + 1]), [0]).tolist() == [2**53 + 1]
    with pytest.raises(ValueError, match="whole numbers"):
        add_cents(np.array([tiny]), [0])
    with pytest.raises(ValueError, match="whole numbers"):
        exact_counts(np.array([[tiny]]))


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


NEAR_TOP = 2**52 - 2**27 - 1
TOP_DIVISOR = (2**52 - 1) * 2.0**-128


@pytest.mark.parametrize(
    "numerators",
    [np.array([NEAR_TOP]), np.array([float(NEAR_TOP), math.inf]), [NEAR_TOP]],
    ids=["integer array", "float array beside infinity", "sequence"],
)
@pytest.mark.parametrize("sign", [1, -1])
def test_a_quotient_just_below_the_32_bit_overflow_midpoint_stays_finite(
    numerators, sign
):
    # In 64 bits the quotient is the midpoint, 2**128 - 2**103, whose upper
    # neighbour is infinite; the exact quotient lies just below it.
    exact = Fraction(NEAR_TOP) / Fraction(TOP_DIVISOR)
    assert float(exact) == 2**128 - 2**103 and exact < 2**128 - 2**103
    with np.errstate(all="raise"):
        values = stored(numerators, sign * TOP_DIVISOR).tolist()
    assert values[0] == sign * LARGEST_FLOAT32
    assert values[1:] == [sign * math.inf] * (len(values) - 1)


MIDPOINT = 2**128 - 2**103


@pytest.mark.parametrize(
    ("numerators", "denominator"),
    [([NEAR_TOP, Fraction(1, 3)], TOP_DIVISOR), ([3 * MIDPOINT - 1], 3)],
    ids=["fraction", "integer"],
)
@pytest.mark.parametrize("sign", [1, -1])
def test_the_exact_paths_keep_a_quotient_below_the_midpoint_finite(
    numerators, denominator, sign
):
    # Neither list takes the 64-bit path: one holds a Fraction, the other an
    # integer above 2**53. Each first quotient lies just below the midpoint.
    assert Fraction(numerators[0]) / Fraction(denominator) < MIDPOINT
    with np.errstate(all="raise"):
        values = stored(numerators, sign * denominator).tolist()
    assert values[0] == sign * LARGEST_FLOAT32


def test_a_quotient_that_underflows_or_overflows_raises_no_floating_point_error():
    with np.errstate(all="raise"):
        assert stored(np.array([2.0**-1022]), 2**53).tolist() == [0.0]
        assert stored(np.array([1.0]), math.ulp(0.0)).tolist() == [math.inf]


def test_more_exact_denominators_and_boundaries():
    assert stored(np.array([1]), Fraction(-1, 3)).tolist() == [-3.0]
    # Each quotient is just past the midpoint between 0 and 2**-149.
    assert stored([2**60 + 1, -(2**60 + 1)], 2**210).tolist() == [
        2.0**-149,
        -(2.0**-149),
    ]
    # Rounding this integer and this denominator to 64 bits gives 1 - 2**-24.
    assert stored(np.array([2**53 + 2**25 - 7]), 2**53 + 9 * 2**25 + 2).tolist() == [
        1.0
    ]
    # No 64-bit float holds 2**1100.
    assert stored([2**1100], 2**1100).tolist() == [1.0]


def test_decimals_are_held_exactly():
    with np.errstate(all="raise"):
        assert stored([Decimal("1.25")], 1).tolist() == [1.25]
        assert stored([1], Decimal(2)).tolist() == [0.5]
        values = stored(
            [Decimal("-0"), Decimal("-Infinity"), Decimal("sNaN")], 1
        ).tolist()
        assert math.copysign(1, values[0]) == -1 and values[1] == -math.inf
        assert math.isnan(values[2])
        # A 64-bit float would hold 2**53 + 1 as 2**53.
        assert add_cents([Decimal(2**53 + 1)], [0]).tolist() == [2**53 + 1]
        family = SimpleNamespace(count=1, members_entity_id=np.array([0]))
        assert cents_by_family(family, [Decimal(3)]).tolist() == [3]
        finite, infinite, missing = finite_parts(
            [Decimal("Infinity"), Decimal("NaN"), Decimal(2)]
        )
        assert exact_counts([[Decimal(2), 1]])[0].tolist() == [[2, 1]]
    assert finite.tolist() == [0, 0, 2]
    assert infinite.tolist() == [True, False, False]
    assert missing.tolist() == [False, True, False]
    with pytest.raises(ValueError, match="whole numbers"):
        add_cents([Decimal("1.5")], [0])


@pytest.mark.parametrize(
    "values",
    [
        np.array([1], dtype="datetime64[ns]"),
        np.array([1], dtype="timedelta64[ns]"),
        np.array([np.datetime64(1, "ns")], dtype=object),
        np.array([np.timedelta64(1, "ns")], dtype=object),
    ],
    ids=["dates", "durations", "held dates", "held durations"],
)
def test_dates_and_durations_are_not_numbers(values):
    for helper in (
        stored,
        lambda v: add_cents(v, [1]),
        lambda v: exact_counts(v.reshape(1, -1)),
        finite_parts,
    ):
        with pytest.raises(ValueError):
            helper(values)


@pytest.mark.parametrize("kind", ["datetime64[ns]", "timedelta64[ns]", "int64"])
def test_dates_and_durations_inside_a_sequence_are_not_numbers(kind):
    # NumPy would turn these dates and durations into integers.
    row = np.array([1], dtype=kind)
    held = np.array([Decimal(2)], dtype=object)

    class ArrayLike:
        def __array__(self, dtype=None, copy=None):
            return row

    calls = {
        "stored": (lambda: stored([row]), [[1.0]]),
        "stored UserList": (lambda: stored(UserList([row])), [[1.0]]),
        "stored array-like": (lambda: stored([ArrayLike()]), [[1.0]]),
        "add_cents": (lambda: add_cents([row], [[1]]), [[2]]),
        "add_cents array-like": (lambda: add_cents([ArrayLike()], [[1]]), [[2]]),
        "finite_parts": (lambda: finite_parts([row])[0], [[1]]),
        "finite_parts UserList": (lambda: finite_parts(UserList([row]))[0], [[1]]),
        "exact_counts rows": (lambda: exact_counts([row, held])[0], [[1], [2]]),
        "exact_counts UserList": (
            lambda: exact_counts(UserList([row, held]))[0],
            [[1], [2]],
        ),
        "exact_counts nested": (lambda: exact_counts(([row],))[0], [[[1]]]),
        "exact_counts values": (lambda: exact_counts([[row[0]]])[0], [[1]]),
    }
    for name, (call, expected) in calls.items():
        if kind == "int64":
            assert call().tolist() == expected, name
        else:
            with pytest.raises(ValueError, match="numbers"):
                call()


class _FloatTwo(float):
    def __float__(self):
        return 2.0


class _IntTwo(int):
    def __float__(self):
        return 2.0


@pytest.mark.parametrize("value", [_FloatTwo(1.0), _IntTwo(1)], ids=["float", "int"])
def test_a_number_subclass_divides_as_the_number_it_holds(value):
    # NumPy converts a subclass with its own __float__.
    assert stored([value]).tolist() == [1.0]
    assert stored([value, Fraction(1, 3)]).tolist()[0] == 1.0


class _FloatOverrides(float):
    def __float__(self):
        return 2.0

    def __truediv__(self, other):
        return 2.0

    def as_integer_ratio(self):
        return (2, 1)


class _IntOverrides(int):
    def __float__(self):
        return 2.0

    def __truediv__(self, other):
        return 2.0

    def as_integer_ratio(self):
        return (2, 1)


@pytest.mark.parametrize(
    "value",
    [
        _FloatOverrides(1.0),
        _FloatOverrides(-0.0),
        _FloatOverrides(math.inf),
        _FloatOverrides(-math.inf),
        _FloatOverrides(math.nan),
        _FloatOverrides(-math.nan),
        _IntOverrides(1),
        _IntOverrides(-3),
    ],
    ids=["1.0", "-0.0", "inf", "-inf", "nan", "-nan", "int 1", "int -3"],
)
@pytest.mark.parametrize("denominator", [1, -100, Fraction(100, 3)])
def test_a_subclass_with_its_own_arithmetic_divides_as_the_number_it_holds(
    value, denominator
):
    plain = float.__float__(value) if isinstance(value, float) else int.__int__(value)
    expected = stored([plain], denominator).tobytes()
    assert stored([value], denominator).tobytes() == expected
    assert stored(np.array([value], dtype=object), denominator).tobytes() == expected
    beside = stored([value, Fraction(1, 3)], denominator)[:1]
    assert beside.tobytes() == expected


class _ClaimsDates(np.ndarray):
    @property
    def dtype(self):
        return np.dtype("datetime64[ns]")


class _ClaimsIntegers(np.ndarray):
    @property
    def dtype(self):
        return np.dtype("int64")


def test_an_array_subclass_is_checked_as_the_array_it_holds():
    numbers = np.array([1]).view(_ClaimsDates)
    dates = np.array([1], dtype="datetime64[ns]").view(_ClaimsIntegers)
    for given in (numbers, [numbers], UserList([numbers])):
        assert stored(given).tolist() in ([1.0], [[1.0]])
    for given in (dates, [dates], UserList([dates])):
        with pytest.raises(ValueError, match="numbers"):
            stored(given)
        with pytest.raises(ValueError, match="numbers"):
            exact_counts(given)


@pytest.mark.parametrize("kind", ["datetime64[ns]", "timedelta64[ns]", "int64"])
@pytest.mark.parametrize("beside", [[], [1]], ids=["alone", "beside a number"])
def test_an_array_held_in_one_slot_is_not_a_number(kind, beside):
    # np.array would read the items of an array held alone, as integers for
    # dates.
    cents = np.empty(1 + len(beside), dtype=object)
    cents[0] = np.array([1], dtype=kind)
    cents[1:] = beside
    ones = [1] * len(cents)
    family = SimpleNamespace(count=1, members_entity_id=np.zeros(len(cents), int))
    for given in (cents, [cents]):
        with pytest.raises(ValueError, match="numbers"):
            stored(given)
        with pytest.raises(ValueError, match="numbers"):
            finite_parts(given)
        with pytest.raises(ValueError, match="whole numbers"):
            exact_counts(given)
    with pytest.raises(ValueError, match="whole numbers"):
        add_cents(cents, ones)
    with pytest.raises(ValueError, match="whole numbers"):
        cents_by_family(family, cents)
    cents[0] = 2
    assert add_cents(cents, ones).tolist() == [3] + [2] * len(beside)
    assert cents_by_family(family, cents).tolist() == [2 + len(beside)]


def test_a_zero_dimensional_sum_is_an_array():
    for first, second in [(np.array(1), np.array(2)), (np.array(1.0), np.array(2.0))]:
        total = add_cents(first, second)
        assert type(total) is np.ndarray and total.shape == ()
        assert total.tolist() == 3
    assert add_cents(np.array(1.0), np.array(math.inf)).tolist() == math.inf
    assert math.isnan(add_cents(np.array(math.inf), np.array(-math.inf)).tolist())


def test_cents_keep_each_operand_and_family_apart():
    with np.errstate(all="raise"):
        typed = add_cents(np.array([2**63 - 1]), np.array([1]))
        crossed = add_cents([[1.0], [math.inf]], [[2, 3]])
        first_nan = add_cents([math.nan], [1])
        both_infinite = add_cents([math.inf], [math.inf])
        family = SimpleNamespace(count=3, members_entity_id=np.array([0, 1]))
        families = cents_by_family(family, np.array([math.inf, -math.inf]))
    assert typed.tolist() == [2**63]
    assert crossed.tolist() == [[3, 4], [math.inf, math.inf]]
    assert math.isnan(first_nan[0]) and both_infinite.tolist() == [math.inf]
    assert families.tolist() == [math.inf, -math.inf, 0]


def test_an_integer_is_whole_exactly():
    # Rounding 2**53 + 1 to a 64-bit float gives 2**53.
    assert whole(2**53 + 1, 1, int)
    assert whole(2**53 + 1, CENT, int)
    # A step of 1 as a float is held exactly too.
    assert whole(2**53 + 1, 1.0, int)
    assert whole(2**53 + 1, np.float32(1), int)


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
        narrow = add_cents(np.array([127], np.int8), np.array([True]))
    assert both.tolist() == [2] and both.dtype == np.int64
    assert held.tolist() == [2**63]
    assert narrow.tolist() == [128]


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


@pytest.mark.parametrize(
    "rows", [[["1", "2"]], [[b"1", b"2"]], [[1, "2"]]], ids=["text", "bytes", "mixed"]
)
def test_rows_of_text_are_not_counts(rows):
    # NumPy reads these rows as an array of text, which exact_counts rejects
    # before it reads any count.
    with pytest.raises(ValueError, match="must be numbers; got an array of"):
        exact_counts(rows)


def test_core_counts_stay_as_they_are_and_others_become_64_bit():
    core = np.array([[0, 1, 2]], np.int32)
    assert exact_counts(core)[0] is core
    # Subtracting three children from int32.min + 3 cannot wrap.
    lowest = np.array([[-(2**31) + 3]], np.int32)
    assert exact_counts(lowest)[0] is lowest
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

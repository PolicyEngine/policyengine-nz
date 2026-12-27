"""Tax-year dates, dated parameter reads and exact sums for Working for Families.

Period N is the tax year from 1 April N - 1 to 31 March N, so period 2025
covers 1 April 2024 to 31 March 2025. Only a year that starts on 1 January
names a tax year.

The credits read each rate, amount and threshold on every day of the tax year
and weight each value by the days it applies (or, for the In-Work Tax Credit,
by the whole weeks that end on those days). A reform of one of them dated 1
January N therefore changes the last 90 days of tax year N (91 in a leap year).
The section MB 11 child income exemption and the Best Start age limit are read
on 1 April. The Best Start cohort rule is read at the birth date and expected
due date of each child who has days in the tax year under the age limit, and
the first-year exemption at the birth date of each such child whom the cohort
rule makes eligible and who is under one on one of those days. A caregiver's
dates, and those of a child for whom a rule could change nothing, are not read.

Every amount, threshold and exemption must be a whole number of cents from 0 to
$10**15, every rate must be from 0 to 1, and Best Start's age limit must be a
whole number of months up to 1,200, and the two Best Start birth-date rules must
be true or false. Each value must have an exact type, such as int or float,
and not a subclass. A reform value that breaks these rules raises an error that
names the parameter if it applies on a day the formulas read: any day of the
tax year for a rate, amount or threshold (amounts A and B included, although
only the days that end whole weeks weight them), 1 April for the exemption and
the age limit, and a date read for the birth-date rules, as above. The checks
convert a NumPy value to a Python number exactly before comparing it, so a
value of any precision, a signalling NaN included, gets the same checks.

Inputs are read through entity_values, which turns a signalling NaN into a
quiet one, so an amount that is not a number is NaN throughout and raises no
error under errstate(invalid="raise").

The formulas round each income and threshold to the nearest cent, add incomes
in whole cents, and count, prorate, abate and floor in exact integers and
fractions. They round each result once, to the nearest 32-bit value, which
Core stores unchanged.

This module needs only numpy, so its functions take arrays and populations
rather than model variables.
"""

import math
import numbers
import re
from collections import namedtuple
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from fractions import Fraction

import numpy as np

# Income Tax Act 2007, section MC 3: a person must be 16 or older to qualify.
MINIMUM_CAREGIVER_AGE = 16
# Sections MD 3, MD 13, MG 2 and MG 3 prorate by days ÷ 365.
DAYS_DIVISOR = 365
# Section MD 10 prorates by weekly periods ÷ 52.
WEEKS_DIVISOR = 52
# A dollar in these parts holds a cent ÷ 365 and a cent ÷ 52 exactly.
YEAR_PARTS = 100 * DAYS_DIVISOR * WEEKS_DIVISOR
# Section MD 10(3)(c): children is at least 3.
IWTC_MINIMUM_CHILDREN = 3
# Section MC 9(3) and YA 1 "child": 16th and 18th birthdays, in months.
SIXTEEN_YEARS = 16 * 12
EIGHTEEN_YEARS = 18 * 12
ONE_YEAR = 12
ISO_DATE = re.compile("[0-9]{4}-[0-9]{2}-[0-9]{2}")
# The largest amount, threshold or exemption, in dollars, and the largest rate.
MAX_AMOUNT = 10**15
MAX_RATE = 1
# The largest Best Start age limit, in months.
MAX_MONTHS = 1_200
CENT = Fraction(1, 100)
# Below 2**40 dollars, an amount times 100 in 64 bits is within a hundredth of a
# cent of its exact value, so rounding it finds the nearest whole cent.
CENT_LIMIT = 2.0**40
# Core stores model values in 32 bits. An exact value this large or larger,
# the midpoint between the largest 32-bit float and 2**128, rounds to infinity.
FLOAT32_TOP = 2**128 - 2**103
# Every whole number below this fits a 64-bit float exactly (see exact_counts).
COUNT_LIMIT = 2**53
# NumPy's kinds of boolean, signed and unsigned integer arrays.
INTEGER_KINDS = "biu"
# The array kinds that hold numbers: booleans, integers, floats and objects.
NUMBER_KINDS = "biufO"

# A reform's rate, amount or threshold must have one of these exact types.
# The checks compare a value's type with each by identity, so no method of
# the value's class or metaclass runs, and convert a NumPy value to a
# Python int or float, exactly, first.
NUMPY_INTEGERS = tuple(np.dtype(code).type for code in "bBhHiIlLqQ")
NUMPY_FLOATS = tuple(np.dtype(code).type for code in "efdg")
REAL_TYPES = (int, float, *NUMPY_INTEGERS, *NUMPY_FLOATS)
# Ages are clipped to this many years either side of zero before a birth date
# is imputed, which keeps the date arithmetic in 64 bits. Any age beyond it
# gives the same results as the limit: on every day of every tax year the model
# holds, a person that old is an adult, and one with an age that negative is
# not yet born.
AGE_LIMIT = 10**6
# An error prints a rejected value of one of these exact types: Python's
# scalars and NumPy's booleans, integers and floating-point numbers. It
# describes any other value in fixed words.
PRINTED_TYPES = (
    bool,
    float,
    str,
    np.bool_,
    *{np.dtype(code).type for code in "bBhHiIlLqQefdg"},
)
CONTAINER_DESCRIPTIONS = ((list, "a list"), (tuple, "a tuple"), (dict, "a mapping"))

Credits = namedtuple("Credits", "ftc iwtc abatement net_ftc net_iwtc denominator")


def tax_year(period):
    """Return the first day of the tax year and the day after its last day."""
    start = period.start
    if start.day != 1 or start.month != 1:
        raise ValueError(
            "Working for Families periods are years that start on 1 January, "
            f"each the tax year ending that March; got {period}"
        )
    first = date(start.year - 1, 4, 1)
    return (
        np.datetime64(first, "D"),
        np.datetime64(date(first.year + 1, 4, 1), "D"),
    )


def tax_year_days(period):
    """Return every day of the tax year."""
    first, end = tax_year(period)
    return np.arange(first, end, dtype="datetime64[D]")


def entity_values(population, name, period):
    """Return a variable's values, one for each member of the population.

    Core keeps the shape an input was set with, so an input given as a column
    of one value per row comes back as a column. Return it flat, and raise an
    error that names the variable for any other shape.

    Core also keeps a signalling NaN, which NumPy reports as an invalid value
    when it widens or rounds it. Return a quiet NaN in its place, which means
    the same and raises nothing.
    """
    values = population(name, period)
    shape = np.shape(values)
    if shape == (population.count, 1):
        values = values[:, 0]
    elif shape != (population.count,):
        raise ValueError(
            f"{name} must hold one value for each {population.entity.key}; "
            f"got an array of shape {shape}"
        )
    if values.dtype.kind == "f":
        missing = np.isnan(values)
        if missing.any():
            values = np.where(missing, values.dtype.type(math.nan), values)
    return values


def _rows(parameter):
    return sorted(parameter.values_list, key=lambda row: row.instant_str)


def daily_values(parameter, days, maximum=MAX_AMOUNT, step=CENT):
    """Return the value a dated parameter has on each day.

    Check each value that applies on one of the days before using it. Raise an
    error for a day before the parameter's first value, for a day on which a
    reform has removed the value, and for a value that is not a number, is
    below 0 or above the maximum or, unless step is None, is other than the
    stored value nearest to a whole number of steps (cents by default; see
    whole for the steps it supports). A value that applies on none of the
    days is not read.
    """
    values = np.full(len(days), np.nan)
    rows = _rows(parameter)
    for row, after in zip(rows, rows[1:] + [None]):
        applies = days >= np.datetime64(row.instant_str, "D")
        if after is not None:
            applies &= days < np.datetime64(after.instant_str, "D")
        if applies.any() and row.value is not None:
            values[applies] = _checked(parameter.name, row.value, maximum, step)
    if np.isnan(values).any():
        missing = days[np.isnan(values)][0]
        raise ValueError(f"{parameter.name} has no value on {missing}")
    return values


def _checked(name, value, maximum, step):
    """Return a parameter's value as a float, or raise an error that names it.

    The value must have one of the exact types in REAL_TYPES. A subclass could
    compare or convert to something other than its value, so it is rejected
    before any of its methods run. The checks compare the value as a Python
    number (see _number).
    """
    number = _number(value)
    if (
        number is None
        or not 0 <= number <= maximum
        or (step is not None and not whole(number, step, type(value)))
    ):
        steps = "" if step is None else f" in steps of {float(step):g}"
        raise ValueError(
            f"{name} must be a number from 0 to {maximum:,}{steps}; got {_shown(value)}"
        )
    return float(number)


def _number(value):
    """Return a value of an exact type in REAL_TYPES as a Python int or float.

    A NumPy integer becomes the int it holds. A NumPy floating-point number
    becomes the float it holds, or None if a float cannot hold it exactly (a
    NaN included), so no comparison runs in the value's own precision. Any
    other value gives None. The type checks use identity alone, since a
    membership test could run a metaclass's own hash or comparison.
    """
    kind = type(value)
    if kind is int or kind is float:
        return value
    if any(kind is integer for integer in NUMPY_INTEGERS):
        return int(value)
    if any(kind is real for real in NUMPY_FLOATS):
        with np.errstate(all="ignore"):
            number = float(value)
            exact = bool(kind(number) == value)
        return number if exact else None
    return None


def _shown(value):
    """Return a rejected value as text of at most 80 characters.

    A value whose type is exactly int, float, bool, str, or a NumPy boolean,
    integer or floating-point number prints itself, cut at 80 characters, and
    an integer of more than 256 bits gives its size instead. Any other value, a
    subclass or container included, gets a fixed description, so this runs none
    of the value's own methods.
    """
    kind = type(value)
    if kind is int:
        bits = int.bit_length(value)
        if bits > 256:
            return f"an integer of {bits} bits"
        text = int.__repr__(value)
    elif any(kind is printed for printed in PRINTED_TYPES):
        text = kind.__repr__(value)
    else:
        for container, description in CONTAINER_DESCRIPTIONS:
            if kind is container:
                return description
        return "a value of another type"
    return text if len(text) <= 80 else f"{text[:77]}..."


def daily_rates(parameter, days):
    """Return a dated rate on each day, which must be from 0 to 1."""
    return daily_values(parameter, days, MAX_RATE, None)


def whole(value, step, kind=float):
    """Return whether a value is the stored value nearest a whole number of steps.

    The value is the Python number that a value of type kind holds (see
    _number). whole compares an integer exactly. For a float, the nearest
    whole number of steps is rounded to a 64-bit float and then to a NumPy
    floating-point kind, so the 32-bit float nearest a cent passes, and the
    two are compared as Python numbers. whole holds the step exactly, and it
    must be CENT, exactly a hundredth, or 1 (as an int, a float or another
    number), the steps the formulas use; the float 0.01 is not a cent. For those, rounding twice gives the nearest 16- or 32-bit value: a
    value of either kind from 2**21 up is a whole number of quarters, so its
    nearest whole number of cents is the value itself, and below that a whole
    number of cents or steps never lies within a 64-bit rounding of a point
    halfway between two such values unless it is that point. For some other
    steps, rounding twice gives the farther of the two values nearest a whole
    number of steps.
    """
    if not isinstance(step, (int, Fraction)):
        step = Fraction(_python_number(step))
    if isinstance(value, int):
        return round(Fraction(value) / step) * step == value
    nearest = float(round(Fraction(float(value)) / step) * step)
    if any(kind is real for real in NUMPY_FLOATS):
        with np.errstate(all="ignore"):
            nearest = float(kind(nearest))
    return nearest == value


def parameter_cents(value):
    """Return an amount as the nearest whole number of cents."""
    return round(Fraction(float(value)) / CENT)


def values_at_dates(parameter, dates):
    """Return a true-or-false parameter's value at each date.

    A date before the parameter's first value, or an empty date, gives False.
    Only a value that applies on one of the dates is read, and it must be
    exactly True or False, as a Python or NumPy boolean. Any other value, and a
    date on which a reform has removed the value, raises an error that names
    the parameter.
    """
    result = np.zeros(len(dates), dtype=bool)
    rows = _rows(parameter)
    for row, after in zip(rows, rows[1:] + [None]):
        applies = dates >= np.datetime64(row.instant_str, "D")
        if after is not None:
            applies &= dates < np.datetime64(after.instant_str, "D")
        if not applies.any():
            continue
        if row.value is None:
            raise ValueError(f"{parameter.name} has no value on {dates[applies][0]}")
        if type(row.value) is not bool and type(row.value) is not np.bool_:
            raise ValueError(
                f"{parameter.name} must be true or false; got {_shown(row.value)}"
            )
        result[applies] = bool(row.value)
    return result


def add_months(dates, months):
    """Return the same day ``months`` later, or that month's last day.

    A 29 February birthday therefore falls on 28 February in other years.
    """
    month = dates.astype("datetime64[M]")
    target = month + np.timedelta64(int(months), "M")
    last_day = (target + 1).astype("datetime64[D]") - np.timedelta64(1, "D")
    return np.minimum(target.astype("datetime64[D]") + (dates - month), last_day)


def iso_dates(given, name):
    """Return an input's ISO dates, with NaT where it is empty.

    Each value must be text, as a Python or NumPy string, or a datetime.date.
    Raise an error for anything else: a part of a date, a time, a day that the
    calendar does not have, or a value of another type, a subclass of str
    included, since its text could differ from what it prints.
    """
    # An array of fixed-width text would drop the null characters that end a value.
    given = np.asarray(given, dtype=object)
    values = [_date_text(value, name) for value in given.ravel()]
    read = {value: _iso_date(value, name) for value in dict.fromkeys(values)}
    dates = np.array([read[value] for value in values], "datetime64[D]")
    return dates.reshape(given.shape)


def _date_text(value, name):
    """Return a date input's value as exact text, or raise an error that names it."""
    kind = type(value)
    if kind is str or kind is np.str_:
        return str.__str__(value)
    if kind is date:
        return date.isoformat(value)
    raise ValueError(
        f"{name} must be empty or an ISO date such as 2023-04-01; got {_shown(value)}"
    )


def _iso_date(text, name):
    if text == "":
        return np.datetime64("NaT", "D")
    try:
        if ISO_DATE.fullmatch(text):
            return np.datetime64(date.fromisoformat(text), "D")
    except ValueError:
        pass
    raise ValueError(
        f"{name} must be empty or an ISO date such as 2023-04-01; got {text!r}"
    )


def require_order(first, last, first_name, last_name):
    """Raise an error where two given dates contradict each other."""
    if (first > last).any():
        raise ValueError(f"{last_name} must not be before {first_name}")


def offsets(dates, year_start, n_days):
    """Return each date as days from 1 April, clipped to the tax year."""
    return np.clip((dates - year_start).astype(int), 0, n_days)


def birth_dates(given, age, year_start):
    """Return given birth dates, or 1 October of the birth year implied by age.

    Age is measured at 31 March, the end of the tax year, so a person aged A
    was born between 1 April and 31 March of the tax year that began A years
    before this one. 1 October is about the middle of that range.
    """
    dates = iso_dates(given, "child_birth_date")
    october = year_start.astype("datetime64[Y]").astype("datetime64[M]") + 9
    # Core stores ages in 32 bits, where 12 times an age can wrap (see AGE_LIMIT).
    years = np.clip(np.asarray(age, dtype=np.int64), -AGE_LIMIT, AGE_LIMIT)
    months_back = (years * 12).astype("timedelta64[M]")
    imputed = (october - months_back).astype("datetime64[D]")
    return np.where(np.isnat(dates), imputed, dates)


def child_periods(
    birth, year_start, n_days, counted, partnered, independent, qualifying_18, last_day
):
    """Return the days, as [start, end) offsets from 1 April, a person is a child.

    A child counts from birth until their 18th birthday (Income Tax Act 2007,
    section YA 1 "child"), or, for an 18-year-old covered by section MC 9,
    until the end of the calendar year of that birthday at the latest. Section
    MC 9(3) ends the Commissioner's period on or before the first instalment
    day of the next calendar year, so 31 December is a modelling choice at or
    just before that limit.

    A known last day as a child ends the count earlier. Without one, a person
    with a partner is never a child, and a financially independent child stops
    at 16.
    """
    sixteenth = add_months(birth, SIXTEEN_YEARS)
    eighteenth = add_months(birth, EIGHTEEN_YEARS)
    year_after = (eighteenth.astype("datetime64[Y]") + 1).astype("datetime64[D]")
    limit = np.where(qualifying_18, year_after, eighteenth)
    known = ~np.isnat(last_day)
    end_date = np.where(
        known,
        np.minimum(limit, last_day + np.timedelta64(1, "D")),
        np.where(independent, np.minimum(limit, sixteenth), limit),
    )
    start = offsets(np.maximum(birth, year_start), year_start, n_days)
    end = offsets(end_date, year_start, n_days)
    counted = counted & (known | ~partnered) & (end > start)
    return np.where(counted, start, 0), np.where(counted, end, 0)


def daily_counts(family_index, n_families, start, end, n_days):
    """Count, for each family and day, the members whose [start, end) covers it."""
    changes = np.zeros((n_families, n_days + 1), dtype=np.int32)
    used = end > start
    np.add.at(changes, (family_index[used], start[used]), 1)
    np.add.at(changes, (family_index[used], end[used]), -1)
    return np.cumsum(changes, axis=1, dtype=np.int32)[:, :n_days]


def orphans_or_unsupported_child_paid(person, period):
    """Return which children have a positive basic payment after abatement."""
    return (entity_values(person, "orphans_benefit", period) > 0) | (
        entity_values(person, "unsupported_childs_benefit", period) > 0
    )


def care_payment_children(members, period):
    """Include both modelled payments and care payments supplied by the caller."""
    return orphans_or_unsupported_child_paid(members, period) | entity_values(
        members, "wff_care_payment_child", period
    )


def child_counts(family, period, n_days, exclude=None):
    """Count each family's children on each day of the tax year."""
    start = entity_values(family.members, "wff_child_start_day", period)
    end = entity_values(family.members, "wff_child_end_day", period)
    if exclude is not None:
        end = np.where(exclude, start, end)
    return daily_counts(family.members_entity_id, family.count, start, end, n_days)


def family_sum(family, values):
    """Sum a person array by family, with 0 for a family that has no members.

    Core's sum over all roles stops at the last family that has a member.
    """
    return np.bincount(family.members_entity_id, weights=values, minlength=family.count)


def family_any(family, values):
    """Return whether a condition holds for any member of each family."""
    return family_sum(family, values) > 0


def caregivers(family, period, parent_role):
    """Return the members in the parent role who are not counted as children."""
    members = family.members
    return members.has_role(parent_role) & ~entity_values(
        members, "wff_child_member", period
    )


def segments(*daily):
    """Yield a slice of days and the values for each run of unchanged values."""
    stacked = np.stack(daily, axis=1)
    changed = np.ones(len(stacked), dtype=bool)
    changed[1:] = (stacked[1:] != stacked[:-1]).any(axis=1)
    starts = np.flatnonzero(changed)
    stops = np.append(starts[1:], len(stacked))
    for first, stop in zip(starts, stops):
        yield slice(first, stop), stacked[first]


def whole_cents(amounts):
    """Return each amount in whole cents, half a cent rounding to even.

    A stored amount such as 44,901.20 is not exact in binary, so the nearest
    cent recovers it. The result is an int64 array, or an object array of
    Python integers and, for an amount that is not finite, a Python float. The
    object array holds the result when an amount is not finite or is 2**40
    dollars or more, and for amounts of an integer or object type, whose whole
    numbers count exactly. Python floats add infinities of opposite signs to
    NaN, where NumPy's could raise an error.
    """
    given = np.asarray(amounts)
    if given.dtype == object or given.dtype.kind in "iu":
        cents = [_cents(value) for value in given.ravel().tolist()]
        return np.array(cents, dtype=object).reshape(given.shape)
    with np.errstate(invalid="ignore"):
        # Widening a signalling NaN reports an invalid value; it stays NaN.
        amounts = given.astype(float).reshape(-1)
    small = np.abs(amounts) < CENT_LIMIT
    scaled = np.where(small, amounts, 0) * 100
    cents = np.rint(scaled).astype(np.int64)
    # Near half a cent, the product in 64 bits might round the other way.
    exact = small & (np.abs(scaled - np.floor(scaled) - 0.5) > 0.001)
    if exact.all():
        return cents.reshape(given.shape)
    result = cents.astype(object)
    for i in np.flatnonzero(~exact):
        result[i] = _cents(float(amounts[i]))
    return result.reshape(given.shape)


def _cents(value):
    """Return one amount in whole cents, or a Python float if it is not finite."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value) * 100
    value = float(value)
    return round(Fraction(value) * 100) if math.isfinite(value) else value


def positive(cents):
    """Return whole cents floored at zero, keeping an amount that is not a number."""
    if cents.dtype != object:
        return np.maximum(cents, 0)
    floored = [0 if value <= 0 else value for value in cents.ravel()]
    return np.array(floored, dtype=object).reshape(cents.shape)


def cents_by_family(family, cents):
    """Sum each family's whole cents, with 0 for a family that has no members.

    The cents are an array or a sequence of whole numbers (see add_cents).
    The sums are Python integers in an object array, with infinities and NaN
    where an amount is not finite, so no sum wraps however many members add.
    """
    cents = _python_cents(cents)
    # The bound widens first, since the absolute value of the smallest signed
    # integer wraps in its own type.
    if (
        cents.dtype.kind in INTEGER_KINDS
        and np.abs(cents.astype(float)).sum() < 2.0**62
    ):
        # Every partial sum is then below 2**63 in size, which 64 bits hold.
        # A signed and an unsigned 64-bit integer would add as a 64-bit float.
        total = np.zeros(family.count, dtype=np.int64)
        np.add.at(total, family.members_entity_id, cents.astype(np.int64))
        return total.astype(object)
    finite, up, down, missing = _cent_parts(cents)
    total = np.zeros(family.count, dtype=object)
    np.add.at(total, family.members_entity_id, finite)

    def by_family(mask):
        hit = np.zeros(family.count, dtype=bool)
        np.logical_or.at(hit, family.members_entity_id, mask)
        return hit

    return _with_infinities(total, *(by_family(mask) for mask in (up, down, missing)))


def _python_cents(cents):
    """Return cents as an array whose object entries are Python numbers.

    A sequence that is not an array becomes an object array, so its integers
    stay exact. A NumPy number in an object array becomes the Python number
    it holds (see _python_number): NumPy integers add in their own 64 bits,
    which can wrap or raise; Python integers do not.
    """
    cents = _object_unless_array(cents)
    if cents.dtype != object:
        return cents
    values = [_python_number(value) for value in cents.ravel().tolist()]
    return _held(values, cents.shape)


def _held(values, shape):
    """Return the values in an object array of the shape, each held as it is.

    np.array would read the items of an array held in a slot, and turn its
    dates or durations into integers, so each value goes into its own slot.
    """
    held = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        held[i] = value
    return held.reshape(shape)


def _object_unless_array(values):
    """Return an array as a plain array, and any other values as an object array.

    A subclass such as np.matrix changes what ravel and tolist give. NumPy
    would turn the integers of a sequence into 64-bit floats beside a float.
    An array of dates, durations, text or another kind that is not a number
    raises an error (see _number_array), inside a sequence too (see
    _nested_numbers).
    """
    if isinstance(values, np.ndarray):
        return _number_array(np.asarray(values))
    _nested_numbers(values)
    return np.array(values, dtype=object)


def _nested_numbers(values):
    """Raise an error for an array of dates, durations or text inside a sequence.

    When NumPy builds an array around a sequence, it reads the items of each
    sequence and array-like value inside it, and turns their dates or
    durations into integers. So this checks first, at any depth, the kind of
    each array (a subclass as the plain array it holds), of each value NumPy
    reads through __array__ or the array interfaces, and the items of each
    other value with a length and items, as NumPy reads them. Text, bytes and
    mappings are single values to NumPy, and NumPy keeps an array held in an
    object array's slot as one value, which each helper rejects as not a
    number.
    """
    if isinstance(values, np.ndarray):
        _number_array(np.asarray(values))
    elif isinstance(values, (str, bytes, bytearray, memoryview, Mapping)):
        return
    elif any(
        hasattr(values, name)
        for name in ("__array__", "__array_interface__", "__array_struct__")
    ):
        _nested_numbers(np.asarray(values))
    elif hasattr(type(values), "__getitem__") and hasattr(type(values), "__len__"):
        for value in values:
            _nested_numbers(value)


def _number_array(values):
    """Return an array of booleans, integers, floats or objects, or raise an error.

    tolist turns dates and durations into integers, so this checks the
    array's kind before any value is read.
    """
    if values.dtype.kind not in NUMBER_KINDS:
        raise ValueError(f"values must be numbers; got an array of {values.dtype}")
    return values


def _cent_parts(cents):
    """Split whole cents into integers, with 0 where one is not finite, and masks.

    Return Python integers and masks of plus infinity, minus infinity and NaN,
    each in the shape of the cents. A float that holds a whole number becomes
    that integer, so the integers add exactly. A finite number that is not
    whole, or a value that is not a number, raises an error.
    """
    values = [_python_number(value) for value in cents.ravel().tolist()]
    finite = []
    for value in values:
        if isinstance(value, float):
            if not math.isfinite(value):
                value = 0
            elif value.is_integer():
                value = int(value)
            else:
                raise ValueError(f"cents must be whole numbers; got {_shown(value)}")
        elif isinstance(value, numbers.Rational) and value.denominator == 1:
            value = int(value)
        else:
            raise ValueError(f"cents must be whole numbers; got {_shown(value)}")
        finite.append(value)

    def mask(test):
        flags = [isinstance(value, float) and test(value) for value in values]
        return np.array(flags, dtype=bool).reshape(cents.shape)

    return (
        np.array(finite, dtype=object).reshape(cents.shape),
        mask(lambda value: value == math.inf),
        mask(lambda value: value == -math.inf),
        mask(math.isnan),
    )


def _with_infinities(total, up, down, missing):
    """Return sums of whole cents with the infinities and NaN that were added.

    A sum with NaN, or with infinities of both signs, is NaN. One with an
    infinity of one sign is that infinity, however large its integers.
    """
    # Adding zero-dimensional object arrays gives a Python number, not an array.
    total = np.array(total, dtype=object)
    total[up] = math.inf
    total[down] = -math.inf
    total[missing | (up & down)] = math.nan
    return total


def add_cents(first, *others):
    """Add arrays of whole cents element by element.

    Each is an array or a sequence of whole numbers: integers, booleans,
    floats and Decimals that hold whole numbers, infinities and NaN (see
    _python_number). A finite number that is not whole, a value that is not a
    number, or an array of dates or durations raises an error. The arrays
    broadcast together, zero-dimensional ones included.

    Arrays of integers or booleans add as 64-bit integers only when no sum can
    reach 2**63 in size. Any other sum is of Python integers, which do not
    wrap: an infinity added gives that infinity, and NaN, or infinities of
    both signs, give NaN.
    """
    arrays = [_python_cents(array) for array in (first, *others)]
    if all(array.dtype.kind in INTEGER_KINDS for array in arrays):
        bound = sum(
            max(abs(int(array.max(initial=0))), abs(int(array.min(initial=0))))
            for array in arrays
        )
        # Narrow integers would wrap in their own type, booleans would not
        # count past 1, and a signed and an unsigned 64-bit integer add as a
        # 64-bit float.
        kind = object if bound >= 2**63 else np.int64
        total = arrays[0].astype(kind)
        for other in arrays[1:]:
            total = total + other.astype(kind)
        # Adding zero-dimensional arrays gives a number, not an array.
        return np.asarray(total, dtype=kind)
    finite, up, down, missing = _cent_parts(arrays[0])
    for array in arrays[1:]:
        more = _cent_parts(array)
        finite = finite + more[0]
        up, down, missing = up | more[1], down | more[2], missing | more[3]
    return _with_infinities(finite, up, down, missing)


def stored(numerators, denominator=1):
    """Return each numerator ÷ denominator as the nearest 32-bit float, ties to even.

    Core stores each model value in 32 bits. Rounding the exact value once,
    rather than first to 64 bits, gives each value the same result whatever
    else is in the array. The numerators are Python, NumPy or Decimal numbers
    in an array of any shape or in a sequence, and the formulas give whole
    numbers. stored holds each exactly (see _python_number), and a sequence
    that is not an array keeps its integers, which NumPy would otherwise turn
    into 64-bit floats beside a float. The denominator is a finite number
    other than zero, which stored also holds exactly. Infinities and zeros take the sign
    that dividing by the denominator gives them, and NaN stays NaN with its
    sign; like any conversion to 32 bits, the result can drop the low bits of
    a NaN's payload. The result is in 64 bits, and Core stores it unchanged.
    """
    denominator = _divisor(denominator)
    numerators = _object_unless_array(numerators)
    # tolist leaves NumPy scalars in an object array; Python numbers compare
    # with the large integers below without overflow.
    values = [_numerator(value) for value in numerators.ravel().tolist()]
    divisor = _float_exactly(denominator)
    if divisor is not None and all(
        type(value) is float or (type(value) is int and abs(value) < 2**53)
        for value in values
    ):
        # Each value and the divisor are 64-bit floats exactly, so one division
        # rounds once. It may underflow or overflow, which rounds correctly.
        # Only a built-in float or int takes this path: NumPy converts a
        # subclass with its own __float__, which may give another value.
        # _python_number has already turned a subclass into the number it
        # holds, so this check is a second guard.
        with np.errstate(all="ignore"):
            quotients = np.array(values, dtype=float) / divisor
    else:
        quotients = np.array(
            [_quotient(value, denominator) for value in values], dtype=float
        )
    with np.errstate(all="ignore"):
        nearest = quotients.astype(np.float32)
        toward = np.where(nearest < quotients, np.inf, -np.inf).astype(np.float32)
        other = np.nextafter(nearest, toward).astype(float)
        nearest = nearest.astype(float)
        # A quotient that rounds to the overflow midpoint in 64 bits is a tie
        # too, though the average of its neighbours, one infinite, misses it.
        tie = (nearest != quotients) & (
            ((nearest + other) / 2 == quotients)
            | (np.abs(quotients) == float(FLOAT32_TOP))
        )
    for i in np.flatnonzero(tie):
        # A value halfway between two 32-bit floats in 64 bits may not be
        # halfway exactly.
        exact = Fraction(values[i]) / denominator
        if exact > quotients[i]:
            nearest[i] = max(nearest[i], other[i])
        elif exact < quotients[i]:
            nearest[i] = min(nearest[i], other[i])
    return nearest.reshape(numerators.shape)


def _divisor(denominator):
    """Return a finite denominator other than zero as the Fraction it holds."""
    value = _python_number(denominator)
    if isinstance(value, numbers.Rational) or (
        isinstance(value, float) and math.isfinite(value)
    ):
        value = Fraction(value)
        if value != 0:
            return value
    raise ValueError(
        f"the denominator must be a finite number other than zero; got {_shown(denominator)}"
    )


def _numerator(value):
    """Return a numerator as a Python float or rational number, or raise an error."""
    value = _python_number(value)
    if isinstance(value, (float, numbers.Rational)):
        return value
    raise ValueError(f"numerators must be numbers; got {_shown(value)}")


def _float_exactly(value):
    """Return the 64-bit float equal to a Fraction, or None if there is none."""
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if number == value else None


def _quotient(value, denominator):
    """Return value ÷ denominator rounded once to 64 bits, or an infinity.

    The quotient of a finite value is exact before it is rounded, so a whole
    number held as a float divides exactly too. From the 32-bit overflow
    midpoint up, the quotient is an infinity: it rounds to one in 32 bits, and
    returning it keeps a 64-bit float from overflowing. An infinity or zero
    takes the sign that dividing by the denominator gives it, and NaN stays as
    it is.
    """
    if isinstance(value, float) and (not math.isfinite(value) or value == 0):
        return value if denominator > 0 or math.isnan(value) else -value
    if isinstance(value, int) and denominator.denominator == 1:
        # Python divides two integers exactly and rounds the quotient once,
        # faster than a Fraction does.
        divisor = denominator.numerator
        same_sign = (value > 0) == (divisor > 0)
        if abs(value) >= FLOAT32_TOP * abs(divisor):
            return math.inf if same_sign else -math.inf
        return value / divisor
    exact = Fraction(value) / denominator
    if exact == 0:
        # A zero that is not a float is positive.
        return 0.0 if denominator > 0 else -0.0
    if abs(exact) >= FLOAT32_TOP:
        return math.inf if exact > 0 else -math.inf
    return float(exact)


def _python_number(value):
    """Return a NumPy or Decimal number as the Python number it holds, exactly.

    A NumPy boolean becomes a bool and a NumPy integer an int. A NumPy float
    becomes the float it holds, or, if it is wider than 64 bits and no float
    holds it, the int or Fraction equal to it. A finite Decimal becomes the
    int or Fraction equal to it, or the float zero of its sign; an infinite
    Decimal becomes that float, and a Decimal NaN becomes a float NaN of its
    sign. A subclass of float or int becomes the built-in float or int it
    holds, since its own conversions and arithmetic may give another value.
    NumPy makes a duration a kind of integer, but a duration is not a number,
    so this raises an error for one. Any other value is returned unchanged.
    """
    if type(value) is float or type(value) is int:
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        if value.dtype.kind == "m":
            raise ValueError("values must be numbers; got a duration")
        return int(value)
    if isinstance(value, np.floating):
        with np.errstate(all="ignore"):
            number = float(value)
            if number == value or not np.isfinite(value):
                return number
        return _exact(value)
    if isinstance(value, Decimal):
        # A signalling NaN raises on comparison or conversion, so it is
        # tested first.
        if value.is_nan():
            return -math.nan if value.is_signed() else math.nan
        if value.is_infinite() or value.is_zero():
            return float(value)
        return _exact(value)
    if isinstance(value, float) and type(value) is not float:
        # float.__float__ reads the value the subclass holds.
        return float.__float__(value)
    if isinstance(value, int) and type(value) not in (int, bool):
        return int.__int__(value)
    return value


def _exact(value):
    """Return a finite number as the int or Fraction equal to it."""
    above, below = value.as_integer_ratio()
    return above if below == 1 else Fraction(above, below)


def excess_dollars(income, threshold):
    """Return the complete dollars of income over the threshold, exactly.

    Both are rounded to the nearest cent (see whole_cents). An income at or
    below the threshold counts none. The counts are Python integers in an
    object array, with infinity for an infinite income over the threshold and
    NaN where either is not a number.
    """
    # Each is rounded in its own type, so whole numbers count exactly.
    income, threshold = np.broadcast_arrays(whole_cents(income), whole_cents(threshold))
    if income.dtype != object and threshold.dtype != object:
        return np.maximum((income - threshold) // 100, 0).astype(object)
    pairs = zip(income.astype(object).ravel(), threshold.astype(object).ravel())
    counts = [_dollars_over(*pair) for pair in pairs]
    return np.array(counts, dtype=object).reshape(income.shape)


def _dollars_over(income, threshold):
    if isinstance(income, float) or isinstance(threshold, float):
        # One is infinite or not a number, which compares unequal to itself.
        if income != income or threshold != threshold:
            return math.nan
        return math.inf if income > threshold else 0
    return max((income - threshold) // 100, 0)


def finite_parts(counts):
    """Split counts into integers, with 0 where one is not finite, and masks.

    Return the integers, a mask of infinite counts and a mask of NaN counts,
    each in the shape of the counts. The counts are Python, NumPy or Decimal
    numbers in an array or in a sequence; a sequence that is not an array
    keeps its integers. An infinite count is positive infinity, and minus
    infinity gives 0 with neither mask set. A finite count keeps its exact
    value, as a Python int, float or Fraction (see _python_number). A value
    that is not a number, or an array of dates or durations, raises an error.
    """
    counts = _object_unless_array(counts)
    values = [_python_number(value) for value in counts.ravel().tolist()]
    others = [v for v in values if not isinstance(v, (float, numbers.Rational))]
    if others:
        raise ValueError(f"counts must be numbers; got {_shown(others[0])}")
    infinite = np.array([v == math.inf for v in values], dtype=bool)
    missing = np.array([isinstance(v, float) and v != v for v in values], dtype=bool)
    finite = [v if not isinstance(v, float) or math.isfinite(v) else 0 for v in values]
    return (
        np.array(finite, dtype=object).reshape(counts.shape),
        infinite.reshape(counts.shape),
        missing.reshape(counts.shape),
    )


def rate_numerators(rates):
    """Return each rate as a whole number over one shared power of two, and the power.

    Every 64-bit float is a whole number over a power of two, so this is exact.
    """
    pairs = [float(rate).as_integer_ratio() for rate in rates]
    shift = max((below.bit_length() - 1 for _, below in pairs), default=0)
    numerators = {
        rate: above << (shift - below.bit_length() + 1)
        for rate, (above, below) in zip(rates, pairs)
    }
    return numerators, shift


def entitlement_periods(*starts):
    """Mark each family's first day and each day on which a new period starts.

    Section MC 8 requires each entitlement period to have one set of dependent
    children and one composition of the WFF tax credit, which section MC 1(2)
    makes up from the Family Tax Credit, the In-Work Tax Credit and Best Start
    among others. So a period starts when the children who count for the Family
    Tax Credit change (section MC 8(1)(c) and (d)), when the family starts or
    stops qualifying for one of the other two credits, and when a change in
    the number of children changes the amount of one of them. A child who
    starts as another stops can leave the numbers unchanged, so the first day
    of each child who counts for the Family Tax Credit starts a period too. A
    child for whom a care payment is made counts only for the other two credits
    (section YA 1 "dependent child" and section MD 6), so a change in those
    children starts a period only when it changes a credit's amount or whether
    the family qualifies for it.
    """
    marks = np.logical_or.reduce(starts)
    marks[:, 0] = True
    return marks


def changes(counts, amount):
    """Mark each day whose count gives another value than the day before's count."""
    before = np.concatenate([counts[:, :1], counts[:, :-1]], axis=1)
    return amount(counts) != amount(before)


def supplement_children(counts):
    """Section MD 10(3)(c): the children over 3 for whom amount B is paid.

    The counts are signed integers, as daily_counts and exact_counts give.
    """
    return np.maximum(counts - IWTC_MINIMUM_CHILDREN, 0)


def first_days(family_index, n_families, start, end, n_days):
    """Mark, for each family and day, a member whose [start, end) begins then."""
    first = np.zeros((n_families, n_days), dtype=bool)
    used = end > start
    first[family_index[used], start[used]] = True
    return first


def week_ends(entitled):
    """Section MD 10(3)(d): mark the last day of each whole week of entitlement.

    Whole weeks are counted over each unbroken run of entitled days, so weeks
    start again after a gap. Each week is paid at the amounts and the number
    of children on its last day, in the entitlement period of that day. No
    source sets how a week that straddles a rate change or two entitlement
    periods is paid, so this is a modelling choice.
    """
    n_days = entitled.shape[1]
    day = np.arange(n_days)
    begins = entitled.copy()
    begins[:, 1:] &= ~entitled[:, :-1]
    run_start = np.maximum.accumulate(np.where(begins, day, 0), axis=1)
    return entitled & ((day - run_start) % 7 == 6)


def exact_counts(*daily):
    """Return daily counts of children as signed integers whose sums are exact.

    Each array has a day axis last, and each count is a whole number: an
    integer, a boolean, or a float that holds a whole number. Sums of a row
    of counts run through 64-bit floats and integers, which hold every whole
    number only below 2**53, so each row's counts must sum in size to less
    than that. Anything else raises an error. A signed array of 32 or 64 bits
    is returned as it is, unless a count lies within 3 of its type's smallest
    value, where subtracting children could wrap; any other array becomes
    64-bit integers. Core's counts of children are 32-bit and far below the
    bound.
    """
    result = []
    for counts in daily:
        _nested_numbers(counts)
        counts = _number_array(np.asarray(counts))
        if counts.ndim == 0:
            raise ValueError("daily counts of children need a day axis")
        if counts.dtype.kind not in INTEGER_KINDS:
            counts = _whole_counts(counts)
        if counts.size:
            days = counts.shape[-1]
            most = max(abs(int(counts.max())), abs(int(counts.min())))
            if most * days >= COUNT_LIMIT:
                # Only a row's own counts add together.
                sizes = np.asarray(np.abs(counts.astype(object)).sum(axis=-1))
                largest = max(sizes.ravel().tolist())
                if largest >= COUNT_LIMIT:
                    bits = int.bit_length(largest)
                    size = f"{largest:,}" if bits <= 256 else f"at least 2**{bits - 1}"
                    raise ValueError(
                        f"daily counts of children sum in size to {size} in a "
                        "row, which reaches 2**53, past which their sums are not exact"
                    )
        result.append(_signed(counts))
    return result


def _whole_counts(counts):
    """Return counts of another dtype as Python integers, or raise an error."""
    whole_numbers = []
    for value in counts.ravel().tolist():
        number = _python_number(value)
        if (
            isinstance(number, float) and math.isfinite(number) and number.is_integer()
        ) or (isinstance(number, numbers.Rational) and number.denominator == 1):
            number = int(number)
        else:
            raise ValueError(
                f"daily counts of children must be whole numbers; got {_shown(number)}"
            )
        whole_numbers.append(number)
    return np.array(whole_numbers, dtype=object).reshape(counts.shape)


def _signed(counts):
    """Return counts as signed integers of 32 bits or more that leave room below."""
    if counts.dtype.kind == "i" and counts.dtype.itemsize >= 4:
        lowest = np.iinfo(counts.dtype).min + IWTC_MINIMUM_CHILDREN
        if counts.size == 0 or int(counts.min()) >= lowest:
            return counts
    return counts.astype(np.int64)


def credit_sums(
    starts,
    ftc_children,
    iwtc_children,
    income,
    eldest,
    subsequent,
    base,
    additional,
    thresholds,
    rates,
):
    """Return each family's two credits before and after abatement, exactly.

    Section MD 3 pays, for each day, the eldest child's amount and the other
    amount for each other child, ÷ 365. Section MD 10 pays amount A and amount
    B for each child over 3 for each whole week (see week_ends), ÷ 52. Section
    MD 13 abates, on each day a family has a child for either credit, the rate
    per complete dollar of income over the threshold, ÷ 365. Section MD 2(2)(c)
    applies each entitlement period's abatement to that period's Family Tax
    Credit and then to its In-Work Tax Credit, and neither falls below zero
    (section MA 4). Unused abatement does not carry over to another period.

    The days, weeks and children are counted by period and by run of unchanged
    parameters, and the counts weight exact amounts and rates. The result holds
    each family's totals as Python integers over the denominator it returns.
    A period with an infinite abatement pays no net credit and makes the
    family's abatement infinite. NaN income in a period with an abatement makes
    the family's abatement and net credits NaN, which overrides infinity. An
    income of minus infinity is over no threshold, so nothing abates. The
    counts of children must allow exact sums (see exact_counts).
    """
    ftc_children, iwtc_children = exact_counts(ftc_children, iwtc_children)
    period = np.cumsum(starts.ravel()).reshape(starts.shape) - 1
    owner = np.repeat(np.arange(len(starts)), np.count_nonzero(starts, axis=1))
    n_periods = len(owner)
    numerators, shift = rate_numerators(np.unique(rates).tolist())

    def by_period(values, days):
        counts = np.bincount(
            period[:, days].ravel(),
            weights=values[:, days].ravel(),
            minlength=n_periods,
        )
        return counts.astype(np.int64).astype(object)

    def by_family(values):
        total = np.zeros(len(starts), dtype=object)
        np.add.at(total, owner, values)
        return total

    def any_by_family(mask):
        hit = np.zeros(len(starts), dtype=bool)
        np.logical_or.at(hit, owner, mask)
        return hit

    ftc_days = ftc_children >= 1
    extra_children = np.maximum(ftc_children - 1, 0)
    paid_weeks = week_ends(iwtc_children >= 1)
    supplements = np.where(paid_weeks, supplement_children(iwtc_children), 0)
    abated_days = ftc_days | (iwtc_children >= 1)
    # Cent-days of the Family Tax Credit, cent-weeks of the In-Work Tax Credit,
    # and rate numerators times complete dollars times days of abatement.
    ftc, iwtc, debit = (np.zeros(n_periods, dtype=object) for _ in range(3))
    infinite = np.zeros(n_periods, dtype=bool)
    missing = np.zeros(n_periods, dtype=bool)
    excess = {}
    for days, (first, other, a, b, threshold, rate) in segments(
        eldest, subsequent, base, additional, thresholds, rates
    ):
        ftc += parameter_cents(first) * by_period(ftc_days, days)
        ftc += parameter_cents(other) * by_period(extra_children, days)
        iwtc += parameter_cents(a) * by_period(paid_weeks, days)
        iwtc += parameter_cents(b) * by_period(supplements, days)
        if numerators[rate] == 0:
            continue
        if threshold not in excess:
            excess[threshold] = finite_parts(excess_dollars(income, threshold))
        dollars, infinite_excess, missing_excess = excess[threshold]
        days_abated = by_period(abated_days, days)
        debit += numerators[rate] * dollars[owner] * days_abated
        abated = days_abated > 0
        infinite |= infinite_excess[owner] & abated
        missing |= missing_excess[owner] & abated
    ftc = ftc * (WEEKS_DIVISOR << shift)
    iwtc = iwtc * (DAYS_DIVISOR << shift)
    debit = debit * (100 * WEEKS_DIVISOR)
    net_ftc = np.where(ftc > debit, ftc - debit, 0)
    leftover = np.where(debit > ftc, debit - ftc, 0)
    net_iwtc = np.where(iwtc > leftover, iwtc - leftover, 0)
    # Add each family's whole numbers first: an integer this large added to an
    # infinity or NaN raises. Then mark the families those periods belong to.
    for values in (debit, net_ftc, net_iwtc):
        values[infinite | missing] = 0
    totals = [by_family(values) for values in (ftc, iwtc, debit, net_ftc, net_iwtc)]
    totals[2][any_by_family(infinite)] = math.inf
    for values in totals[2:]:
        values[any_by_family(missing)] = math.nan
    return Credits(*totals, YEAR_PARTS << shift)


def best_start_periods(
    birth, year_start, n_days, start, end, max_months, eligible, first_year_exempt
):
    """Split each child's Best Start days into exempt and abatable ranges.

    Days run from the child's first day as a child until the day before the
    age limit. A child whose birth cohort is first-year exempt is not abated
    before their first birthday. Each range is [start, end) from 1 April.
    """
    limit = offsets(add_months(birth, max_months), year_start, n_days)
    stop = np.where(eligible, np.maximum(np.minimum(end, limit), start), start)
    first_birthday = offsets(add_months(birth, ONE_YEAR), year_start, n_days)
    exempt_end = np.where(
        first_year_exempt, np.clip(first_birthday, start, stop), start
    )
    return (start, exempt_end), (exempt_end, stop)


def best_start_sums(exempt, abatable, income, rates, thresholds, abatement_rates):
    """Sections MG 2 and MG 3, with one family abatement shared each day.

    Each day, the family's exempt children receive the full amount ÷ 365. The
    family's full-year abatement then reduces the amount for its abatable
    children that day, but not below zero, so one abatement is shared across
    children rather than charged once per child. Return each family's total as
    a Python integer over the denominator returned. An infinite abatement
    leaves nothing for abatable children, and NaN income gives NaN for a family
    with an abatable child. An income of minus infinity is over no threshold,
    so nothing abates. The counts of children must allow exact sums (see
    exact_counts).
    """
    exempt, abatable = exact_counts(exempt, abatable)
    numerators, shift = rate_numerators(np.unique(abatement_rates).tolist())
    total = np.zeros(len(income), dtype=object)
    missing = np.zeros(len(income), dtype=bool)
    for days, (rate, threshold, abatement_rate) in segments(
        rates, thresholds, abatement_rates
    ):
        # A child's year in cents, times the power of two below the rates.
        amount = parameter_cents(rate) << shift
        total += amount * exempt[:, days].sum(axis=1).astype(object)
        children = abatable[:, days]
        child_days = children.sum(axis=1)
        if numerators[abatement_rate] == 0:
            total += amount * child_days.astype(object)
            continue
        dollars, infinite, missing_excess = finite_parts(
            excess_dollars(income, threshold)
        )
        missing |= missing_excess & (child_days > 0)
        if amount == 0:
            continue
        # The full-year abatement in the same units. A day pays when its
        # abatable children's amount is more than that.
        cut = numerators[abatement_rate] * 100 * dollars
        most = int(children.max(initial=0))
        unpaid = np.array(
            [
                most if huge else min(value // amount, most)
                for value, huge in zip(cut.tolist(), infinite)
            ],
            dtype=np.int64,
        )
        pays = children > unpaid[:, None]
        paid = np.where(pays, children, 0).sum(axis=1).astype(object)
        total += amount * paid - cut * pays.sum(axis=1).astype(object)
    total[missing] = math.nan
    return total, (100 * DAYS_DIVISOR) << shift

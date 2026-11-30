"""Tax-year dates, dated parameter reads and day counts for Working for Families.

Period N is the tax year from 1 April N - 1 to 31 March N, so period 2025
covers 1 April 2024 to 31 March 2025. Only a bare year names a tax year.

The credits read each rate, amount and threshold on every day of the tax year
and weight each value by the days it applies (or, for the In-Work Tax Credit,
by the whole weeks that end on those days). A reform of one of them dated 1
January N therefore changes the last 90 days of tax year N (91 in a leap year).
The section MB 11 child income exemption and the Best Start age limit are read
on 1 April, and the Best Start birth-date rules at each child's birth date.

Every amount, threshold and exemption must be a whole number of cents from 0 to
$10**15, every rate must be from 0 to 1, and Best Start's age limit must be a
whole number of months up to 1,200. A reform outside these ranges raises an
error that names the parameter. Within them, the formulas add incomes in whole
cents, so a total does not depend on the order of the members, and count the
complete dollars of an income over a threshold after rounding both to the
nearest cent.

This module needs only numpy, so its functions take arrays and populations
rather than model variables.
"""

import math
import re
from datetime import date
from fractions import Fraction

import numpy as np

# Income Tax Act 2007, section MC 3: a person must be 16 or older to qualify.
MINIMUM_CAREGIVER_AGE = 16
# Sections MD 3, MD 13, MG 2 and MG 3 prorate by days ÷ 365.
DAYS_DIVISOR = 365
# Section MD 10 prorates by weekly periods ÷ 52.
WEEKS_DIVISOR = 52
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


def tax_year(period):
    """Return the first day of the tax year and the day after its last day."""
    start = period.start
    if start.day != 1 or start.month != 1:
        raise ValueError(
            "Working for Families periods are bare years, each the tax year "
            f"ending that March; got {period}"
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


def _rows(parameter):
    return sorted(parameter.values_list, key=lambda row: row.instant_str)


def daily_values(parameter, days, maximum=MAX_AMOUNT, step=CENT):
    """Return the value a dated parameter has on each day.

    Raise an error for a day before the parameter's first value, for a day on
    which a reform has removed the value, and for a value below 0, above the
    maximum or, unless step is None, other than the stored value nearest to a
    whole number of steps (cents by default).
    """
    values = np.full(len(days), np.nan)
    for row in _rows(parameter):
        value = np.nan if row.value is None else row.value
        values[days >= np.datetime64(row.instant_str, "D")] = value
    if np.isnan(values).any():
        missing = days[np.isnan(values)][0]
        raise ValueError(f"{parameter.name} has no value on {missing}")
    for value in np.unique(values):
        if not 0 <= value <= maximum or (step is not None and not whole(value, step)):
            steps = "" if step is None else f" in steps of {float(step):g}"
            raise ValueError(
                f"{parameter.name} must be from 0 to {maximum:,}{steps}; "
                f"got {float(value)!r}"
            )
    return values


def daily_rates(parameter, days):
    """Return a dated rate on each day, which must be from 0 to 1."""
    return daily_values(parameter, days, MAX_RATE, None)


def whole(value, step):
    """Return whether a value is the stored value nearest a whole number of steps."""
    return float(round(Fraction(float(value)) / step) * step) == value


def parameter_cents(value):
    """Return an amount as the nearest whole number of cents."""
    return round(Fraction(float(value)) / CENT)


def values_at_dates(parameter, dates):
    """Return a boolean parameter's value at each date, False before its first."""
    result = np.zeros(len(dates), dtype=bool)
    for row in _rows(parameter):
        on_or_after = dates >= np.datetime64(row.instant_str, "D")
        result = np.where(on_or_after, bool(row.value), result)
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

    Raise an error for anything else: a part of a date, a time, or a day that
    the calendar does not have.
    """
    # An array of fixed-width text would drop the null characters that end a value.
    given = np.asarray(given, dtype=object)
    values = [str(value) for value in given.ravel()]
    read = {value: _iso_date(value, name) for value in dict.fromkeys(values)}
    dates = np.array([read[value] for value in values], "datetime64[D]")
    return dates.reshape(given.shape)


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
    months_back = (np.asarray(age) * 12).astype("timedelta64[M]")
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


def child_counts(family, period, n_days, exclude=None):
    """Count each family's children on each day of the tax year."""
    start = family.members("wff_child_start_day", period)
    end = family.members("wff_child_end_day", period)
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
    return members.has_role(parent_role) & ~members("wff_child_member", period)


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
    cent recovers it. The result is an int64 array, or, when an amount is not
    finite or is 2**40 dollars or more, an object array of Python integers and
    the amounts that are not finite.
    """
    amounts = np.asarray(amounts, dtype=float)
    small = np.abs(amounts) < CENT_LIMIT
    scaled = np.where(small, amounts, 0) * 100
    cents = np.rint(scaled).astype(np.int64)
    # Near half a cent, the product in 64 bits might round the other way.
    exact = small & (np.abs(scaled - np.floor(scaled) - 0.5) > 0.001)
    if exact.all():
        return cents
    result = cents.astype(object)
    for i in np.flatnonzero(~exact):
        value = amounts.flat[i]
        result.flat[i] = round(Fraction(value) * 100) if np.isfinite(value) else value
    return result


def positive(cents):
    """Return whole cents floored at zero, keeping an amount that is not a number."""
    if cents.dtype != object:
        return np.maximum(cents, 0)
    floored = [0 if value <= 0 else value for value in cents.ravel()]
    return np.array(floored, dtype=object).reshape(cents.shape)


def cents_by_family(family, cents):
    """Sum each family's whole cents, with 0 for a family that has no members."""
    total = np.zeros(family.count, dtype=cents.dtype)
    np.add.at(total, family.members_entity_id, cents)
    return total


def dollars(cents):
    """Return whole cents as dollars in 64 bits, each rounded once."""
    if cents.dtype != object:
        return cents / 100
    values = [_dollars(value) for value in cents.ravel()]
    return np.array(values, dtype=float).reshape(cents.shape)


def _dollars(value):
    if isinstance(value, float):
        return value
    try:
        return value / 100
    except OverflowError:
        return math.copysign(np.inf, value)


def complete_dollars(income, threshold):
    """Return the complete dollars of income over the threshold.

    Both are rounded to the nearest cent (see whole_cents) and the count is
    exact at any size. An income at or below the threshold counts none.
    """
    income, threshold = np.broadcast_arrays(
        np.asarray(income, dtype=float), np.asarray(threshold, dtype=float)
    )
    income, threshold = whole_cents(income), whole_cents(threshold)
    if income.dtype != object and threshold.dtype != object:
        return np.maximum((income - threshold) // 100, 0).astype(float)
    pairs = zip(income.astype(object).ravel(), threshold.astype(object).ravel())
    counts = [_dollars_over(*pair) for pair in pairs]
    return np.array(counts, dtype=float).reshape(income.shape)


def _dollars_over(income, threshold):
    if isinstance(income, float) or isinstance(threshold, float):
        # One is infinite or not a number, which compares unequal to itself.
        if income != income or threshold != threshold:
            return np.nan
        return np.inf if income > threshold else 0.0
    return _dollars(max((income - threshold) // 100, 0) * 100)


def abated(dollars_over, rate):
    """Return the abatement at a rate per complete dollar, and none at a zero rate."""
    if rate == 0:
        return np.zeros(dollars_over.shape)
    return dollars_over * rate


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
    """Section MD 10(3)(c): the children over 3 for whom amount B is paid."""
    return np.maximum(counts - IWTC_MINIMUM_CHILDREN, 0)


def in_work_amount(counts, base, additional):
    """Section MD 10(3): amount A plus amount B for each child over 3, by day."""
    return np.where(counts >= 1, base + additional * supplement_children(counts), 0)


def first_days(family_index, n_families, start, end, n_days):
    """Mark, for each family and day, a member whose [start, end) begins then."""
    first = np.zeros((n_families, n_days), dtype=bool)
    used = end > start
    first[family_index[used], start[used]] = True
    return first


def weekly_amounts(counts, base, additional):
    """Section MD 10: amount A plus amount B per child over 3, by whole week.

    Section MD 10(3)(d) counts whole weeks over each unbroken run of
    entitlement, so weeks start again after a gap. The result holds each
    week's amount on its last day, at the amounts and the number of children
    on that day. No source sets how a week that straddles a rate change or two
    entitlement periods is paid, so this is a modelling choice.
    """
    entitled = counts >= 1
    n_days = entitled.shape[1]
    day = np.arange(n_days)
    begins = entitled.copy()
    begins[:, 1:] &= ~entitled[:, :-1]
    run_start = np.maximum.accumulate(np.where(begins, day, 0), axis=1)
    last_day_of_week = entitled & ((day - run_start) % 7 == 6)
    amount = in_work_amount(counts, base, additional)
    return np.where(last_day_of_week, amount, 0) / WEEKS_DIVISOR


def daily_family_tax_credit(counts, eldest, subsequent):
    """Section MD 3: eldest and other dependent children, by day, ÷ 365."""
    amount = np.where(counts >= 1, eldest, 0) + subsequent * np.maximum(counts - 1, 0)
    return amount / DAYS_DIVISOR


def daily_abatement(entitled, income, thresholds, rates):
    """Section MD 13: rate per complete dollar over the threshold, by day, ÷ 365."""
    full_year = np.zeros(entitled.shape)
    for days, (threshold, rate) in segments(thresholds, rates):
        full_year[:, days] = abated(complete_dollars(income, threshold), rate)[:, None]
    return np.where(entitled, full_year, 0) / DAYS_DIVISOR


def net_credits(starts, family_tax_credit, in_work_tax_credit, abatement):
    """Return each family's two credits net of the abatement.

    Section MD 2(2)(c) applies each entitlement period's abatement to that
    period's Family Tax Credit and then to its In-Work Tax Credit, and neither
    falls below zero (section MA 4). Unused abatement does not carry over to
    another period.
    """
    period = np.cumsum(starts.ravel()) - 1
    family = np.repeat(np.arange(len(starts)), np.count_nonzero(starts, axis=1))

    def by_period(daily):
        return np.bincount(period, weights=daily.ravel())

    def by_family(amount):
        return np.bincount(family, weights=amount)

    gross, debit = by_period(family_tax_credit), by_period(abatement)
    remaining = np.maximum(debit - gross, 0)
    return (
        by_family(np.maximum(gross - debit, 0)),
        by_family(np.maximum(by_period(in_work_tax_credit) - remaining, 0)),
    )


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


def best_start_amount(exempt, abatable, income, rates, thresholds, abatement_rates):
    """Sections MG 2 and MG 3, with one family abatement shared each day.

    Each day, the family's exempt children receive the full amount. The
    family's full-year abatement then reduces the amount for its abatable
    children that day, but not below zero, so one abatement is shared across
    children rather than charged once per child.
    """
    total = np.zeros(len(income))
    for days, (rate, threshold, abatement_rate) in segments(
        rates, thresholds, abatement_rates
    ):
        full_year_abatement = abated(
            complete_dollars(income, threshold), abatement_rate
        )
        total += exempt[:, days].sum(axis=1) * rate
        block = abatable[:, days]
        for children in range(1, int(block.max(initial=0)) + 1):
            days_with = np.count_nonzero(block == children, axis=1)
            total += days_with * np.maximum(children * rate - full_year_abatement, 0)
    return total / DAYS_DIVISOR

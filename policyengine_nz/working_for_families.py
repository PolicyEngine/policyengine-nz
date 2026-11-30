"""Tax-year dates, dated parameter reads and day counts for Working for Families.

Period N is the tax year from 1 April N - 1 to 31 March N, so period 2025
covers 1 April 2024 to 31 March 2025. A period labelled from its first day,
such as year:2024-04, is the same tax year.

The credits read each rate, amount and threshold on every day of the tax year
and weight each value by the days it applies (or, for the In-Work Tax Credit,
by the weeks). A reform of one of them dated 1 January N therefore changes the
last 90 days of tax year N (91 in a leap year). The section MB 11 child income
exemption and the Best Start age limit are read on 1 April, and the Best Start
birth-date rules at each child's birth date.

This module needs only numpy, so its functions take arrays and populations
rather than model variables.
"""

from datetime import date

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


def tax_year(period):
    """Return the first day of the tax year and the day after its last day."""
    start = period.start
    if start.day != 1 or start.month not in (1, 4):
        raise ValueError(
            "Working for Families periods must start on 1 January (the tax "
            f"year ending that March) or on 1 April; got {period}"
        )
    first = date(start.year - (start.month == 1), 4, 1)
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


def daily_values(parameter, days):
    """Return the value a dated parameter has on each day.

    Raise an error for a day before the parameter's first value, or for a day
    on which a reform has removed the value.
    """
    values = np.full(len(days), np.nan)
    for row in _rows(parameter):
        value = np.nan if row.value is None else row.value
        values[days >= np.datetime64(row.instant_str, "D")] = value
    if np.isnan(values).any():
        missing = days[np.isnan(values)][0]
        raise ValueError(f"{parameter.name} has no value on {missing}")
    return values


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


def offsets(dates, year_start, n_days):
    """Return each date as days from 1 April, clipped to the tax year."""
    return np.clip((dates - year_start).astype(int), 0, n_days)


def birth_dates(given, age, year_start):
    """Return given birth dates, or 1 October of the birth year implied by age.

    Age is measured at 31 March, the end of the tax year, so a person aged A
    was born between 1 April and 31 March of the tax year that began A years
    before this one. 1 October is about the middle of that range.
    """
    try:
        dates = np.asarray(given).astype("datetime64[D]")
    except ValueError as error:
        raise ValueError(
            "child_birth_date must be empty or an ISO date such as 2023-04-01"
        ) from error
    october = year_start.astype("datetime64[Y]").astype("datetime64[M]") + 9
    months_back = (np.asarray(age) * 12).astype("timedelta64[M]")
    imputed = (october - months_back).astype("datetime64[D]")
    return np.where(np.isnat(dates), imputed, dates)


def child_periods(birth, year_start, n_days, counted, independent, qualifying_18):
    """Return the days, as [start, end) offsets from 1 April, a person is a child.

    A child counts from birth until their 18th birthday (Income Tax Act 2007,
    section YA 1 "child"). A financially independent child stops at 16. An
    18-year-old covered by section MC 9 counts until the end of the calendar
    year of their 18th birthday. Section MC 9(3) ends the Commissioner's
    period on or before the first instalment day of the next calendar year, so
    ending on 31 December is a modelling choice at or just before that limit.
    """
    sixteenth = add_months(birth, SIXTEEN_YEARS)
    eighteenth = add_months(birth, EIGHTEEN_YEARS)
    year_after = (eighteenth.astype("datetime64[Y]") + 1).astype("datetime64[D]")
    end_date = np.where(
        independent,
        sixteenth,
        np.where(qualifying_18, year_after, eighteenth),
    )
    start = offsets(np.maximum(birth, year_start), year_start, n_days)
    end = offsets(end_date, year_start, n_days)
    counted = counted & (end > start)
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


def family_tax_credit_amount(counts, eldest, subsequent):
    """Section MD 3: eldest and other dependent children, by day, ÷ 365."""
    total = np.zeros(len(counts))
    for days, (eldest_rate, subsequent_rate) in segments(eldest, subsequent):
        block = counts[:, days]
        total += np.count_nonzero(block >= 1, axis=1) * eldest_rate
        total += np.maximum(block - 1, 0).sum(axis=1) * subsequent_rate
    return total / DAYS_DIVISOR


def weekly_amount(entitled, counts, base, additional):
    """Section MD 10: amount A plus amount B per child over 3, by whole week.

    Weeks run from the family's first entitled day, and a week counts when
    the family is entitled on all 7 days. Each week takes the amounts in
    force, and the number of children, on its last day; no source sets how a
    week that straddles a rate change is paid, so this is a modelling choice.
    """
    n_families, n_days = entitled.shape
    rows = np.arange(n_families)
    first = np.argmax(entitled, axis=1)
    cumulative = np.zeros((n_families, n_days + 1), dtype=np.int32)
    cumulative[:, 1:] = np.cumsum(entitled, axis=1, dtype=np.int32)
    total = np.zeros(n_families)
    for week in range(n_days // 7):
        begin = np.minimum(first + 7 * week, n_days)
        stop = np.minimum(first + 7 * week + 7, n_days)
        whole = (stop - begin == 7) & (
            cumulative[rows, stop] - cumulative[rows, begin] == 7
        )
        last = np.maximum(stop - 1, 0)
        children = np.maximum(counts[rows, last], IWTC_MINIMUM_CHILDREN)
        rate = base[last] + additional[last] * (children - IWTC_MINIMUM_CHILDREN)
        total += np.where(whole, rate, 0)
    return total / WEEKS_DIVISOR


def abatement_amount(entitled, income, thresholds, rates):
    """Section MD 13: rate per complete dollar over the threshold, × days ÷ 365."""
    total = np.zeros(len(income))
    for days, (threshold, rate) in segments(thresholds, rates):
        entitled_days = np.count_nonzero(entitled[:, days], axis=1)
        excess = np.floor(np.maximum(income - threshold, 0))
        total += excess * rate * entitled_days
    return total / DAYS_DIVISOR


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
        full_year_abatement = np.floor(np.maximum(income - threshold, 0)) * (
            abatement_rate
        )
        total += exempt[:, days].sum(axis=1) * rate
        block = abatable[:, days]
        for children in range(1, int(block.max(initial=0)) + 1):
            days_with = np.count_nonzero(block == children, axis=1)
            total += days_with * np.maximum(children * rate - full_year_abatement, 0)
    return total / DAYS_DIVISOR

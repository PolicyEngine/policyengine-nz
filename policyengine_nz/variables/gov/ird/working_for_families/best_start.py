"""Best Start Tax Credit calculation for Working for Families."""

from policyengine_nz.model_api import *

from policyengine_nz.working_for_families import (
    MAX_MONTHS,
    ONE_YEAR,
    add_months,
    best_start_periods,
    best_start_sums,
    birth_dates,
    daily_counts,
    daily_rates,
    daily_values,
    entity_values,
    iso_dates,
    offsets,
    stored,
    tax_year_days,
    values_at_dates,
)

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


def best_start_ranges(family, period, parameters):
    """Return each member's exempt and abatable Best Start days, as [start, end).

    The cohort rule is read only at the birth and due dates of a child with
    days in the tax year under the age limit, and the first-year exemption
    only at the birth date of such a child whom the cohort rule makes eligible
    and who is under one on one of those days. Other members' dates, a
    caregiver's included, could change no result, so a reform row that applies
    only on them is not read.
    """
    days = tax_year_days(period)
    year_start = days[0]
    n_days = len(days)
    p = parameters.gov.ird.working_for_families.best_start
    members = family.members
    birth = birth_dates(
        entity_values(members, "child_birth_date", period),
        entity_values(members, "age", period),
        year_start,
    )
    due = iso_dates(entity_values(members, "child_due_date", period), "child_due_date")
    cohort = p.eligibility.eligible_by_birth_date
    age_limit = p.eligibility.max_age_months
    max_months = int(daily_values(age_limit, days[:1], MAX_MONTHS, 1)[0])
    start = entity_values(members, "wff_child_start_day", period)
    end = entity_values(members, "wff_child_end_day", period)
    limit = offsets(add_months(birth, max_months), year_start, n_days)
    candidate = np.minimum(end, limit) > start
    unread = np.datetime64("NaT", "D")
    eligible = values_at_dates(
        cohort, np.where(candidate, birth, unread)
    ) | values_at_dates(cohort, np.where(candidate, due, unread))
    infant = offsets(add_months(birth, ONE_YEAR), year_start, n_days) > start
    first_year_exempt = values_at_dates(
        p.income_test.first_year_exempt_by_birth_date,
        np.where(candidate & eligible & infant, birth, unread),
    )
    return best_start_periods(
        birth,
        year_start,
        n_days,
        start,
        end,
        max_months,
        eligible,
        first_year_exempt,
    )


def best_start_children(family, period, parameters):
    """Count each family's exempt and abatable Best Start children on each day."""
    n_days = len(tax_year_days(period))
    first_day = entity_values(family, "wff_caregiver_first_day", period)[:, None]
    qualifies = np.arange(n_days) >= first_day
    return [
        where(
            qualifies,
            daily_counts(family.members_entity_id, family.count, *days_paid, n_days),
            0,
        )
        for days_paid in best_start_ranges(family, period, parameters)
    ]


class best_start(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Best Start Tax Credit"
    documentation = (
        "Sections MG 1 to MG 3. Each child born, or due to be born "
        "(child_due_date), on or after 1 July 2018 counts from birth, or from "
        "1 April, until the day before their third birthday, on days when a "
        "caregiver qualifies, at the annual amount × days ÷ 365. A child born "
        "before 1 April 2026 is not abated before their first birthday; a "
        "child born on or after that date is abated from birth. On each day, "
        "one family abatement (the abatement rate per complete dollar of "
        "best_start_family_income over the threshold) reduces the total for "
        "the abatable children, never below zero. The income is rounded to the "
        "nearest cent before its complete dollars over the threshold are "
        "counted. "
        "Inland Revenue's IR271 tables show that shared abatement for children "
        "who are all abatable for the whole year, and the model applies it to "
        "every mix of children. Without child_birth_date the model takes 1 "
        "October of the birth year implied by age at 31 March. Shared care "
        "(section MG 2(5)), protected months "
        "(section MG 4), the four weeks after a child's death (section MG "
        "2(3)) and the parental leave and parental tax credit exclusions "
        "(section MC 6(c)) are not modelled."
    )
    reference = (
        ACT + "LMS63782.html",
        ACT + "LMS63785.html",
        ACT + "LMS63788.html",
        "https://www.ird.govt.nz/working-for-families/types/best-start",
    )
    unit = NZD

    def formula(family, period, parameters):
        days = tax_year_days(period)
        p = parameters.gov.ird.working_for_families.best_start
        exempt, abatable = best_start_children(family, period, parameters)
        total, denominator = best_start_sums(
            exempt,
            abatable,
            entity_values(family, "best_start_family_income", period),
            daily_values(p.rates.annual_rate, days),
            daily_values(p.income_test.threshold, days),
            daily_rates(p.income_test.abatement_rate, days),
        )
        return stored(total, denominator)

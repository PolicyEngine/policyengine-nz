"""Best Start Tax Credit calculation for Working for Families."""

from policyengine_nz.model_api import *

from policyengine_nz.working_for_families import (
    best_start_amount,
    best_start_periods,
    birth_dates,
    daily_counts,
    daily_values,
    tax_year_days,
    values_at_dates,
)

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


class best_start(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Best Start Tax Credit"
    documentation = (
        "Sections MG 1 to MG 3. Each child born on or after 1 July 2018 "
        "counts from birth, or from 1 April, until the day before their third "
        "birthday, at the annual amount × days ÷ 365. A child born before 1 "
        "April 2026 is not abated before their first birthday; a child born "
        "on or after that date is abated from birth. On each day, one "
        "family abatement (the abatement rate per complete dollar of family "
        "income over the threshold) reduces the total for the abatable "
        "children, "
        "never below zero, following Inland Revenue's published multi-child "
        "tables. Without child_birth_date the model takes 1 October of the "
        "birth year implied by age at 31 March. Shared care (section MG "
        "2(5)), protected months (section MG 4) and the parental leave and "
        "parental tax credit exclusions (section MC 6(c)) are not modelled."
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
        year_start = days[0]
        n_days = len(days)
        p = parameters.gov.ird.working_for_families.best_start
        members = family.members
        birth = birth_dates(
            members("child_birth_date", period), members("age", period), year_start
        )
        max_months = int(daily_values(p.eligibility.max_age_months, days[:1])[0])
        exempt, abatable = best_start_periods(
            birth,
            year_start,
            n_days,
            members("wff_child_start_day", period),
            members("wff_child_end_day", period),
            max_months,
            values_at_dates(p.eligibility.eligible_by_birth_date, birth),
            values_at_dates(p.income_test.first_year_exempt_by_birth_date, birth),
        )
        family_index = family.members_entity_id
        amount = best_start_amount(
            daily_counts(family_index, family.count, *exempt, n_days),
            daily_counts(family_index, family.count, *abatable, n_days),
            family("family_income", period),
            daily_values(p.rates.annual_rate, days),
            daily_values(p.income_test.threshold, days),
            daily_values(p.income_test.abatement_rate, days),
        )
        return where(family("wff_eligible_caregiver", period), amount, 0)

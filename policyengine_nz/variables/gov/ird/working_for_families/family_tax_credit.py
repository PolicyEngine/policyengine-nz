"""Family Tax Credit and the shared Working for Families abatement."""

from policyengine_nz.model_api import *

from policyengine_nz.working_for_families import (
    abatement_amount,
    child_counts,
    daily_values,
    family_tax_credit_amount,
    tax_year_days,
)

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


class family_tax_credit_before_abatement(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Family Tax Credit before abatement"
    documentation = (
        "Section MD 3: on each day of the tax year, the eldest dependent "
        "child's amount plus the other amount for each other dependent child, "
        "summed and divided by 365. A child counts from birth, or from 1 "
        "April, to the end of their days as a child (see wff_child_start_day). "
        "Children for whom a care payment is made do not count. Shared care "
        "(section MD 3(7)) is not modelled."
    )
    reference = (ACT + "DLM1518515.html", ACT + "DLM1518498.html")
    unit = NZD

    def formula(family, period, parameters):
        days = tax_year_days(period)
        p = parameters.gov.ird.working_for_families.family_tax_credit_rates.rates
        counts = child_counts(
            family,
            period,
            len(days),
            exclude=family.members("wff_care_payment_child", period),
        )
        amount = family_tax_credit_amount(
            counts,
            daily_values(p.eldest_child, days),
            daily_values(p.subsequent_child, days),
        )
        return where(family("wff_eligible_caregiver", period), amount, 0)


class family_credit_abatement(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Shared Working for Families abatement"
    documentation = (
        "Section MD 13: the full-year abatement, a rate per complete dollar of "
        "family income over the threshold, times the days in the entitlement "
        "period divided by 365. The entitlement period is the days the family "
        "qualifies for the Family Tax Credit or the In-Work Tax Credit. "
        "Section MD 2(2)(c) applies it to the Family Tax Credit first and the "
        "In-Work Tax Credit second. Protected months (section MD 14) are not "
        "modelled."
    )
    reference = (ACT + "DLM1518553.html", ACT + "DLM1518512.html")
    unit = NZD

    def formula(family, period, parameters):
        days = tax_year_days(period)
        p = parameters.gov.ird.working_for_families
        thresholds = p.family_tax_credit_income_test.thresholds
        ftc_children = child_counts(
            family,
            period,
            len(days),
            exclude=family.members("wff_care_payment_child", period),
        )
        all_children = child_counts(family, period, len(days))
        iwtc_eligible = family("in_work_tax_credit_eligible", period)
        eligible = family("wff_eligible_caregiver", period)
        entitled = (
            (ftc_children >= 1) | ((all_children >= 1) & iwtc_eligible[:, None])
        ) & eligible[:, None]
        return abatement_amount(
            entitled,
            family("family_income", period),
            daily_values(thresholds.full_payment_threshold, days),
            daily_values(thresholds.abatement_rate, days),
        )


class family_tax_credit(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Family Tax Credit"
    documentation = (
        "Family Tax Credit after the shared abatement, which reduces it first "
        "(sections MD 1 and MD 2(2)(c)), never below zero (section MA 4)."
    )
    reference = (
        ACT + "DLM1518504.html",
        ACT + "DLM1518512.html",
        ACT + "DLM1518413.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        return max_(
            0,
            family("family_tax_credit_before_abatement", period)
            - family("family_credit_abatement", period),
        )

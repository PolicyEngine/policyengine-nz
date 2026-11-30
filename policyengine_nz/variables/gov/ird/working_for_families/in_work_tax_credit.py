"""In-Work Tax Credit calculation for Working for Families."""

from policyengine_nz.model_api import *

from policyengine_nz.working_for_families import (
    caregivers,
    child_counts,
    daily_values,
    tax_year_days,
    weekly_amount,
)

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


class work_hours_per_week(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Work hours per week"
    documentation = (
        "Average hours worked per week. No credit reads it, since section MD "
        "9 sets no hours test for the In-Work Tax Credit. It is kept for the "
        "full-time earner test of the Minimum Family Tax Credit (section MA "
        "7), which the model does not yet compute."
    )
    reference = ACT + "DLM1518419.html"


class in_work_tax_credit_earner(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Earner for the In-Work Tax Credit"
    documentation = (
        "Section MD 9: has employment income or self-employment income, "
        "including a business carried on at a loss. The model treats an "
        "earner as earning in every week of the tax year. The close-company "
        "shareholder route (section MD 9(1)(b)) and the 14-day concession "
        "(section MD 9(6)) are not modelled."
    )
    reference = ACT + "DLM1518532.html"

    def formula(person, period, parameters):
        return (person("employment_income", period) > 0) | (
            person("self_employment_income", period) != 0
        )


class in_work_tax_credit_disqualifying_benefit(Variable):
    value_type = bool
    entity = Family
    definition_period = YEAR
    label = "Caregiver receives a main benefit or student grants excluded by MD 8"
    documentation = (
        "Section MD 8(a) and (b): a caregiver or their partner receives a main "
        "benefit, or a student basic grant and independent circumstances "
        "grant. By default, true when a caregiver has "
        "receiving_jobseeker_support set; set it directly for other main "
        "benefits or the grants. It blocks only the In-Work Tax Credit. The "
        "veterans' payments in section MD 8(c) also bar the other credits, "
        "through wff_veterans_payment."
    )
    reference = (ACT + "DLM1518530.html", ACT + "DLM1518484.html")

    def formula(family, period, parameters):
        caregiver = caregivers(family, period, Family.PARENT)
        return family.any(
            caregiver & family.members("receiving_jobseeker_support", period)
        )


class in_work_tax_credit_eligible(Variable):
    value_type = bool
    entity = Family
    definition_period = YEAR
    label = "Family meets the In-Work Tax Credit requirements other than a child"
    documentation = (
        "A qualifying caregiver (sections MC 3 and MC 6), a caregiver or "
        "partner who is an earner (section MD 9), and no benefit excluded by "
        "section MD 8. Days with a child (section MD 6) are counted "
        "separately."
    )
    reference = (
        ACT + "DLM1518526.html",
        ACT + "DLM1518530.html",
        ACT + "DLM1518532.html",
    )

    def formula(family, period, parameters):
        caregiver = caregivers(family, period, Family.PARENT)
        earner = family.any(
            caregiver & family.members("in_work_tax_credit_earner", period)
        )
        return (
            family("wff_eligible_caregiver", period)
            & earner
            & ~family("in_work_tax_credit_disqualifying_benefit", period)
        )


class in_work_tax_credit_before_abatement(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "In-Work Tax Credit before abatement"
    documentation = (
        "Section MD 10: amount A plus amount B for each child over 3, times "
        "the whole weeks of entitlement, divided by 52. A full year has 52 "
        "whole weeks. Weeks run from the first day the family has a child "
        "and meets the other requirements, and each week takes the amounts in "
        "force on its last day. That choice sets how a rate change in the "
        "middle of a week is paid, such as the 31 July 2024 increase at the "
        "boundary between sections MF 4J and MF 4K, and no source settles it. "
        "Children for whom a care payment is made count (section MD 6(2))."
    )
    reference = (
        ACT + "DLM1518534.html",
        ACT + "DLM1518526.html",
        ACT + "LMS967336.html",
        ACT + "LMS967342.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        days = tax_year_days(period)
        p = parameters.gov.ird.working_for_families.in_work_tax_credit.rates
        counts = child_counts(family, period, len(days))
        entitled = (counts >= 1) & family("in_work_tax_credit_eligible", period)[
            :, None
        ]
        return weekly_amount(
            entitled,
            counts,
            daily_values(p.base_rate, days),
            daily_values(p.additional_child_rate, days),
        )


class in_work_tax_credit(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "In-Work Tax Credit"
    documentation = (
        "In-Work Tax Credit after the part of the shared abatement that the "
        "Family Tax Credit does not absorb (section MD 2(2)(c)), never below "
        "zero (section MA 4)."
    )
    reference = (
        ACT + "DLM1518504.html",
        ACT + "DLM1518512.html",
        ACT + "DLM1518534.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        remaining = max_(
            0,
            family("family_credit_abatement", period)
            - family("family_tax_credit_before_abatement", period),
        )
        return max_(
            0, family("in_work_tax_credit_before_abatement", period) - remaining
        )

"""In-Work Tax Credit calculation for Working for Families."""

from datetime import date

from policyengine_nz.model_api import *

from policyengine_nz.variables.gov.ird.working_for_families.family_tax_credit import (
    credits,
)
from policyengine_nz.working_for_families import (
    caregivers,
    entity_values,
    family_any,
    iso_dates,
    offsets,
    require_order,
    stored,
    tax_year,
)

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


class work_hours_per_week(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Work hours per week"
    documentation = (
        "Average hours worked per week. Section MD 9 sets no hours test for "
        "the In-Work Tax Credit; this input is used as the default weekly "
        "PAYE hours for the full-time earner test of the Minimum Family Tax "
        "Credit (section MA 7) when mftc_paye_hours_per_week is unset. "
        "It also supplies the Jobseeker Support full-time test when "
        "jobseeker_weekly_work_hours is negative or unset."
    )
    reference = ACT + "DLM1518419.html"


class InWorkTaxCreditEarnerStatus(Enum):
    AUTOMATIC = "Automatic"
    YES = "An earner"
    NO = "Not an earner"


class in_work_tax_credit_earner_status(Variable):
    value_type = Enum
    possible_values = InWorkTaxCreditEarnerStatus
    default_value = InWorkTaxCreditEarnerStatus.AUTOMATIC
    entity = Person
    definition_period = YEAR
    label = "Whether the person is an earner for the In-Work Tax Credit"
    documentation = (
        "Set YES or NO to state whether the person is an earner under section "
        "MD 9. AUTOMATIC reads the person's employment and self-employment "
        "income, and takes any net business income or loss as a sign that the "
        "business had income (section MD 9(2)(c)). Net amounts cannot show "
        "that, so set NO for a person whose business had expenses and no "
        "income and who has no other qualifying income, and YES for a "
        "business whose income and expenses net to zero, or for the "
        "close-company route in section MD 9(1)(b)."
    )
    reference = ACT + "DLM1518532.html"


class in_work_tax_credit_earner(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Earner for the In-Work Tax Credit"
    documentation = (
        "Section MD 9, from in_work_tax_credit_earner_status. Under AUTOMATIC, "
        "a person is an earner when they have employment income above zero or "
        "any self-employment income, including a loss, or deducted losses of a "
        "separate self-employment activity. A loss is taken as a sign that the "
        "business had income below its expenses: set the status to NO for one "
        "that had none. An amount that is not a number (NaN) counts as no "
        "income. An annual amount cannot show which "
        "weeks it was earned in, so the earner counts in every week of the tax "
        "year unless the family gives in_work_tax_credit_first_day or "
        "in_work_tax_credit_last_day."
    )
    reference = ACT + "DLM1518532.html"

    def formula(person, period, parameters):
        status = entity_values(person, "in_work_tax_credit_earner_status", period)
        options = status.possible_values
        business = entity_values(person, "self_employment_income", period)
        has_earnings = (
            (entity_values(person, "employment_income", period) > 0)
            | ((business != 0) & ~np.isnan(business))
            | (entity_values(person, "self_employment_activity_losses", period) > 0)
        )
        return where(status == options.AUTOMATIC, has_earnings, status == options.YES)


class in_work_tax_credit_excluded_payment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receives a payment that section MD 8 excludes"
    documentation = (
        "Whether the person receives a main benefit that the model doesn't "
        "read for itself (section MD 8(a)), "
        "or a student basic grant and independent circumstances grant (section "
        "MD 8(b)). It blocks only the In-Work Tax Credit, for the person and "
        "their partner. The model reads receiving_jobseeker_support and any "
        "amount of sole_parent_support, supported_living_payment, youth_payment "
        "or young_parent_payment. It calculates the last three from 1 April "
        "2026, so they no longer need to be entered here from then on."
    )
    reference = ACT + "DLM1518530.html"


class in_work_tax_credit_first_day(Variable):
    value_type = str
    entity = Family
    definition_period = YEAR
    label = "First day the family meets the In-Work Tax Credit work and benefit tests"
    documentation = (
        "ISO date such as 2026-09-28, or empty. Set this date, "
        "in_work_tax_credit_last_day or both when the family meets sections "
        "MD 8 and MD 9 for part of the tax year: when work starts or stops, "
        "when a main benefit starts or stops, or when the 14-day concession in "
        "section MD 9(6) applies. On the days the dates cover, the family meets "
        "the earner, benefit and student grant tests in place of the annual "
        "tests, and a veterans' payment still bars the credit for the whole "
        "year. Give the first day alone when the tests start to be met during "
        "the year, the last day alone when they stop, or both for one unbroken "
        "range. A last day before the first day raises an error."
    )
    reference = (ACT + "DLM1518530.html", ACT + "DLM1518532.html")


class in_work_tax_credit_last_day(Variable):
    value_type = str
    entity = Family
    definition_period = YEAR
    label = "Last day the family meets the In-Work Tax Credit work and benefit tests"
    documentation = (
        "ISO date such as 2027-01-31, or empty. See in_work_tax_credit_first_day."
    )
    reference = (ACT + "DLM1518530.html", ACT + "DLM1518532.html")


def known_days(family, period):
    """Return the given first and last days, with NaT where they are empty."""
    names = ("in_work_tax_credit_first_day", "in_work_tax_credit_last_day")
    first, last = (
        iso_dates(entity_values(family, name, period), name) for name in names
    )
    require_order(first, last, *names)
    return first, last


class in_work_tax_credit_start_day(Variable):
    value_type = int
    entity = Family
    definition_period = YEAR
    label = "First day the In-Work Tax Credit work and benefit tests can be met"
    documentation = (
        "Days from 1 April to in_work_tax_credit_first_day, or 0 when it is empty."
    )
    reference = ACT + "DLM1518532.html"

    def formula(family, period, parameters):
        year_start, year_end = tax_year(period)
        n_days = int((year_end - year_start).astype(int))
        first, _ = known_days(family, period)
        return where(np.isnat(first), 0, offsets(first, year_start, n_days))


class in_work_tax_credit_end_day(Variable):
    value_type = int
    entity = Family
    definition_period = YEAR
    label = "Day after the last day the In-Work Tax Credit tests can be met"
    documentation = (
        "Days from 1 April to the day after in_work_tax_credit_last_day, or "
        "the days in the year when it is empty."
    )
    reference = ACT + "DLM1518532.html"

    def formula(family, period, parameters):
        year_start, year_end = tax_year(period)
        n_days = int((year_end - year_start).astype(int))
        _, last = known_days(family, period)
        day_after = offsets(last + np.timedelta64(1, "D"), year_start, n_days)
        return where(np.isnat(last), n_days, day_after)


class in_work_tax_credit_eligible(Variable):
    value_type = bool
    entity = Family
    definition_period = YEAR
    label = "Family meets the In-Work Tax Credit work and benefit tests"
    documentation = (
        "A caregiver is an earner (section MD 9), and no caregiver receives a "
        "payment that section MD 8 excludes: Jobseeker Support or another main "
        "benefit, the student grants, or a veterans' payment. A family that "
        "gives in_work_tax_credit_first_day or in_work_tax_credit_last_day "
        "meets the earner, benefit and student grant tests on the days they "
        "cover. A veterans' payment bars the credit for the whole year, with "
        "or without dates. Days with a child and a qualifying caregiver (sections MD 5 "
        "and MD 6) are counted separately."
    )
    reference = (
        ACT + "DLM1518526.html",
        ACT + "DLM1518530.html",
        ACT + "DLM1518532.html",
    )

    def formula(family, period, parameters):
        members = family.members
        caregiver = caregivers(family, period, Family.PARENT)
        earner = family_any(
            family,
            caregiver & entity_values(members, "in_work_tax_credit_earner", period),
        )
        sps_paid = entity_values(members, "sole_parent_support", period) > 0
        sps_excluded = (
            sps_paid
            if period.start.date >= date(2022, 4, 1)
            else sps_paid
            | entity_values(members, "receiving_sole_parent_support", period)
        )
        slp_paid = entity_values(members, "supported_living_payment", period) > 0
        slp_excluded = (
            slp_paid
            if period.start.date >= date(2026, 4, 1)
            else slp_paid
            | entity_values(members, "receiving_supported_living_payment", period)
        )
        youth_support_paid = (entity_values(members, "youth_payment", period) > 0) | (
            entity_values(members, "young_parent_payment", period) > 0
        )
        excluded = family_any(
            family,
            caregiver
            & (
                (
                    entity_values(members, "receiving_jobseeker_support", period)
                    & (
                        ~entity_values(
                            members, "jobseeker_support_ended_by_full_time_work", period
                        )
                        | entity_values(
                            members, "jobseeker_partner_has_main_benefit", period
                        )
                    )
                )
                | sps_excluded
                | slp_excluded
                | youth_support_paid
                | entity_values(members, "in_work_tax_credit_excluded_payment", period)
            ),
        )
        veterans = family_any(
            family, caregiver & entity_values(members, "wff_veterans_payment", period)
        )
        first, last = known_days(family, period)
        dated = ~np.isnat(first) | ~np.isnat(last)
        return (dated | (earner & ~excluded)) & ~veterans


class in_work_tax_credit_before_abatement(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "In-Work Tax Credit before abatement"
    documentation = (
        "Section MD 10: amount A plus amount B for each child over 3, times "
        "the whole weeks of entitlement, divided by 52. A full year has 52 "
        "whole weeks. Weeks run from the first day of each unbroken run of "
        "days on which the family has a child and meets the other "
        "requirements, and each week takes the amounts in force, and belongs "
        "to the entitlement period, on its last day. That choice sets how a "
        "rate change in the middle of a week is paid, such as the 31 July 2024 "
        "increase at the boundary between sections MF 4J and MF 4K, and no "
        "source settles it. "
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
        totals = credits(family, period, parameters, by_period=False)
        return stored(totals.iwtc, totals.denominator)


class in_work_tax_credit(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "In-Work Tax Credit"
    documentation = (
        "In-Work Tax Credit after the part of each entitlement period's "
        "abatement that its Family Tax Credit does not absorb (section MD "
        "2(2)(c)), never below zero (section MA 4)."
    )
    reference = (
        ACT + "DLM1518504.html",
        ACT + "DLM1518512.html",
        ACT + "DLM1518534.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        totals = credits(family, period, parameters)
        return stored(totals.net_iwtc, totals.denominator)

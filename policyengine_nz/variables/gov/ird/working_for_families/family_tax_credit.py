"""Family Tax Credit and the shared Working for Families abatement."""

from policyengine_nz.model_api import *

from policyengine_nz.variables.gov.ird.working_for_families.best_start import (
    best_start_children,
)
from policyengine_nz.working_for_families import (
    changes,
    child_counts,
    credit_sums,
    daily_rates,
    daily_values,
    entitlement_periods,
    entity_values,
    first_days,
    stored,
    supplement_children,
    tax_year_days,
)

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


def credit_children(family, period, n_days):
    """Return each day's children for the Family Tax Credit and In-Work Tax Credit."""
    day = np.arange(n_days)
    qualifies = day >= entity_values(family, "wff_caregiver_first_day", period)[:, None]
    works = entity_values(family, "in_work_tax_credit_eligible", period)[:, None] & (
        (day >= entity_values(family, "in_work_tax_credit_start_day", period)[:, None])
        & (day < entity_values(family, "in_work_tax_credit_end_day", period)[:, None])
    )
    # Children with a care payment (or paid Orphan's / Unsupported Child's Benefit)
    # count for the In-Work Tax Credit only (ITA 2007 s YA 1).
    children = child_counts(family, period, n_days)
    ob_ucb_paid = (
        np.asarray(
            entity_values(family.members, "orphans_benefit", period), dtype=np.float64
        )
        > 0.0
    ) | (
        np.asarray(
            entity_values(family.members, "unsupported_childs_benefit", period),
            dtype=np.float64,
        )
        > 0.0
    )
    dependent = child_counts(
        family,
        period,
        n_days,
        exclude=entity_values(family.members, "wff_care_payment_child", period)
        | ob_ucb_paid,
    )
    return where(qualifies, dependent, 0), where(qualifies & works, children, 0)


def credits(family, period, parameters, by_period=True):
    """Return each family's credits and abatement, exactly (see credit_sums).

    The amounts before abatement and the abatement do not depend on the
    entitlement periods, so by_period=False leaves each family one period.
    """
    days = tax_year_days(period)
    p = parameters.gov.ird.working_for_families
    rates = p.family_tax_credit_rates.rates
    thresholds = p.family_tax_credit_income_test.thresholds
    in_work = p.in_work_tax_credit.rates
    ftc_children, iwtc_children = credit_children(family, period, len(days))
    additional = daily_values(in_work.additional_child_rate, days)
    if by_period:
        starts = period_starts(
            family, period, parameters, ftc_children, iwtc_children, additional
        )
    else:
        starts = np.zeros(ftc_children.shape, dtype=bool)
        starts[:, 0] = True
    return credit_sums(
        starts,
        ftc_children,
        iwtc_children,
        entity_values(family, "family_income", period),
        daily_values(rates.eldest_child, days),
        daily_values(rates.subsequent_child, days),
        daily_values(in_work.base_rate, days),
        additional,
        daily_values(thresholds.full_payment_threshold, days),
        daily_rates(thresholds.abatement_rate, days),
    )


def period_starts(family, period, parameters, ftc_children, iwtc_children, additional):
    """Mark the first day of each entitlement period (see entitlement_periods)."""
    days = tax_year_days(period)
    p = parameters.gov.ird.working_for_families
    best_start_rate = daily_values(p.best_start.rates.annual_rate, days)
    best_start = sum(best_start_children(family, period, parameters))

    members = family.members
    start = entity_values(members, "wff_child_start_day", period)
    end = entity_values(members, "wff_child_end_day", period)
    care_payment = entity_values(members, "wff_care_payment_child", period)

    def starting(first, stop):
        return first_days(
            family.members_entity_id, family.count, first, stop, len(days)
        )

    # Each change of amount is a change in the number of children paid for at
    # a rate that is not zero that day.
    return entitlement_periods(
        starting(start, where(care_payment, start, end)),
        changes(ftc_children, lambda count: count),
        changes(iwtc_children, lambda count: count >= 1),
        changes(iwtc_children, supplement_children) & (additional != 0),
        changes(best_start, lambda count: count >= 1),
        changes(best_start, lambda count: count) & (best_start_rate != 0),
    )


class family_tax_credit_before_abatement(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Family Tax Credit before abatement"
    documentation = (
        "Section MD 3: on each day of the tax year, the eldest dependent "
        "child's amount plus the other amount for each other dependent child, "
        "summed and divided by 365. A child counts from birth, or from 1 "
        "April, to the end of their days as a child (see wff_child_start_day), "
        "on days when a caregiver qualifies (see wff_caregiver_first_day). "
        "Children for whom a care payment is made do not count. Shared care "
        "(section MD 3(7)) is not modelled."
    )
    reference = (ACT + "DLM1518515.html", ACT + "DLM1518498.html")
    unit = NZD

    def formula(family, period, parameters):
        totals = credits(family, period, parameters, by_period=False)
        return stored(totals.ftc, totals.denominator)


class family_credit_abatement(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Shared Working for Families abatement"
    documentation = (
        "Section MD 13: the full-year abatement, a rate per complete dollar of "
        "family income over the threshold, times the days in each entitlement "
        "period divided by 365, summed over the year's entitlement periods "
        "before any limit to the credits. A new entitlement period starts when "
        "a child starts or stops counting for the Family Tax Credit (section MC "
        "8(1)(c) and (d)), when the family starts or stops qualifying for it, "
        "for the In-Work Tax Credit or for Best Start, and when a change in the "
        "number of children changes the amount of the In-Work Tax Credit "
        "(section MD 10(3)(c) pays amount B from the fourth child) or of Best "
        "Start at that day's amounts (sections MC 8 and MC 11; section MC 1(2) "
        "makes Best Start part of the WFF tax credit, whose composition section "
        "MC 8(1)(e) keeps fixed in a period). A child for whom a care payment is "
        "made counts only for the In-Work Tax Credit and Best Start (section YA "
        "1), so a change in those children that changes neither a credit's "
        "amount nor whether the family qualifies for it starts no period, such "
        "as a third birthday on the day another such child is born, or a fourth "
        "child's 18th birthday under a reform that sets amount B to zero. Family "
        "income is rounded to the nearest cent before its complete dollars over "
        "the threshold are counted. Family income covers the "
        "whole year: the model assumes one relationship status for the year, "
        "and income that comes evenly through it, even for a family that "
        "qualifies for part of the year. Protected months (section MD 14) are "
        "not modelled."
    )
    reference = (
        ACT + "DLM1518553.html",
        ACT + "DLM1518475.html",
        ACT + "DLM1518488.html",
        ACT + "DLM1518498.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        totals = credits(family, period, parameters, by_period=False)
        return stored(totals.abatement, totals.denominator)


class family_tax_credit(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Family Tax Credit"
    documentation = (
        "Family Tax Credit after the shared abatement, which reduces it first "
        "(sections MD 1 and MD 2(2)(c)), never below zero (section MA 4). Each "
        "entitlement period's abatement reduces that period's credit only."
    )
    reference = (
        ACT + "DLM1518504.html",
        ACT + "DLM1518512.html",
        ACT + "DLM1518413.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        totals = credits(family, period, parameters)
        return stored(totals.net_ftc, totals.denominator)

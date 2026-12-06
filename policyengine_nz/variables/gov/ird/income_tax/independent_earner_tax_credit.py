"""Independent earner tax credit (Income Tax Act 2007, subpart LC)."""

from datetime import date

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.ird.income_tax.taxable_income import (
    benefit_recipients,
)

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"
FIRST_MODELED_START = date(2021, 4, 1)
LC14_PARAM_DATE = "2024-04-01"
LC15_PARAM_DATE = "2024-07-31"


def _check_modeled_period(period):
    if period.start.date < FIRST_MODELED_START:
        raise ValueError(
            f"Independent earner tax credit is modeled from the 2021-22 tax year "
            f"(period 2022) onwards; got period {period}."
        )


def _is_2025_split_year(period) -> bool:
    """Return True when period represents the 2024-25 split tax year (ss LC 14 & LC 15)."""
    return period.unit == YEAR and period.start.date in (
        date(2025, 1, 1),
        date(2024, 4, 1),
    )


def _wff_parent_exclusion(person, period):
    """Return True for a parent in a family with positive modelled WFF credits.

    Section LC 13(1)(d) and (e) exclude a person who is (or whose partner is)
    both entitled to and receiving a Working for Families tax credit. Because
    the model has no separate WFF receipt flag, a positive modelled Family Tax
    Credit, In-Work Tax Credit or Best Start amount stands in for entitlement
    and receipt.
    """
    is_parent = person.has_role(Family.PARENT)
    if not np.any(is_parent):
        return np.zeros(person.count, dtype=bool)
    wff_period = period
    if period.unit == YEAR and period.start.month == 4 and period.start.day == 1:
        wff_period = f"{period.start.year + 1}"
    family_wff = (
        person.family("family_tax_credit", wff_period)
        + person.family("in_work_tax_credit", wff_period)
        + person.family("best_start", wff_period)
    )
    return is_parent & (family_wff > 0)


def _has_ietc_exclusion(person, period):
    """Return True when a modelled year-level IETC exclusion holds.

    Assumes the person is resident in New Zealand and receives no veteran's
    pension, minimum family tax credit, or overseas equivalent.
    """
    return benefit_recipients(person, period) | _wff_parent_exclusion(person, period)


def _validate_bounds(values, upper, name):
    finite = np.isfinite(values)
    if np.any(~finite):
        raise ValueError(f"{name} must be finite.")
    if np.any((values < 0) | (values > upper)):
        raise ValueError(f"{name} must lie between 0 and {upper}.")
    if np.any(values != np.trunc(values)):
        raise ValueError(f"{name} must be whole numbers.")


def _full_year_credit(net_income, amount, min_income, threshold, rate):
    net = np.asarray(net_income, dtype=np.float64)
    eligible = np.isfinite(net) & (net >= float(min_income))
    complete_dollars_over = np.floor(np.maximum(net - float(threshold), 0.0))
    return np.where(
        eligible,
        np.maximum(float(amount) - float(rate) * complete_dollars_over, 0.0),
        0.0,
    )


class independent_earner_tax_credit_credit_period_months(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    label = "Independent earner tax credit credit-period months"
    documentation = (
        "Whole months in the tax year during which the person qualifies for "
        "the independent earner tax credit (section LC 13(6)). Defaults to 12 "
        "when no modelled year-level exclusion holds (Jobseeker Support, NZ "
        "Superannuation, or a parent in a family with positive modelled "
        "Working for Families credits) and 0 when an exclusion holds. Set "
        "explicitly to override for part-year benefit receipt or residence "
        "(sentinel -1 defers to the exclusion-based default)."
    )
    reference = (ACT + "DLM1517226.html",)

    def formula(person, period, parameters):
        _check_modeled_period(period)
        return where(_has_ietc_exclusion(person, period), 0.0, float(MONTHS_IN_YEAR))


class independent_earner_tax_credit_lc14_credit_period_days(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    label = "Independent earner tax credit 2024-25 s LC 14 credit-period days"
    documentation = (
        "Whole days in the 1 April to 30 July 2024 part of the 2024-25 tax "
        "year (section LC 14(6)) during which the person qualifies for the "
        "independent earner tax credit. Defaults to 121 when no modelled "
        "exclusion holds and 0 when one holds (sentinel -1 defers to the "
        "exclusion-based default)."
    )
    reference = (ACT + "LMS964785.html",)

    def formula(person, period, parameters):
        _check_modeled_period(period)
        days = float(
            parameters(
                LC14_PARAM_DATE
            ).gov.ird.income_tax.independent_earner_tax_credit.transition_2025.lc14_days
        )
        return where(_has_ietc_exclusion(person, period), 0.0, days)


class independent_earner_tax_credit_lc15_credit_period_days(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    label = "Independent earner tax credit 2024-25 s LC 15 credit-period days"
    documentation = (
        "Whole days in the 31 July 2024 to 31 March 2025 part of the 2024-25 "
        "tax year (section LC 15(6)) during which the person qualifies for "
        "the independent earner tax credit. Defaults to 244 when no modelled "
        "exclusion holds and 0 when one holds (sentinel -1 defers to the "
        "exclusion-based default)."
    )
    reference = (ACT + "LMS964792.html",)

    def formula(person, period, parameters):
        _check_modeled_period(period)
        days = float(
            parameters(
                LC15_PARAM_DATE
            ).gov.ird.income_tax.independent_earner_tax_credit.transition_2025.lc15_days
        )
        return where(_has_ietc_exclusion(person, period), 0.0, days)


class independent_earner_tax_credit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Independent earner tax credit"
    documentation = (
        "Annual independent earner tax credit under section LC 13 of the "
        "Income Tax Act 2007 (and split-year transitional sections LC 14 and "
        "LC 15 for the 2024-25 tax year, period 2025). Reads taxable_income "
        "as net income (which includes NZ Superannuation and Jobseeker "
        "Support from period 2023). Assumes the person is resident in New "
        "Zealand and receives no veteran's pension, minimum family tax "
        "credit, or overseas equivalent. Positive modelled Working for "
        "Families credits stand in for WFF entitlement and receipt for "
        "parents. Set independent_earner_tax_credit_credit_period_months "
        "(or the 2024-25 LC 14 / LC 15 day inputs) explicitly for part-year "
        "eligibility. Modeled from the 2021-22 tax year (period 2022) onwards."
    )
    reference = (
        ACT + "DLM1517226.html",
        ACT + "LMS964785.html",
        ACT + "LMS964792.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        _check_modeled_period(period)
        net_income = person("taxable_income", period)

        if _is_2025_split_year(period):
            p_lc14 = parameters(
                LC14_PARAM_DATE
            ).gov.ird.income_tax.independent_earner_tax_credit
            p_lc15 = parameters(
                LC15_PARAM_DATE
            ).gov.ird.income_tax.independent_earner_tax_credit
            year_days = float(p_lc14.transition_2025.year_days)
            max_lc14 = float(p_lc14.transition_2025.lc14_days)
            max_lc15 = float(p_lc15.transition_2025.lc15_days)

            raw_lc14 = np.asarray(
                person("independent_earner_tax_credit_lc14_credit_period_days", period),
                dtype=np.float64,
            )
            raw_lc15 = np.asarray(
                person("independent_earner_tax_credit_lc15_credit_period_days", period),
                dtype=np.float64,
            )
            if np.any(raw_lc14 == -1.0) or np.any(raw_lc15 == -1.0):
                excluded = _has_ietc_exclusion(person, period)
                lc14_days = np.where(
                    raw_lc14 == -1.0,
                    np.where(excluded, 0.0, max_lc14),
                    raw_lc14,
                )
                lc15_days = np.where(
                    raw_lc15 == -1.0,
                    np.where(excluded, 0.0, max_lc15),
                    raw_lc15,
                )
            else:
                lc14_days = raw_lc14
                lc15_days = raw_lc15

            _validate_bounds(
                lc14_days,
                max_lc14,
                "independent_earner_tax_credit_lc14_credit_period_days",
            )
            _validate_bounds(
                lc15_days,
                max_lc15,
                "independent_earner_tax_credit_lc15_credit_period_days",
            )
            lc14_credit = _full_year_credit(
                net_income,
                p_lc14.amount,
                p_lc14.minimum_income,
                p_lc14.abatement_threshold,
                p_lc14.abatement_rate,
            ) * (lc14_days / year_days)
            lc15_credit = _full_year_credit(
                net_income,
                p_lc15.amount,
                p_lc15.minimum_income,
                p_lc15.abatement_threshold,
                p_lc15.abatement_rate,
            ) * (lc15_days / year_days)
            return lc14_credit + lc15_credit

        p = parameters(period).gov.ird.income_tax.independent_earner_tax_credit
        raw_months = np.asarray(
            person("independent_earner_tax_credit_credit_period_months", period),
            dtype=np.float64,
        )
        if np.any(raw_months == -1.0):
            excluded = _has_ietc_exclusion(person, period)
            months = np.where(
                raw_months == -1.0,
                np.where(excluded, 0.0, float(MONTHS_IN_YEAR)),
                raw_months,
            )
        else:
            months = raw_months

        _validate_bounds(
            months,
            float(MONTHS_IN_YEAR),
            "independent_earner_tax_credit_credit_period_months",
        )
        return _full_year_credit(
            net_income,
            p.amount,
            p.minimum_income,
            p.abatement_threshold,
            p.abatement_rate,
        ) * (months / float(MONTHS_IN_YEAR))

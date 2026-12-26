"""Independent earner tax credit (Income Tax Act 2007, subpart LC)."""

from datetime import date

from policyengine_nz.model_api import (
    MONTHS_IN_YEAR,
    NZD,
    YEAR,
    Family,
    Person,
    Variable,
    np,
    where,
)
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
)
from policyengine_nz.working_for_families import entity_values

PART_L = (
    "https://www.legislation.govt.nz/act/public/2007/97/en/latest/parts/DLM1517891/"
)
FIRST_MODELED_YEAR = 2023
LC14_PARAM_DATE = "2024-04-01"
LC15_PARAM_DATE = "2024-07-31"


def _check_modeled_period(period):
    if (
        period.unit != YEAR
        or period.start.month != 1
        or period.start.day != 1
        or period.start.year < FIRST_MODELED_YEAR
    ):
        raise ValueError(
            "Independent earner tax credit requires a bare tax-year period "
            "starting on 1 January from 2023 (the 2022-23 tax year, starting "
            f"1 April 2022) onwards; got period {period}."
        )


def _is_2025_split_year(period) -> bool:
    """Return True for period 2025 (the 2024-25 split tax year under ss LC 14 and LC 15)."""
    return period.unit == YEAR and period.start.date == date(2025, 1, 1)


def _flat_float64(population, name, period):
    return np.asarray(entity_values(population, name, period), dtype=np.float64)


def _flat_bool(population, name, period):
    return np.asarray(entity_values(population, name, period), dtype=bool)


def _flat_family_float64(person, name, period):
    with np.errstate(invalid="ignore"):
        values = np.asarray(person.family(name, period), dtype=np.float64)
    if values.shape == (person.count, 1):
        values = values[:, 0]
    return values


def _wff_parent_exclusion(person, period):
    """Return True for a WFF caregiver in a family with positive modelled WFF credits.

    Matches ``working_for_families.caregivers`` by requiring the ``Family.PARENT``
    role and excluding members classified as ``wff_child_member`` (so a dependent
    child in a people-only situation is not excluded as a caregiver).

    From 30 March 2025 (2025 No 9 s 105), s LC 13(1)(d) and (e) exclude a
    person who is (or whose partner is) both entitled to and receiving a
    Working for Families tax credit; before 30 March 2025, entitlement alone
    triggered the exclusion. Because the model has no separate WFF receipt
    input, positive modelled Family Tax Credit, In-Work Tax Credit or Best
    Start stands in for that test in all modeled years.
    """
    is_caregiver = np.asarray(person.has_role(Family.PARENT), dtype=bool) & ~_flat_bool(
        person, "wff_child_member", period
    )
    if not np.any(is_caregiver):
        return np.zeros(person.count, dtype=bool)
    with np.errstate(invalid="ignore"):
        has_wff = (
            (_flat_family_float64(person, "family_tax_credit", period) > 0)
            | (_flat_family_float64(person, "in_work_tax_credit", period) > 0)
            | (_flat_family_float64(person, "best_start", period) > 0)
            | (_flat_family_float64(person, "minimum_family_tax_credit", period) > 0)
        )
    return is_caregiver & has_wff


def _benefit_exclusion(person, period):
    """Return True for anyone receiving a modelled main benefit, NZ Super, or veteran's pension.

    Under section LC 13(1)(a)-(c), exclusion turns on receiving a payment:
    checks positive modelled or supplied payment amounts for Jobseeker Support
    (including a linked partner's couple share), Sole Parent Support, Supported
    Living Payment, Youth Payment, Young Parent Payment and NZ Superannuation
    (so a nil-rate Jobseeker grant paying $0 does not exclude), plus the
    ``receiving_veterans_pension`` flag.
    """
    paid = (
        (_flat_float64(person, "jobseeker_support", period) > 0)
        | (_flat_float64(person, "sole_parent_support", period) > 0)
        | (_flat_float64(person, "supported_living_payment", period) > 0)
        | (_flat_float64(person, "youth_payment", period) > 0)
        | (_flat_float64(person, "young_parent_payment", period) > 0)
        | (_flat_float64(person, "nz_superannuation", period) > 0)
    )
    veterans = _flat_bool(person, "receiving_veterans_pension", period)
    return paid | veterans


def _has_ietc_exclusion(person, period):
    """Return True when a modelled year-level IETC exclusion holds.

    Assumes the person is resident in New Zealand and receives no overseas
    equivalent payment.
    """
    return _benefit_exclusion(person, period) | _wff_parent_exclusion(person, period)


def _taxable_income_float64(person, period):
    """Read taxable_income in float64, recovering exact cents from Core's float32."""
    raw = np.asarray(entity_values(person, "taxable_income", period))
    vals = np.asarray(calculation_amount(raw), dtype=np.float64)
    return np.maximum(vals, 0.0)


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
    thresh = float(threshold)
    eligible = np.isfinite(net) & (net >= float(min_income))
    thresh_cent = (
        np.isfinite(thresh) and abs(thresh) <= 1e13 and round(thresh, 2) == thresh
    )
    net_cent = np.isfinite(net) & (np.abs(net) <= 1e13) & (np.round(net, 2) == net)
    if thresh_cent:
        thresh_cents = round(thresh * 100.0)
        excess = np.where(
            net_cent,
            (np.round(net * 100.0) - thresh_cents) / 100.0,
            net - thresh,
        )
    else:
        excess = net - thresh
    complete_dollars_over = np.floor(np.maximum(excess, 0.0))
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
        "when no modelled year-level exclusion holds (positive Jobseeker "
        "Support including a linked partner's couple share, positive Sole "
        "Parent Support, Supported Living Payment, Youth Payment, Young "
        "Parent Payment or NZ Superannuation, receiving_veterans_pension, or a WFF caregiver in a "
        "family with positive modelled Working for Families credits) and 0 "
        "when an exclusion holds. Set explicitly to override for part-year "
        "benefit receipt or residence (sentinel -1 defers to the "
        "exclusion-based default; values are stored in float32 by Core)."
    )
    reference = (PART_L + "#DLM1949201",)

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
        "exclusion-based default; values are stored in float32 by Core)."
    )
    reference = (PART_L + "#LMS967327",)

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
        "tax year (section LC 15(6)) during which the person qualifies for the "
        "independent earner tax credit. Defaults to 244 when no modelled "
        "exclusion holds and 0 when one holds (sentinel -1 defers to the "
        "exclusion-based default; values are stored in float32 by Core)."
    )
    reference = (PART_L + "#LMS967330",)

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
        "LC 15 for the 2024-25 tax year, period 2025). Bare year N refers to "
        "the tax year ending on 31 March N (matching income_tax and Working "
        "for Families); non-January-1 year periods raise on cold evaluation "
        "(note that once bare year N is cached, Core's policyengine-core#526 "
        "cache key aliases same-month periods such as year:N-01-02 or "
        "month:N-01:12 to N before the formula runs), and Core answers a "
        "monthly request by dividing that calendar year's annual credit by "
        "12. Component incomes stored in Core's float32 are summed in exact "
        "cents by taxable_income and recovered to exact cents up to ~$131,072 "
        "per component (sub-cent fractions near a threshold round to the "
        "nearest float32 value in Core's storage); for larger offsetting "
        "income and loss components that need exact-cent netting, supply "
        "taxable_income directly. For 2024-25, the formula follows the "
        "statutory text of ss LC 14(6) and LC 15(6) (prorating each part by "
        "eligible whole days divided by 365, each floored at zero) rather "
        "than Inland Revenue's simplified 2025 IR3 worksheet (which applies "
        "fixed 121/365 and 244/365 weights and prorates the combined result "
        "by whole months). Excludes positive Jobseeker Support, Sole Parent "
        "Support, Supported Living Payment, Youth Payment, Young Parent "
        "Payment or NZ Superannuation, receiving_veterans_pension, and WFF caregivers in "
        "families with positive modelled WFF credits (FTC, IWTC, Best Start, "
        "or MFTC; for part-year WFF/MFTC receipt, override "
        "independent_earner_tax_credit_credit_period_months or the 2024-25 "
        "day inputs); assumes NZ residence and no overseas equivalent. "
        "Modeled "
        "from period 2023 (the 2022-23 tax year, starting 1 April 2022) "
        "onwards, matching nz_superannuation and jobseeker_support."
    )
    reference = (
        PART_L + "#DLM1949201",
        PART_L + "#LMS967327",
        PART_L + "#LMS967330",
    )
    unit = NZD

    def formula(person, period, parameters):
        _check_modeled_period(period)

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

            raw_lc14 = _flat_float64(
                person,
                "independent_earner_tax_credit_lc14_credit_period_days",
                period,
            )
            raw_lc15 = _flat_float64(
                person,
                "independent_earner_tax_credit_lc15_credit_period_days",
                period,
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
            net_income = _taxable_income_float64(person, period)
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
        raw_months = _flat_float64(
            person, "independent_earner_tax_credit_credit_period_months", period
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
        net_income = _taxable_income_float64(person, period)
        return _full_year_credit(
            net_income,
            p.amount,
            p.minimum_income,
            p.abatement_threshold,
            p.abatement_rate,
        ) * (months / float(MONTHS_IN_YEAR))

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
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

PART_L = (
    "https://www.legislation.govt.nz/act/public/2007/97/en/latest/parts/DLM1517891/"
)
FIRST_MODELED_YEAR = 2022
BENEFIT_RATES_START = date(2022, 4, 1)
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
            "starting on 1 January from 2022 (the 2021-22 tax year) onwards; "
            f"got period {period}."
        )


def _is_2025_split_year(period) -> bool:
    """Return True for period 2025 (the 2024-25 split tax year under ss LC 14 and LC 15)."""
    return period.unit == YEAR and period.start.date == date(2025, 1, 1)


def _flat_float64(population, name, period):
    return np.asarray(entity_values(population, name, period), dtype=np.float64)


def _flat_bool(population, name, period):
    return np.asarray(entity_values(population, name, period), dtype=bool)


def _flat_family_float64(person, name, period):
    values = np.asarray(person.family(name, period), dtype=np.float64)
    if values.shape == (person.count, 1):
        values = values[:, 0]
    return values


def _wff_parent_exclusion(person, period):
    """Return True for a parent in a family with positive modelled WFF credits.

    From 30 March 2025 (2025 No 9 s 105), s LC 13(1)(d) and (e) exclude a
    person who is (or whose partner is) both entitled to and receiving a
    Working for Families tax credit; before 30 March 2025, entitlement alone
    triggered the exclusion. Because the model has no separate WFF receipt
    input, positive modelled Family Tax Credit, In-Work Tax Credit or Best
    Start stands in for that test in all modeled years.
    """
    is_parent = np.asarray(person.has_role(Family.PARENT), dtype=bool)
    if not np.any(is_parent):
        return np.zeros(person.count, dtype=bool)
    family_wff = (
        _flat_family_float64(person, "family_tax_credit", period)
        + _flat_family_float64(person, "in_work_tax_credit", period)
        + _flat_family_float64(person, "best_start", period)
    )
    return is_parent & (family_wff > 0)


def _benefit_exclusion(person, period):
    """Return True for anyone receiving Jobseeker Support, NZ Super, or veteran's pension.

    Under section LC 13(1)(a)-(b), exclusion turns on receiving a payment:
    - From 1 April 2022 (period 2023 onwards), checks positive modelled or
      supplied payment amounts for Jobseeker Support (including a linked
      partner's couple share) and NZ Superannuation, so a nil-rate Jobseeker
      grant ($0 payable) does not exclude the person, plus the
      ``receiving_veterans_pension`` flag.
    - For period 2022 (before benefit rates begin on 1 April 2022), checks
      the grant flags, any explicitly supplied positive ``jobseeker_support``
      or ``nz_superannuation`` payment, and ``receiving_veterans_pension``.
    """
    veterans = _flat_bool(person, "receiving_veterans_pension", period)
    if period.start.date < BENEFIT_RATES_START:
        js_received = (
            _flat_float64(person, "jobseeker_support", period) > 0
            if has_explicit_input(person, "jobseeker_support", period)
            else _flat_bool(person, "receiving_jobseeker_support", period)
        )
        nzs_received = (
            _flat_float64(person, "nz_superannuation", period) > 0
            if has_explicit_input(person, "nz_superannuation", period)
            else _flat_bool(person, "receiving_nz_super", period)
        )
        return js_received | nzs_received | veterans
    paid = (_flat_float64(person, "jobseeker_support", period) > 0) | (
        _flat_float64(person, "nz_superannuation", period) > 0
    )
    return paid | veterans


def _has_ietc_exclusion(person, period):
    """Return True when a modelled year-level IETC exclusion holds.

    Assumes the person is resident in New Zealand and receives no minimum
    family tax credit or overseas equivalent.
    """
    return _benefit_exclusion(person, period) | _wff_parent_exclusion(person, period)


def _raw_entity_values(population, name, period):
    return np.asarray(entity_values(population, name, period))


def _cent_parts(population, name, period):
    """Split a Core currency variable into exact integer cents and sub-cent residual.

    Recovers cent amounts from Core's float32 storage via ``calculation_amount``
    without rounding sub-cent quantities, and returns ``(cents_int, residual)``
    in float64 so sums of cent-denominated components (such as $10,000 +
    $10,000.06 + $3,999.94 = $24,000.00) suffer neither float32 nor IEEE-754
    float64 binary-addition drift. Core's float32 storage loses cent precision
    on individual components above ~$131,072; pass ``taxable_income`` directly
    when large offsetting income and loss components require exact-cent netting.
    """
    raw = _raw_entity_values(population, name, period)
    vals = np.asarray(calculation_amount(raw), dtype=np.float64)
    finite = np.isfinite(vals)
    rounded_cents = np.where(finite, np.round(vals * 100.0), 0.0)
    exact_cent = finite & (np.abs(vals) <= 1e13) & (np.round(vals, 2) == vals)
    cents_int = np.where(exact_cent, rounded_cents, 0.0)
    residual = np.where(exact_cent, 0.0, vals)
    return cents_int, residual


def _sum_currency_float64(population, names, period):
    cents_total = np.zeros(population.count, dtype=np.float64)
    residual_total = np.zeros(population.count, dtype=np.float64)
    for name in names:
        cents, residual = _cent_parts(population, name, period)
        cents_total = cents_total + cents
        residual_total = residual_total + residual
    return (cents_total / 100.0) + residual_total


def _net_income_float64(person, period, positive_credit_period):
    """Return annual net income in float64 without float32 or binary-sum drift.

    When taxable_income is supplied explicitly, read it directly (recovering
    exact cents from float32 storage). Otherwise, register a Core dependency on
    ``taxable_income`` whenever it is safe to evaluate (so a forked branch that
    later overrides ``taxable_income`` invalidates cached IETC results), and
    sum the modelled income components via exact integer cents plus any
    sub-cent residual before flooring at zero. In period 2022 (before benefit
    rates begin on 1 April 2022), a flagged benefit recipient whose credit
    period is 0 does not block unrelated earners in the same simulation.
    """
    if has_explicit_input(person, "taxable_income", period):
        return np.maximum(
            _sum_currency_float64(person, ("taxable_income",), period), 0.0
        )

    other_names = (
        "employment_income",
        "self_employment_income",
        "investment_income",
    )
    if period.start.date < BENEFIT_RATES_START:
        js_flag = _flat_bool(person, "receiving_jobseeker_support", period)
        nzs_flag = _flat_bool(person, "receiving_nz_super", period)
        has_js = has_explicit_input(person, "jobseeker_support", period)
        has_nzs = has_explicit_input(person, "nz_superannuation", period)
        unmodeled_benefit = (js_flag & (not has_js)) | (nzs_flag & (not has_nzs))
        if np.any(unmodeled_benefit & positive_credit_period):
            raise ValueError(
                "NZ Superannuation and Jobseeker Support are modelled from 1 April "
                f"2022, so net income for period {period} cannot include them for "
                "a recipient with a positive IETC credit period."
            )
        if not np.any(js_flag | nzs_flag):
            person("taxable_income", period)
        explicit_benefit_names = tuple(
            name
            for name, present in (
                ("nz_superannuation", has_nzs),
                ("jobseeker_support", has_js),
            )
            if present
        )
        return np.maximum(
            _sum_currency_float64(person, other_names + explicit_benefit_names, period),
            0.0,
        )

    # Register taxable_income in Core's store history so branch overrides
    # invalidate cached IETC and income_tax_after_credits values.
    person("taxable_income", period)
    all_names = other_names + (
        "nz_superannuation",
        "jobseeker_support",
        "jobseeker_support_tax",
    )
    return np.maximum(_sum_currency_float64(person, all_names, period), 0.0)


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
        "when no modelled year-level exclusion holds (positive Jobseeker "
        "Support including a linked partner's couple share, positive NZ "
        "Superannuation, receiving_veterans_pension, or a parent in a family "
        "with positive modelled Working for Families credits) and 0 when an "
        "exclusion holds. Set explicitly to override for part-year benefit "
        "receipt or residence (sentinel -1 defers to the exclusion-based "
        "default; values are stored in float32 by Core)."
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
        "tax year (section LC 15(6)) during which the person qualifies for "
        "the independent earner tax credit. Defaults to 244 when no modelled "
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
        "12. Component incomes stored in Core's float32 are recovered to "
        "exact cents up to ~$131,072 per component; for larger offsetting "
        "income and loss components that need exact-cent netting, supply "
        "taxable_income directly. For 2024-25, the formula follows the "
        "statutory text of ss LC 14(6) and LC 15(6) (prorating each part by "
        "eligible whole days divided by 365, each floored at zero) rather "
        "than Inland Revenue's simplified 2025 IR3 worksheet (which applies "
        "fixed 121/365 and 244/365 weights and prorates the combined result "
        "by whole months). Excludes positive Jobseeker Support, positive NZ "
        "Superannuation, receiving_veterans_pension, and parents in families "
        "with positive modelled WFF credits; assumes NZ residence and no "
        "minimum family tax credit or overseas equivalent. Modeled from "
        "period 2022 onwards."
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
            net_income = _net_income_float64(
                person, period, (lc14_days > 0) | (lc15_days > 0)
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
        net_income = _net_income_float64(person, period, months > 0)
        return _full_year_credit(
            net_income,
            p.amount,
            p.minimum_income,
            p.abatement_threshold,
            p.abatement_rate,
        ) * (months / float(MONTHS_IN_YEAR))

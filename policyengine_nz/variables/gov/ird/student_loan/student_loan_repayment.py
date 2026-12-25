"""New Zealand-based student loan borrower repayment calculations.

Statutory basis: Student Loan Scheme Act 2011, sections 4, 37, 72-78, 191,
and Schedule 3.
"""

from policyengine_core import periods
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

SLSA = "https://www.legislation.govt.nz/act/public/2011/62/en/latest/"
SLSA_PDF = "https://www.legislation.govt.nz/act/public/2011/62/en/2025-03-29.pdf"
ITA_RD5 = (
    "https://www.legislation.govt.nz/act/public/2007/97/en/latest/parts/DLM1519723/"
)


def _has_recorded_explicit_input(person, name: str, period) -> bool:
    """Check explicit input while recording a store_history dependency for branches."""
    store_history = getattr(person.simulation, "_store_history", None)
    if store_history is not None:
        store_history.record_store(name, period, next_sequence_number())
    return has_explicit_input(person, name, period)


def _period_only_values(person, name: str, period, default):
    """Read an input only if explicitly supplied for `period` (no cross-year carry)."""
    if not _has_recorded_explicit_input(person, name, period):
        return np.full(person.count, default)
    return entity_values(person, name, period)


def _situation_person_entry_for_period(
    p_data: dict, name: str, period, allow_carry: bool
):
    """Look up `(found, raw_value)` for `name` at `period` inside a situation dict."""
    var_data = p_data.get(name)
    if not isinstance(var_data, dict):
        return False, None
    best_period = None
    best_value = None
    for p_str, val in var_data.items():
        try:
            p = periods.period(p_str)
        except Exception:
            continue
        if p == period:
            return True, val
        if allow_carry and p.start <= period.start:
            if best_period is None or p.start > best_period.start:
                best_period = p
                best_value = val
    if best_period is not None:
        return True, best_value
    return False, None


def _exact_float64_variable(person, name: str, period) -> np.ndarray:
    """Read `name` in float64, recovering full precision from situation_input when unchanged."""
    stored = entity_values(person, name, period)
    recovered = calculation_amount(stored)
    situation = getattr(person.simulation, "situation_input", None)
    if not isinstance(situation, dict) or not isinstance(situation.get("people"), dict):
        return recovered
    people = list(situation["people"].values())
    n_base = len(people)
    if n_base == 0 or person.count % n_base != 0:
        return recovered
    n_slices = person.count // n_base
    out = recovered.copy()
    for base_idx, p_data in enumerate(people):
        found, raw_val = _situation_person_entry_for_period(
            p_data, name, period, allow_carry=True
        )
        if not found or raw_val is None:
            continue
        try:
            f64_val = float(raw_val)
        except (TypeError, ValueError):
            continue
        for s in range(n_slices):
            idx = s * n_base + base_idx
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                if np.isnan(f64_val) and np.isnan(stored[idx]):
                    out[idx] = np.nan
                elif np.asarray(f64_val, dtype=stored.dtype) == stored[idx]:
                    out[idx] = f64_val
    return out


def _validated_nonneg_sentinel(person, name: str, period, msg: str):
    """Return `(value, is_sentinel)` for a period-specific non-negative sentinel input."""
    if not _has_recorded_explicit_input(person, name, period):
        return np.full(person.count, -1.0, dtype=np.float64), np.ones(
            person.count, dtype=bool
        )
    raw = _exact_float64_variable(person, name, period)
    with np.errstate(invalid="ignore"):
        is_sentinel = raw == -1.0
        if np.any(~is_sentinel & (raw < 0.0)):
            raise ValueError(msg)
    return raw, is_sentinel


def _validated_year_end_balance_cap(person, period):
    """Return `(year_end_balance, is_sentinel)` validated across all records."""
    return _validated_nonneg_sentinel(
        person,
        "student_loan_balance",
        period,
        "student_loan_balance must be non-negative or -1 for no year-end balance cap.",
    )


def _validated_opening_balance_cap(person, period):
    """Return `(opening_balance, is_sentinel)` validated across all records."""
    return _validated_nonneg_sentinel(
        person,
        "student_loan_opening_balance",
        period,
        "student_loan_opening_balance must be non-negative or -1 for no opening balance cap.",
    )


def _validated_adjusted_net_income(person, period):
    """Return non-wage adjusted net income under s 73 and Schedule 3.

    Sentinel -1 sums non-negative self-employment and investment income plus
    any separate-activity losses (self_employment_activity_losses and
    investment_activity_losses) added back under Schedule 3 clause 4 without
    offsetting positive income against a separate business/investment loss.
    Callers with additional Schedule 3 adjustments (such as trust, company, or
    PIE adjustments) should supply student_loan_adjusted_net_income explicitly.
    """
    raw, is_sentinel = _validated_nonneg_sentinel(
        person,
        "student_loan_adjusted_net_income",
        period,
        "student_loan_adjusted_net_income must be non-negative or -1 to "
        "derive from non-wage income.",
    )
    if np.all(~is_sentinel):
        derived = np.zeros(person.count, dtype=np.float64)
    else:
        se = _exact_float64_variable(person, "self_employment_income", period)
        inv = _exact_float64_variable(person, "investment_income", period)
        se_loss = _exact_float64_variable(
            person, "self_employment_activity_losses", period
        )
        inv_loss = _exact_float64_variable(person, "investment_activity_losses", period)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            se_loss_pos = np.where(np.isnan(se_loss), np.nan, np.fmax(0.0, se_loss))
            inv_loss_pos = np.where(np.isnan(inv_loss), np.nan, np.fmax(0.0, inv_loss))
            # Add back separate-activity losses BEFORE flooring each category at 0
            # so a net loss of -$9,000 with $10,000 separate business losses yields
            # $1,000 of positive activity income (Schedule 3 clause 4).
            se_pos = np.where(
                np.isnan(se) | np.isnan(se_loss_pos),
                np.nan,
                np.fmax(0.0, se + se_loss_pos),
            )
            inv_pos = np.where(
                np.isnan(inv) | np.isnan(inv_loss_pos),
                np.nan,
                np.fmax(0.0, inv + inv_loss_pos),
            )
            derived = se_pos + inv_pos
    return np.where(is_sentinel, derived, raw)


def _validated_payroll_wages(person, period):
    """Return PAYE income liable for student loan payroll deductions (s 37).

    Includes employment income and gross New Zealand Superannuation (which is
    subject to standard PAYE student loan deductions when above threshold),
    while excluding main benefits such as Jobseeker Support.
    """
    emp = _exact_float64_variable(person, "employment_income", period)
    nzs = _exact_float64_variable(person, "nz_superannuation", period)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        emp_pos = np.where(np.isnan(emp), np.nan, np.fmax(0.0, emp))
        nzs_pos = np.where(np.isnan(nzs), np.nan, np.fmax(0.0, nzs))
        return emp_pos + nzs_pos


def _validated_s4_salary_or_wages(person, period):
    """Return SLSA s 4 / ITA RD 5 salary or wages (employment + NZ Super + modelled main benefits)."""
    payroll_wages = _validated_payroll_wages(person, period)
    benefit_gross = np.zeros(person.count, dtype=np.float64)
    for net_name, tax_name in (
        ("jobseeker_support", "jobseeker_support_tax"),
        ("sole_parent_support", "sole_parent_support_tax"),
        ("supported_living_payment", "supported_living_payment_tax"),
        ("youth_payment", "youth_payment_tax"),
        ("young_parent_payment", "young_parent_payment_tax"),
    ):
        b_net = _exact_float64_variable(person, net_name, period)
        b_tax = _exact_float64_variable(person, tax_name, period)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            b_gross = np.where(
                np.isnan(b_net) | np.isnan(b_tax),
                np.nan,
                np.fmax(0.0, b_net + b_tax),
            )
            benefit_gross = benefit_gross + b_gross
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return payroll_wages + benefit_gross


def _to_whole_cents(values: np.ndarray) -> np.ndarray:
    """Convert finite currency amounts to exact whole-cent float64 counts."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.where(np.isfinite(values), np.round(values * 100.0), np.nan)


class has_student_loan(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "New Zealand-based student loan borrower"
    documentation = (
        "Whether the person is a New Zealand-based student loan borrower "
        "subject to income-contingent repayments under the Student Loan "
        "Scheme Act 2011. Period-specific in repayment formulas (does not "
        "auto-carry across tax years, ensuring borrower status is independent "
        "of other simulated people). Match input period keys to the queried "
        "tax year (for example, bare 2025 or year:2024-04)."
    )
    reference = SLSA


class student_loan_is_new_borrower(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "New student loan borrower exempt from end-of-year obligation (s 72)"
    documentation = (
        "Whether the borrower is a 'new borrower' under section 4 (a borrower "
        "who first became a borrower, or a qualifying returning borrower who "
        "re-entered borrowing after full repayment, during 1 January to "
        "31 March of the tax year) and therefore excluded from end-of-year "
        "repayment obligations by the opening words of section 72 of the "
        "Student Loan Scheme Act 2011. Period-specific."
    )
    reference = (f"{SLSA_PDF}#page=16", SLSA)


class student_loan_balance(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    quantity_type = QuantityType.STOCK
    label = "Year-end remaining student loan balance cap (s 191(2), (3A))"
    documentation = (
        "Remaining consolidated student loan balance measured at tax-year end "
        "(or early filing) net of amounts already required during the year "
        "such as payroll deductions, under section 191(2) and (3A) of the "
        "Student Loan Scheme Act 2011. Caps the end-of-year repayment "
        "obligation only; supply student_loan_opening_balance to cap total "
        "annual repayments including payroll deductions. Sentinel -1 (or "
        "+inf) applies no year-end cap. Repayment formulas treat this input as "
        "period-specific (note direct reads of this raw variable still reflect "
        "Core auto-carry). Core stores both inputs and returned float arrays "
        "in float32, which loses cent precision above $131,072."
    )
    reference = f"{SLSA_PDF}#page=109"
    unit = NZD


class student_loan_opening_balance(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    quantity_type = QuantityType.STOCK
    label = "Opening student loan balance cap for total annual repayments (s 191)"
    documentation = (
        "Consolidated student loan balance available at the start of the tax "
        "year to satisfy total annual repayments (payroll deductions first, "
        "with any remaining balance capping the end-of-year repayment "
        "obligation) under section 191 of the Student Loan Scheme Act 2011. "
        "Sentinel -1 (or +inf) applies no opening balance cap. Repayment "
        "formulas treat this input as period-specific (direct reads of this "
        "raw variable still reflect Core auto-carry). Core stores both inputs "
        "and returned float arrays in float32, which loses cent precision "
        "above $131,072."
    )
    reference = f"{SLSA_PDF}#page=109"
    unit = NZD


class student_loan_adjusted_net_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    quantity_type = QuantityType.STOCK
    label = "Student loan adjusted net income excluding wages (s 73, Sch 3)"
    documentation = (
        "Borrower's annual adjusted net income excluding salary or wages "
        "under section 73 and Schedule 3 of the Student Loan Scheme Act 2011. "
        "Sentinel -1 sums non-negative self_employment_income and "
        "investment_income plus separate-activity losses "
        "(self_employment_activity_losses and investment_activity_losses) "
        "under Schedule 3 clause 4 without offsetting positive income against "
        "a separate business or investment loss. Supply a non-negative "
        "override when other Schedule 3 adjustments apply. Repayment formulas "
        "treat this input as period-specific (direct reads of this raw "
        "variable still reflect Core auto-carry)."
    )
    reference = f"{SLSA_PDF}#page=135"
    unit = NZD


class student_loan_payroll_deduction(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Annualised student loan payroll deductions (s 37)"
    documentation = (
        "Annualised PAYE student loan deductions on salary or wages under "
        "section 37 of the Student Loan Scheme Act 2011, assuming single "
        "primary employment, uniform earnings across the tax year, and no "
        "special deduction rate: 12% of employment_income exceeding the "
        "annual repayment threshold (actual PAYE withholding truncates each "
        "pay period's excess to whole dollars under s 37). Capped at "
        "student_loan_opening_balance when supplied. Modelled from 1 April "
        "2022; earlier periods return 0."
    )
    reference = SLSA + "sections/DLM3180105/"
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        opening_bal, opening_sent = _validated_opening_balance_cap(person, period)
        borrower = np.asarray(
            _period_only_values(person, "has_student_loan", period, False), dtype=bool
        )
        wages = _validated_payroll_wages(person, period)
        if not np.any(borrower):
            return np.zeros(person.count, dtype=np.float64)
        p = parameters(period).gov.ird.student_loan.repayments
        rate = float(p.repayment_rate)
        threshold = float(p.annual_repayment_threshold)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            raw_deduction = np.where(
                np.isposinf(wages),
                np.inf,
                np.fmax(0.0, wages - threshold) * rate,
            )
            has_finite_open = ~opening_sent & np.isfinite(opening_bal)
            capped = np.where(
                has_finite_open, np.minimum(raw_deduction, opening_bal), raw_deduction
            )
            valid = borrower & np.isfinite(capped)
            return np.where(valid, np.fmax(0.0, capped), 0.0)


class student_loan_end_of_year_repayment_obligation(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "End-of-year student loan repayment obligation (ss 72-78, 191)"
    documentation = (
        "End-of-year repayment obligation for a New Zealand-based borrower "
        "under sections 72-78 and 191 of the Student Loan Scheme Act 2011. "
        "Applies only when the borrower is not a new borrower (opening words "
        "of s 72; defined in s 4), adjusted net income is at least $500 "
        "(s 72(a)), and combined s 4 / ITA RD 5 salary or wages (employment "
        "income plus modelled taxable benefits) plus adjusted net income "
        "exceeds the annual repayment threshold by at least $500 (s 72(a)). "
        "Uses s 77 (b * (s4_wages + ani - threshold)) when s 4 wages are "
        "below the threshold and s 78 (b * ani) when s 4 wages meet or exceed "
        "the threshold. Capped at student_loan_balance (s 191(2), (3A) year-"
        "end remaining balance) and at any remaining "
        "student_loan_opening_balance after payroll deductions. Modelled from "
        "1 April 2022."
    )
    reference = (SLSA, ITA_RD5, f"{SLSA_PDF}#page=109")
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        year_end_bal, ye_sent = _validated_year_end_balance_cap(person, period)
        opening_bal, open_sent = _validated_opening_balance_cap(person, period)
        borrower = np.asarray(
            _period_only_values(person, "has_student_loan", period, False), dtype=bool
        )
        new_borrower = np.asarray(
            _period_only_values(person, "student_loan_is_new_borrower", period, False),
            dtype=bool,
        )
        ani = _validated_adjusted_net_income(person, period)
        s4_wages = _validated_s4_salary_or_wages(person, period)
        if not np.any(borrower):
            return np.zeros(person.count, dtype=np.float64)
        p = parameters(period).gov.ird.student_loan.repayments
        rate = float(p.repayment_rate)
        threshold = float(p.annual_repayment_threshold)
        min_eoy = float(p.end_of_year_minimum_adjusted_net_income)

        # Evaluate s 72(a) thresholds in whole cents so float addition drift
        # never rejects an exact $500 boundary.
        ani_cents = _to_whole_cents(ani)
        wages_cents = _to_whole_cents(s4_wages)
        min_eoy_cents = round(min_eoy * 100.0)
        threshold_cents = round(threshold * 100.0)

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            finite_liable = (
                borrower
                & ~new_borrower
                & np.isfinite(s4_wages)
                & np.isfinite(ani)
                & (ani_cents >= min_eoy_cents)
                & ((wages_cents + ani_cents) >= (threshold_cents + min_eoy_cents))
            )
            # Eligible non-new borrower with +inf ANI (and non-NaN wages):
            posinf_eoy_liable = (
                borrower & ~new_borrower & np.isposinf(ani) & ~np.isnan(s4_wages)
            )
            # Section 77 when s 4 salary/wages < threshold; section 78 when >= threshold.
            eoy_raw = np.where(
                posinf_eoy_liable,
                np.inf,
                np.where(
                    finite_liable,
                    np.where(
                        wages_cents < threshold_cents,
                        np.fmax(0.0, (s4_wages + ani) - threshold) * rate,
                        ani * rate,
                    ),
                    0.0,
                ),
            )
            # Apply s 191(2)/(3A) year-end remaining balance cap AND any remaining
            # opening balance cap after payroll deductions.
            cap = np.full(person.count, np.inf, dtype=np.float64)
            has_ye_cap = ~ye_sent & np.isfinite(year_end_bal)
            cap = np.where(has_ye_cap, np.minimum(cap, year_end_bal), cap)
            has_open_cap = ~open_sent & np.isfinite(opening_bal)
            if np.any(has_open_cap):
                payroll = calculation_amount(
                    entity_values(person, "student_loan_payroll_deduction", period)
                )
                rem_open = np.fmax(0.0, opening_bal - payroll)
                cap = np.where(has_open_cap, np.minimum(cap, rem_open), cap)
            capped = np.minimum(eoy_raw, cap)
            valid = (finite_liable | posinf_eoy_liable) & np.isfinite(capped)
            return np.where(valid, np.fmax(0.0, capped), 0.0)


class student_loan_repayment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Total annual student loan repayment"
    documentation = (
        "Total annual New Zealand-based student loan repayment equal to "
        "annualised payroll deductions (s 37, capped by "
        "student_loan_opening_balance) plus the end-of-year repayment "
        "obligation (ss 72-78, capped by student_loan_balance under "
        "s 191(2)/(3A) and any remaining opening balance). Modelled from "
        "1 April 2022; earlier periods return 0."
    )
    reference = (SLSA, f"{SLSA_PDF}#page=109")
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        # Validate explicit inputs unconditionally across all records.
        year_end_bal, ye_sent = _validated_year_end_balance_cap(person, period)
        opening_bal, open_sent = _validated_opening_balance_cap(person, period)
        _validated_adjusted_net_income(person, period)
        borrower = np.asarray(
            _period_only_values(person, "has_student_loan", period, False), dtype=bool
        )
        if not np.any(borrower):
            return np.zeros(person.count, dtype=np.float64)
        payroll = calculation_amount(
            entity_values(person, "student_loan_payroll_deduction", period)
        )
        eoy = calculation_amount(
            entity_values(
                person, "student_loan_end_of_year_repayment_obligation", period
            )
        )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            payroll_pos = np.where(np.isfinite(payroll), np.fmax(0.0, payroll), np.nan)
            eoy_pos = np.where(np.isfinite(eoy), np.fmax(0.0, eoy), np.nan)
            has_open_cap = ~open_sent & np.isfinite(opening_bal)
            has_ye_cap = ~ye_sent & np.isfinite(year_end_bal)
            payroll_capped = np.where(
                has_open_cap, np.minimum(payroll_pos, opening_bal), payroll_pos
            )
            eoy_cap = np.full(person.count, np.inf, dtype=np.float64)
            eoy_cap = np.where(has_ye_cap, np.minimum(eoy_cap, year_end_bal), eoy_cap)
            eoy_cap = np.where(
                has_open_cap,
                np.minimum(eoy_cap, np.fmax(0.0, opening_bal - payroll_capped)),
                eoy_cap,
            )
            eoy_capped = np.where(
                np.isfinite(eoy_pos), np.minimum(eoy_pos, eoy_cap), np.nan
            )
            total = payroll_capped + eoy_capped
            valid = borrower & np.isfinite(total)
            return np.where(valid, np.fmax(0.0, total), 0.0)


class student_loan_weekly_repayment_threshold(Variable):
    value_type = float
    entity = Person
    definition_period = MONTH
    quantity_type = QuantityType.STOCK
    label = "Weekly student loan repayment threshold (s 37(4)(a))"
    documentation = (
        "One fifty-second of the annual student loan repayment threshold in "
        "force on the queried month's start date under section 37(4)(a) of "
        "the Student Loan Scheme Act 2011."
    )
    reference = SLSA + "sections/DLM3180105/"
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        threshold = float(
            parameters(
                period
            ).gov.ird.student_loan.repayments.annual_repayment_threshold
        )
        return np.full(person.count, threshold / WEEKS_IN_YEAR, dtype=np.float64)

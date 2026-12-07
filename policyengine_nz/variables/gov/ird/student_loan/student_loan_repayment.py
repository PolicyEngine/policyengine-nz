"""New Zealand-based student loan borrower repayment calculations.

Statutory basis: Student Loan Scheme Act 2011, sections 4, 37, 72-78, 191,
and Schedule 3.
"""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

SLSA = "https://www.legislation.govt.nz/act/public/2011/62/en/latest/"


def _period_only_values(person, name: str, period, default):
    """Read an input only if explicitly supplied for `period` (no cross-year carry)."""
    if not has_explicit_input(person, name, period):
        return np.full(person.count, default)
    return entity_values(person, name, period)


def _validated_balance_cap(person, period):
    """Return `(balance_cap, is_sentinel)` validated unconditionally across records."""
    raw = calculation_amount(
        _period_only_values(person, "student_loan_balance", period, -1.0)
    )
    with np.errstate(invalid="ignore"):
        is_sentinel = raw == -1.0
        if np.any(~is_sentinel & (raw < 0.0)):
            raise ValueError(
                "student_loan_balance must be non-negative or -1 for no balance cap."
            )
    return raw, is_sentinel


def _validated_adjusted_net_income(person, period):
    """Return non-wage adjusted net income under s 73 and Schedule 3.

    Sentinel -1 sums non-negative self-employment and investment income without
    offsetting positive income against a separate business loss (Schedule 3).
    Callers with additional Schedule 3 adjustments (such as trust, company, or
    PIE adjustments) should supply student_loan_adjusted_net_income explicitly.
    """
    raw = calculation_amount(
        _period_only_values(person, "student_loan_adjusted_net_income", period, -1.0)
    )
    with np.errstate(invalid="ignore"):
        is_sentinel = raw == -1.0
        if np.any(~is_sentinel & (raw < 0.0)):
            raise ValueError(
                "student_loan_adjusted_net_income must be non-negative or -1 to "
                "derive from non-wage income."
            )
    if np.all(~is_sentinel):
        derived = np.zeros(person.count, dtype=np.float64)
    else:
        se = calculation_amount(entity_values(person, "self_employment_income", period))
        inv = calculation_amount(entity_values(person, "investment_income", period))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            se_pos = np.where(np.isnan(se), np.nan, np.fmax(0.0, se))
            inv_pos = np.where(np.isnan(inv), np.nan, np.fmax(0.0, inv))
            derived = se_pos + inv_pos
    return np.where(is_sentinel, derived, raw)


def _validated_salary_or_wages(person, period):
    """Return salary or wages liable for student loan payroll deductions (s 37)."""
    emp = calculation_amount(entity_values(person, "employment_income", period))
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(emp), np.nan, np.fmax(0.0, emp))


class has_student_loan(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "New Zealand-based student loan borrower"
    documentation = (
        "Whether the person is a New Zealand-based student loan borrower "
        "subject to income-contingent repayments under the Student Loan "
        "Scheme Act 2011. Match input period keys to the queried tax year "
        "(for example, use bare 2025 or year:2024-04 consistently)."
    )
    reference = SLSA


class student_loan_is_new_borrower(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "New student loan borrower exempt from end-of-year obligation (s 72(b))"
    documentation = (
        "Whether the borrower is a new borrower excluded from end-of-year "
        "repayment obligations under section 72(b) of the Student Loan Scheme "
        "Act 2011. Period-specific."
    )
    reference = SLSA


class student_loan_balance(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    quantity_type = QuantityType.STOCK
    label = "Remaining student loan balance cap (s 191)"
    documentation = (
        "Remaining consolidated student loan balance measured at tax-year end "
        "(or early filing) net of amounts already required under section "
        "191(2) and (3A) of the Student Loan Scheme Act 2011. Sentinel -1 "
        "(or +inf) applies no balance cap; supply a non-negative balance to "
        "cap total annual repayments. Period-specific (sparse inputs do not "
        "carry across years or depend on other simulated records)."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2011/62/en/2025-03-29.pdf#page=109"
    )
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
        "investment_income without offsetting positive income against a "
        "separate business loss. Supply a non-negative override when other "
        "Schedule 3 adjustments apply. Period-specific."
    )
    reference = SLSA
    unit = NZD


class student_loan_payroll_deduction(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Annualised student loan payroll deductions (s 37)"
    documentation = (
        "Annualised PAYE student loan deductions on salary or wages earned "
        "evenly across the tax year under section 37 of the Student Loan "
        "Scheme Act 2011: 12% of employment_income exceeding the annual "
        "repayment threshold. Modelled from 1 April 2022; earlier periods "
        "return 0."
    )
    reference = SLSA + "sections/DLM3180105/"
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        borrower = np.asarray(
            entity_values(person, "has_student_loan", period), dtype=bool
        )
        wages = _validated_salary_or_wages(person, period)
        if not np.any(borrower):
            return np.zeros(person.count, dtype=np.float64)
        p = parameters(period).gov.ird.student_loan.repayments
        rate = float(p.repayment_rate)
        threshold = float(p.annual_repayment_threshold)
        with np.errstate(invalid="ignore"):
            deduction = np.fmax(0.0, wages - threshold) * rate
            valid = borrower & np.isfinite(deduction)
            return np.where(valid, deduction, 0.0)


class student_loan_end_of_year_repayment_obligation(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "End-of-year student loan repayment obligation (ss 72-78)"
    documentation = (
        "End-of-year repayment obligation for a New Zealand-based borrower "
        "under sections 72-78 of the Student Loan Scheme Act 2011. Applies "
        "only when the borrower is not a new borrower (s 72(b)), adjusted net "
        "income is at least $500 (s 72(a)(i)), and combined salary/wages plus "
        "adjusted net income exceeds the annual repayment threshold by at "
        "least $500 (s 72(a)(ii)). Uses s 77 (b * (wages + ani - threshold)) "
        "when wages are below the threshold and s 78 (b * ani) when wages "
        "meet or exceed the threshold. Modelled from 1 April 2022."
    )
    reference = SLSA
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        borrower = np.asarray(
            entity_values(person, "has_student_loan", period), dtype=bool
        )
        new_borrower = np.asarray(
            _period_only_values(person, "student_loan_is_new_borrower", period, False),
            dtype=bool,
        )
        ani = _validated_adjusted_net_income(person, period)
        wages = _validated_salary_or_wages(person, period)
        if not np.any(borrower):
            return np.zeros(person.count, dtype=np.float64)
        p = parameters(period).gov.ird.student_loan.repayments
        rate = float(p.repayment_rate)
        threshold = float(p.annual_repayment_threshold)
        min_eoy = float(p.end_of_year_minimum_adjusted_net_income)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            combined = wages + ani
            liable_s72 = (
                borrower
                & ~new_borrower
                & np.isfinite(wages)
                & np.isfinite(ani)
                & (ani >= min_eoy)
                & (combined >= threshold + min_eoy)
            )
            # Section 77 when wages < threshold; section 78 when wages >= threshold.
            eoy_amount = np.where(
                wages < threshold,
                np.fmax(0.0, combined - threshold) * rate,
                ani * rate,
            )
            return np.where(liable_s72 & np.isfinite(eoy_amount), eoy_amount, 0.0)


class student_loan_repayment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Total annual student loan repayment"
    documentation = (
        "Total annual New Zealand-based student loan repayment combining "
        "annualised payroll deductions (s 37) and any end-of-year repayment "
        "obligation (ss 72-78), capped at student_loan_balance when a finite "
        "non-negative section 191 remaining balance is supplied. Non-finite "
        "income yields 0 unless capped by a finite balance (when +inf). "
        "Modelled from 1 April 2022; earlier periods return 0."
    )
    reference = SLSA
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        # Validate explicit inputs unconditionally across all records.
        balance, balance_sentinel = _validated_balance_cap(person, period)
        ani = _validated_adjusted_net_income(person, period)
        wages = _validated_salary_or_wages(person, period)
        borrower = np.asarray(
            entity_values(person, "has_student_loan", period), dtype=bool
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
            total = payroll + eoy
            # Handle +inf income with a finite balance cap cleanly.
            posinf_income = (np.isposinf(wages) | np.isposinf(ani)) & ~(
                np.isnan(wages) | np.isnan(ani)
            )
            has_finite_cap = ~balance_sentinel & np.isfinite(balance)
            uncapped = np.where(posinf_income, np.inf, total)
            capped = np.where(has_finite_cap, np.minimum(uncapped, balance), uncapped)
            valid = borrower & np.isfinite(capped)
            return np.where(valid, np.fmax(0.0, capped), 0.0)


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

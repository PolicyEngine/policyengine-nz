"""New Zealand-based student loan borrower repayment calculations.

Statutory basis: Student Loan Scheme Act 2011, sections 4, 37, and 77.
"""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
)
from policyengine_nz.working_for_families import entity_values

SLSA = "https://www.legislation.govt.nz/act/public/2011/0062/latest/"


class has_student_loan(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "New Zealand-based student loan borrower"
    documentation = (
        "Whether the person is a New Zealand-based student loan borrower "
        "subject to income-contingent repayments under the Student Loan "
        "Scheme Act 2011."
    )
    reference = SLSA + "DLM3246204.html"


class student_loan_balance(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    quantity_type = QuantityType.STOCK
    label = "Student loan balance cap"
    documentation = (
        "Unpaid consolidated student loan balance capping the borrower's "
        "annual repayment obligation (Student Loan Scheme Act 2011). "
        "Sentinel -1 applies no balance cap; supply a non-negative balance "
        "to cap repayments."
    )
    reference = SLSA + "DLM3246204.html"
    unit = NZD


class student_loan_repayment_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    label = "Student loan annual repayment income override"
    documentation = (
        "Borrower's annual repayment income (net income plus Schedule 3 "
        "adjustments under section 4 and Schedule 3 of the Student Loan "
        "Scheme Act 2011). Sentinel -1 falls back to max(0, taxable_income). "
        "Supply a non-negative value to override."
    )
    reference = SLSA + "DLM3245966.html"
    unit = NZD


class student_loan_repayment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Annual student loan repayment obligation"
    documentation = (
        "End-of-year repayment obligation for a New Zealand-based student "
        "loan borrower under section 77 of the Student Loan Scheme Act 2011: "
        "a = b * (c - d), where b is the repayment rate (12%), c is annual "
        "repayment income, and d is the annual repayment threshold, floored "
        "at zero and capped at student_loan_balance when supplied. Rates and "
        "thresholds are modelled from 1 April 2022, so earlier periods return 0."
    )
    reference = SLSA + "DLM3246204.html"
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        borrower = np.asarray(
            entity_values(person, "has_student_loan", period), dtype=bool
        )
        raw_balance = calculation_amount(
            entity_values(person, "student_loan_balance", period)
        )
        raw_income = calculation_amount(
            entity_values(person, "student_loan_repayment_income", period)
        )
        with np.errstate(invalid="ignore"):
            balance_sentinel = raw_balance == -1.0
            income_sentinel = raw_income == -1.0
            if np.any(~balance_sentinel & (raw_balance < 0.0)):
                raise ValueError(
                    "student_loan_balance must be non-negative or -1 for no balance cap."
                )
            if np.any(~income_sentinel & (raw_income < 0.0)):
                raise ValueError(
                    "student_loan_repayment_income must be non-negative or -1 to "
                    "derive from taxable_income."
                )
        if not np.any(borrower):
            return np.zeros(person.count, dtype=np.float64)
        p = parameters(period).gov.ird.student_loan.repayments
        rate = float(p.repayment_rate)
        threshold = float(p.annual_repayment_threshold)
        if np.all(~income_sentinel):
            derived = np.zeros(person.count, dtype=np.float64)
        else:
            taxable = np.asarray(
                entity_values(person, "taxable_income", period), dtype=np.float64
            )
            with np.errstate(invalid="ignore"):
                derived = np.where(np.isnan(taxable), np.nan, np.fmax(0.0, taxable))
        with np.errstate(invalid="ignore"):
            repayment_income = np.where(income_sentinel, derived, raw_income)
            excess = np.where(
                np.isnan(repayment_income),
                np.nan,
                np.fmax(0.0, repayment_income - threshold),
            )
            uncapped = excess * rate
            has_balance_cap = ~balance_sentinel & np.isfinite(raw_balance)
            obligation = np.where(
                has_balance_cap,
                np.minimum(uncapped, raw_balance),
                uncapped,
            )
            # Zero for NaN income, non-borrowers, or non-finite uncapped result
            # without a finite balance cap.
            valid = borrower & np.isfinite(obligation)
            return np.where(valid, np.fmax(0.0, obligation), 0.0)


class student_loan_weekly_repayment_threshold(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly student loan repayment threshold (s 37(4)(a))"
    documentation = (
        "One fifty-second of the annual student loan repayment threshold "
        "under section 37(4)(a) of the Student Loan Scheme Act 2011."
    )
    reference = SLSA + "DLM3246109.html"
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        threshold = float(
            parameters(
                period
            ).gov.ird.student_loan.repayments.annual_repayment_threshold
        )
        return np.full(person.count, threshold / WEEKS_IN_YEAR, dtype=np.float64)

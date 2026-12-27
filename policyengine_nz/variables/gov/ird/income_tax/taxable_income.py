"""Taxable income calculation for New Zealand residents."""

from datetime import date

from policyengine_core.data_storage.store_history import next_sequence_number

from policyengine_nz.model_api import NZD, YEAR, Person, Variable, max_, np
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


def cent_parts(population, name, period):
    """Split a Core currency variable into exact integer cents and sub-cent residual.

    Recovers cent amounts from Core's float32 storage via ``calculation_amount``
    without rounding sub-cent quantities, and returns ``(cents_int, residual)``
    in float64 so sums of cent-denominated components (such as $10,000 +
    $10,000.06 + $3,999.94 = $24,000.00) suffer neither float32 nor IEEE-754
    float64 binary-addition drift. Core's float32 storage loses cent precision
    on individual components above ~$131,072.
    """
    raw = np.asarray(entity_values(population, name, period))
    vals = np.asarray(calculation_amount(raw), dtype=np.float64)
    finite = np.isfinite(vals)
    rounded_cents = np.where(finite, np.round(vals * 100.0), 0.0)
    exact_cent = finite & (np.abs(vals) <= 1e13) & (np.round(vals, 2) == vals)
    cents_int = np.where(exact_cent, rounded_cents, 0.0)
    residual = np.where(exact_cent, 0.0, vals)
    return cents_int, residual


def sum_currency_float64(population, names, period):
    """Sum currency variables in float64 using exact integer cents plus residual."""
    cents_total = np.zeros(population.count, dtype=np.float64)
    residual_total = np.zeros(population.count, dtype=np.float64)
    for name in names:
        cents, residual = cent_parts(population, name, period)
        cents_total = cents_total + cents
        residual_total = residual_total + residual
    return (cents_total / 100.0) + residual_total


def _other_income(person, period):
    return sum_currency_float64(
        person,
        ("employment_income", "self_employment_income", "investment_income"),
        period,
    )


def missing_slp_payment(person, period):
    """Before the first modelled rate, each flagged person needs a payment."""
    flagged = np.asarray(
        entity_values(person, "receiving_supported_living_payment", period), dtype=bool
    )
    return flagged & ~(entity_values(person, "supported_living_payment", period) > 0)


def benefit_recipients(person, period):
    """Who receives NZ Superannuation, Jobseeker, Sole Parent, or Supported Living Payment, by flag.

    A person counts when receiving_nz_super, receiving_jobseeker_support,
    receiving_sole_parent_support, or receiving_supported_living_payment marks
    them as a recipient. The function reads only the flags, so none of the
    benefit formulas run. NZ Super, Jobseeker and Sole Parent raise
    before 1 April 2022. SLP returns zero before 1 April 2026 unless supplied.
    """
    return (
        np.asarray(entity_values(person, "receiving_nz_super", period), dtype=bool)
        | np.asarray(
            entity_values(person, "receiving_jobseeker_support", period), dtype=bool
        )
        | np.asarray(
            entity_values(person, "receiving_sole_parent_support", period), dtype=bool
        )
        | np.asarray(
            entity_values(person, "receiving_supported_living_payment", period),
            dtype=bool,
        )
    )


class taxable_income_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Internal partial taxable income override"
    documentation = (
        "Internal carrier populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "when taxable_income is explicitly supplied for only a subset of people in a "
        "period, allowing omitted people to keep formula-calculated taxable income."
    )
    reference = ACT + "DLM1512339.html"
    unit = NZD


class taxable_income_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Internal flag for partial taxable income override"
    documentation = (
        "Internal mask populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "indicating which people supplied an explicit taxable_income override in a "
        "partially populated period."
    )
    reference = ACT + "DLM1512339.html"


def _partial_taxable_income_override_mask(person, period) -> np.ndarray:
    """Return per-person mask of relocated partial taxable_income overrides."""
    store_history = getattr(person.simulation, "_store_history", None)
    if store_history is not None:
        store_history.record_store(
            "taxable_income_has_partial_override", period, next_sequence_number()
        )
    if not has_explicit_input(person, "taxable_income_has_partial_override", period):
        return np.zeros(person.count, dtype=bool)
    return np.asarray(
        entity_values(person, "taxable_income_has_partial_override", period),
        dtype=bool,
    )


def _apply_partial_taxable_income_override(person, period, calculated):
    """Overlay per-person partial taxable_income overrides without blocking formulas."""
    mask = _partial_taxable_income_override_mask(person, period)
    if not np.any(mask):
        return calculated
    override = np.asarray(
        calculation_amount(
            entity_values(person, "taxable_income_partial_override", period)
        ),
        dtype=np.float64,
    )
    return np.where(mask, override, calculated)


class taxable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Taxable income"
    documentation = (
        "Net income from the modelled sources, floored at zero (sections BC 4 "
        "and BC 5). The sources are employment, self-employment and "
        "investment income, NZ Superannuation (section CF 1(1)(e)), and "
        "Jobseeker Support, Sole Parent Support, Supported Living Payment, "
        "Youth Payment and Young Parent Payment (section CF 1(1)(c)), each "
        "together with the income tax that the model assumes MSD pays on it "
        "(jobseeker_support_tax, sole_parent_support_tax, "
        "supported_living_payment_tax, youth_payment_tax and "
        "young_parent_payment_tax), which section 351(b)(iv) of the Social "
        "Security Act 2018 makes the person's income. The model offsets a loss "
        "in one modelled source against the others, and assumes no other "
        "income, no further deductions and no available tax losses. The "
        "model excludes benefits before 1 April 2022 and raises for people "
        "that the inputs of NZ Superannuation, Jobseeker Support, Sole Parent "
        "Support and Supported Living Payment mark as recipients. From then "
        "until 1 April 2026 each flagged Supported Living Payment recipient "
        "needs a positive entered payment. A flag for the Youth Payment or "
        "Young Parent Payment raises nothing: before 1 April 2026 it pays $0 "
        "unless an amount is entered. An entered taxable income bypasses these "
        "checks for that person."
    )
    reference = (
        ACT + "DLM1512339.html",
        ACT + "DLM1512344.html",
        ACT + "DLM1512819.html",
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6783844.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        override_mask = _partial_taxable_income_override_mask(person, period)
        if np.any(benefit_recipients(person, period) & ~override_mask):
            raise ValueError(
                "NZ Superannuation, Jobseeker Support, and Sole Parent Support "
                f"are modelled from 1 April 2022, so taxable income for period "
                f"{period} cannot include them. Use a period that starts on or "
                "after 1 April 2022, such as 2023."
            )
        return _apply_partial_taxable_income_override(
            person, period, max_(_other_income(person, period), 0)
        )

    formula._supports_partial_override_relocation = True

    def formula_2022_04_01(person, period, parameters):
        override_mask = _partial_taxable_income_override_mask(person, period)
        if period.start.date < date(2026, 4, 1):
            if np.any(missing_slp_payment(person, period) & ~override_mask):
                raise ValueError(
                    "Before 1 April 2026, supply a positive supported_living_payment "
                    "for each recipient or remove their receiving_supported_living_payment flag."
                )
        income = sum_currency_float64(
            person,
            (
                "employment_income",
                "self_employment_income",
                "investment_income",
                "nz_superannuation",
                "jobseeker_support",
                "jobseeker_support_tax",
                "sole_parent_support",
                "sole_parent_support_tax",
                "supported_living_payment",
                "supported_living_payment_tax",
                "youth_payment",
                "youth_payment_tax",
                "young_parent_payment",
                "young_parent_payment_tax",
            ),
            period,
        )
        return _apply_partial_taxable_income_override(person, period, max_(income, 0))

    formula_2022_04_01._supports_partial_override_relocation = True

"""Sole Parent Support payment calculation (Social Security Act 2018, ss 29-33, Sch 4 Pt 2)."""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.ird.income_tax.taxable_income import (
    sum_currency_float64,
)
from policyengine_nz.working_for_families import entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SCH4_PT2 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118467/"
)


class receiving_sole_parent_support(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving Sole Parent Support"
    documentation = (
        "Whether MSD granted the person Sole Parent Support under section 29 "
        "of the Social Security Act 2018. The model does not test full "
        "entitlement, but pays nothing to a person aged under 20 (section "
        "29(1)(a)) or to a partnered person who is not marked is_sole_parent "
        "(section 29(2) living-apart exception)."
    )
    reference = SSA + "DLM6783164.html"


class sole_parent_support_weekly_assessable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    quantity_type = QuantityType.STOCK
    label = (
        "Weekly assessable income for Sole Parent Support (before clause 2 disregard)"
    )
    documentation = (
        "Weekly total income assessed under Income Test 1 before the Schedule 4 "
        "Part 2 clause 2 childcare earnings disregard. Sentinel -1 divides the "
        "person's annual employment, self-employment, and investment income "
        "(floored at zero) by 52. Supply a non-negative value to override."
    )
    reference = (SSA + "DLM6784552.html", SCH4_PT2)
    unit = NZD


class sole_parent_support_childcare_earnings_weekly(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly personal earnings used for childcare (Sch 4 Pt 2 cl 2)"
    documentation = (
        "Weekly personal earnings used to pay for childcare, eligible for up "
        "to a $20 per week disregard under Schedule 4 Part 2 clause 2."
    )
    reference = SCH4_PT2
    unit = NZD


class sole_parent_support_weekly_income_disregard(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = (
        "Weekly childcare earnings disregard for Sole Parent Support (Sch 4 Pt 2 cl 2)"
    )
    documentation = (
        "Weekly personal earnings disregarded under Schedule 4 Part 2 clause 2, "
        "capped at $20 per week."
    )
    reference = SCH4_PT2
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        p = parameters(period).gov.msd.sole_parent_support.payment_rates
        raw = np.asarray(
            entity_values(
                person, "sole_parent_support_childcare_earnings_weekly", period
            ),
            dtype=np.float64,
        )
        cap = float(p.childcare_earnings_disregard_maximum)
        with np.errstate(invalid="ignore"):
            clean = np.where(np.isfinite(raw) & (raw > 0.0), raw, 0.0)
            return np.minimum(clean, max(0.0, cap))


class sole_parent_support_weekly_income_test_reduction(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly Income Test 1 reduction for Sole Parent Support"
    documentation = (
        "Weekly reduction under Schedule 2 Income Test 1 applied to the "
        "whole-dollar floored assessable weekly income after subtracting the "
        "Schedule 4 Part 2 clause 2 childcare earnings disregard."
    )
    reference = (SSA + "DLM6784552.html", SCH4_PT2)
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        p = parameters(period).gov.msd.sole_parent_support.payment_rates
        raw_override = np.asarray(
            entity_values(
                person, "sole_parent_support_weekly_assessable_income", period
            ),
            dtype=np.float64,
        )
        with np.errstate(invalid="ignore"):
            has_override = np.isfinite(raw_override) & (raw_override >= 0.0)
        if np.all(has_override):
            derived_weekly = np.zeros(person.count, dtype=np.float64)
        else:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                own_annual = sum_currency_float64(
                    person,
                    (
                        "employment_income",
                        "self_employment_income",
                        "investment_income",
                    ),
                    period,
                )
                derived_weekly = np.maximum(0.0, own_annual) / WEEKS_IN_YEAR
        disregard = np.asarray(
            entity_values(
                person, "sole_parent_support_weekly_income_disregard", period
            ),
            dtype=np.float64,
        )
        with np.errstate(invalid="ignore"):
            weekly_income = where(has_override, raw_override, derived_weekly)
            net_assessable = np.maximum(0.0, weekly_income - disregard)
            floored = np.floor(net_assessable)
        reduction = p.income_test_1.calc(floored)
        return np.where(np.isnan(raw_override), np.nan, reduction)


class sole_parent_support(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Sole Parent Support"
    documentation = (
        "52 times the weekly Sole Parent Support MSD pays the person under "
        "sections 29-33 and Schedule 4 Part 2 of the Social Security Act 2018, "
        "at the rate in force on the period's start date. The amount is net "
        "cash; sole_parent_support_tax models the income tax the model assumes "
        "MSD pays to Inland Revenue on top of it under section 350(2)-(3). "
        "Rates start on 1 April 2022, so the first bare year is 2023. A NaN "
        "assessable income gives no payment."
    )
    reference = (SSA + "DLM6783164.html", SCH4_PT2)
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        p = parameters(period).gov.msd.sole_parent_support.payment_rates
        receiving = np.asarray(
            entity_values(person, "receiving_sole_parent_support", period), dtype=bool
        )
        age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
        has_partner = np.asarray(
            entity_values(person, "has_partner", period), dtype=bool
        )
        is_sole_parent = np.asarray(
            entity_values(person, "is_sole_parent", period), dtype=bool
        )
        min_age = float(p.eligibility.minimum_age)
        with np.errstate(invalid="ignore"):
            eligible = receiving & (age >= min_age) & (~has_partner | is_sole_parent)
        if not np.any(eligible):
            return np.zeros(person.count, dtype=np.float64)
        rate = float(p.rates.weekly)
        reduction = np.asarray(
            entity_values(
                person, "sole_parent_support_weekly_income_test_reduction", period
            ),
            dtype=np.float64,
        )
        with np.errstate(invalid="ignore"):
            weekly = np.where(
                eligible & np.isfinite(reduction), np.fmax(0.0, rate - reduction), 0.0
            )
        return weekly * WEEKS_IN_YEAR

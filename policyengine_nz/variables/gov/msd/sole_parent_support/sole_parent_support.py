"""Sole Parent Support payment calculation (Social Security Act 2018, ss 29-33, Sch 4 Pt 2)."""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
)
from policyengine_nz.working_for_families import entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SCH4_PT2 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118467/"
)
SSR = (
    "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/"
    "en/latest/"
)


class receiving_sole_parent_support(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving Sole Parent Support"
    documentation = (
        "Whether MSD granted the person Sole Parent Support under sections 29 "
        "and 30 of the Social Security Act 2018. The model does not test full "
        "entitlement (including dependent children under ss 30-31, living-apart "
        "or partner-sentencing grounds under s 30(d)-(e), split-care allocation "
        "under s 32, or expiry when the youngest child turns 14 under s 33), "
        "but pays nothing to a person aged under 20 (section 29(d)). Any paid "
        "amount stops the In-Work Tax Credit, so a family with income near the "
        "cut-out may be better off without the benefit: leave this false to "
        "model a family that does not take it."
    )
    reference = SSA + "DLM6783166.html"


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
        "Part 2 clause 2 childcare earnings disregard. Sentinel -1 divides "
        "annual employment, self-employment, and investment income (including a "
        "linked partner's assessable income when has_partner is true) by 52. "
        "Supply a non-negative value to override (required for a partnered "
        "beneficiary without a linked partner, or when MSD exercises Schedule 4 "
        "Part 2 clause 3 discretion)."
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
        raw = calculation_amount(
            entity_values(
                person, "sole_parent_support_childcare_earnings_weekly", period
            )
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
        "Weekly reduction under Schedule 2 Income Test 1 applied to assessable "
        "weekly income after subtracting the Schedule 4 Part 2 clause 2 "
        "childcare earnings disregard. Regulation 205 and Schedule 6 of the "
        "Social Security Regulations 2018 assess income over 52 weeks, so the "
        "test drops part-dollars once, from the year's income. The Act names no "
        "rounding: this follows Work and Income's yearly assessment example for "
        "NZ Superannuation."
    )
    reference = (SSA + "DLM6784552.html", SCH4_PT2, SSR)
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        p = parameters(period).gov.msd.sole_parent_support.payment_rates
        raw_override = calculation_amount(
            entity_values(
                person, "sole_parent_support_weekly_assessable_income", period
            )
        )
        with np.errstate(invalid="ignore"):
            is_sentinel = raw_override == -1.0
            invalid_negative = ~is_sentinel & (raw_override < 0.0)
        if np.any(invalid_negative):
            raise ValueError(
                "sole_parent_support_weekly_assessable_income must be "
                "non-negative or -1 to derive from annual income."
            )
        has_override = ~is_sentinel
        if np.all(has_override):
            derived_weekly = np.zeros(person.count, dtype=np.float64)
        else:
            receiving = np.asarray(
                entity_values(person, "receiving_sole_parent_support", period),
                dtype=bool,
            )
            age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
            has_partner = np.asarray(
                entity_values(person, "has_partner", period), dtype=bool
            )
            min_age = float(p.eligibility.minimum_age)
            unit = person.benefit_unit
            adult = person.has_role(BenefitUnit.ADULT)
            has_linked_partner = adult & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
            with np.errstate(invalid="ignore"):
                missing_partner_income = (
                    receiving
                    & (age >= min_age)
                    & has_partner
                    & ~has_linked_partner
                    & is_sentinel
                )
            if np.any(missing_partner_income):
                raise ValueError(
                    "Partnered Sole Parent Support without a linked partner "
                    "requires an explicit sole_parent_support_weekly_assessable_income "
                    "(accounting for Schedule 4 Part 2 clause 3)."
                )
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                own_annual = (
                    calculation_amount(
                        entity_values(person, "employment_income", period)
                    )
                    + calculation_amount(
                        entity_values(person, "self_employment_income", period)
                    )
                    + calculation_amount(
                        entity_values(person, "investment_income", period)
                    )
                )
                own_nonneg = np.where(
                    np.isnan(own_annual), np.nan, np.fmax(0.0, own_annual)
                )
                partner_annual = np.where(
                    has_linked_partner,
                    unit.sum(
                        np.where(np.isnan(own_nonneg), 0.0, own_nonneg),
                        role=BenefitUnit.ADULT,
                    )
                    - np.where(np.isnan(own_nonneg), 0.0, own_nonneg),
                    0.0,
                )
                partner_nan = np.where(
                    has_linked_partner,
                    (
                        unit.sum(
                            np.isnan(own_nonneg).astype(int), role=BenefitUnit.ADULT
                        )
                        - np.isnan(own_nonneg).astype(int)
                    )
                    > 0,
                    False,
                )
                combined_annual = np.where(
                    has_partner & has_linked_partner,
                    np.where(partner_nan, np.nan, own_nonneg + partner_annual),
                    own_nonneg,
                )
                derived_weekly = combined_annual / WEEKS_IN_YEAR
        disregard = calculation_amount(
            entity_values(person, "sole_parent_support_weekly_income_disregard", period)
        )
        with np.errstate(invalid="ignore"):
            weekly_income = np.where(has_override, raw_override, derived_weekly)
            is_posinf = np.isposinf(weekly_income)
            is_nan = np.isnan(weekly_income)
            finite_net = np.where(
                is_posinf | is_nan,
                0.0,
                np.maximum(0.0, weekly_income - disregard),
            )
        # Regulation 205 and Schedule 6 of the Social Security Regulations 2018
        # assess income over 52 weeks, so part-dollars drop once a year. The test's
        # weekly limits are whole dollars, so this equals dropping them from the
        # income over the limit. Rounding to cents first removes storage noise.
        annual_net = np.round(finite_net * WEEKS_IN_YEAR, 2)
        counted = np.floor(annual_net) / WEEKS_IN_YEAR
        reduction = np.asarray(p.income_test_1.calc(counted), dtype=np.float64)
        return np.where(is_nan, np.nan, np.where(is_posinf, np.inf, reduction))


class sole_parent_support(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Sole Parent Support"
    documentation = (
        "52 times the weekly Sole Parent Support MSD pays the person under "
        "sections 29-33 and Schedule 4 Part 2 of the Social Security Act 2018, "
        "at the rate in force on the period's start date. Income Test 1 counts "
        "whole dollars of the year's income after the childcare disregard. The "
        "amount is net cash; sole_parent_support_tax models the income tax the "
        "model assumes MSD pays to Inland Revenue on top of it under section 350(2)-(3). "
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
        min_age = float(p.eligibility.minimum_age)
        with np.errstate(invalid="ignore"):
            eligible = receiving & (age >= min_age)
        if not np.any(eligible):
            return np.zeros(person.count, dtype=np.float64)
        rate = float(p.rates.weekly)
        reduction = calculation_amount(
            entity_values(
                person, "sole_parent_support_weekly_income_test_reduction", period
            )
        )
        with np.errstate(invalid="ignore"):
            weekly = np.where(
                eligible & np.isfinite(reduction), np.fmax(0.0, rate - reduction), 0.0
            )
        return weekly * WEEKS_IN_YEAR

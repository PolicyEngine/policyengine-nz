"""Regulation 17 base rates for Accommodation Supplement."""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import (
    NZD,
    WEEKS_IN_YEAR,
    YEAR,
    BenefitUnit,
    Person,
    Variable,
    where,
)
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    partner_jobseeker_awards,
    partner_value,
    partnered_jobseeker_rates,
    regulation_community_spouse,
)


class accommodation_supplement_is_beneficiary(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = (
        "Applicant is being paid a benefit under Accommodation Supplement regulation 17"
    )
    documentation = (
        "Counts a positive Jobseeker Support or NZ Super payment, or receipt "
        "of a veteran's pension. For Jobseeker Support, set "
        "jobseeker_weekly_assessable_income on the benefit unit to assess the "
        "actual payment after its own income test. Set this flag and "
        "accommodation_supplement_weekly_base_rate for a main benefit the "
        "model does not calculate, such as Sole Parent Support or Supported "
        "Living Payment."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/sections/LMS96264/"

    def formula_2022_04_01(person, period, parameters):
        return (
            (person("jobseeker_support", period) > 0)
            | (person("nz_superannuation", period) > 0)
            | person("receiving_veterans_pension", period)
        )


class accommodation_supplement_weekly_base_rate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1
    unit = NZD
    label = "Applicant's assessed weekly base rate under regulation 17"
    documentation = (
        "Uses the maximum Jobseeker Support or gross NZ Super rates from April "
        "2022 and the maximum annual eldest-child Family Tax Credit divided by "
        "52 where applicable. A single Jobseeker beneficiary under 25 uses the "
        "rate at age 25. Link partners as adults in one benefit unit and supply "
        "child ages through its child role. If dependent children are supplied "
        "only as a count, the formula assumes a child under 16. Supply the "
        "assessed base rate for earlier dates, veteran's pension, other "
        "unmodelled benefits, a partner whose rate must be assessed under "
        "regulation 17(2)(e), or circumstances the model cannot infer. An "
        "unassessed (-1) or missing (NaN) amount gives a supplement of zero."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/sections/LMS96264/"

    def formula_2022_04_01(person, period, parameters):
        p = parameters(period).gov
        jobseeker = p.msd.jobseeker.payment_rates.rates
        super_rates = p.msd.superannuation.payment_rates.rates
        jobseeker_paid = person("jobseeker_support", period) > 0
        super_paid = person("nz_superannuation", period) > 0
        beneficiary = person("accommodation_supplement_is_beneficiary", period)
        partnered = person("accommodation_supplement_is_partnered", period)
        partnered_for_rate = partnered & ~regulation_community_spouse(
            person, period, parameters
        )
        sole_parent = person("is_sole_parent", period)
        children = person("accommodation_supplement_dependent_children", period)
        has_children = (
            (children > 0)
            | sole_parent
            | person("jobseeker_has_dependent_child", period)
        )
        youngest_14 = person("jobseeker_youngest_child_14_or_over", period)
        sole_parent_rate = where(
            youngest_14,
            jobseeker.single_youngest_child_14_or_over,
            jobseeker.sole_parent,
        )

        # The under-25 rule uses the maximum rate at age 25, with other
        # circumstances unchanged. Only a paid Jobseeker beneficiary uses 1(c).
        transfer = person("jobseeker_2013_transfer", period) & jobseeker_paid
        single_jobseeker = where(
            has_children,
            sole_parent_rate,
            where(transfer, jobseeker.single_2013_transfer, jobseeker.single_25_plus),
        )
        living_alone = person("living_alone", period)
        single_super = where(
            living_alone, super_rates.single_living_alone, super_rates.single_sharing
        )
        single_rate = where(super_paid, single_super, single_jobseeker)

        # Clauses 1(g) and (h) are individual rates, while 1(j) covers both
        # shares of one award. Regulation 17(2)(h) assumes Jobseeker rates.
        partner_main, partner_super = partner_jobseeker_awards(
            person, period, parameters
        )
        clause_g, clause_h, clause_j = partnered_jobseeker_rates(
            jobseeker, has_children
        )
        partner_jobseeker_paid = partner_value(person, jobseeker_paid.astype(int)) > 0
        partner_super_paid = partner_value(person, super_paid.astype(int)) > 0
        partnered_jobseeker = where(
            partner_main,
            clause_g * (1 + partner_jobseeker_paid),
            where(
                partner_super,
                clause_h + super_rates.couple_each * partner_super_paid,
                clause_j,
            ),
        )
        # Schedule 4 Part 1 clause 6 changes the applicant's Jobseeker
        # rate. Regulation 17(2)(d) still counts their partner's paid rate.
        partnered_jobseeker = where(
            sole_parent,
            sole_parent_rate
            + clause_g * partner_jobseeker_paid
            + super_rates.couple_each * partner_super_paid,
            partnered_jobseeker,
        )
        partnered_super = (
            super_rates.couple_each * (1 + partner_super_paid)
            + clause_h * partner_jobseeker_paid
        )
        couple_rate = where(
            super_paid,
            partnered_super,
            where(jobseeker_paid, partnered_jobseeker, clause_j),
        )
        base_rate = where(partnered_for_rate, couple_rate, single_rate)

        # Regulation 17(2)(d)(ii) conditions the addition on an under-16 child
        # where there is a partner. With only a child count, use the under-16 rate.
        ages = person("age", period)
        unit = person.benefit_unit
        has_child_16_or_over = unit.sum(ages >= 16, role=BenefitUnit.CHILD) > 0
        partnered_beneficiary = partnered_for_rate & beneficiary
        add_ftc = has_children & ~(partnered_beneficiary & has_child_16_or_over)
        ftc = p.ird.working_for_families.family_tax_credit_rates.rates.eldest_child

        # An assessed override can supply rates outside the model's coverage.
        partner_on_other_benefit = (
            (partner_value(person, beneficiary.astype(int)) > 0)
            & ~partner_jobseeker_paid
            & ~partner_super_paid
        )
        unknown_benefit = beneficiary & ~(jobseeker_paid | super_paid)
        unknown_partner_rate = (
            partnered_for_rate
            & beneficiary
            & (
                partner_on_other_benefit
                | (jobseeker_paid & partner_main & ~partner_jobseeker_paid)
                | (jobseeker_paid & partner_super & ~partner_main & ~partner_super_paid)
            )
        )
        return where(
            unknown_benefit | unknown_partner_rate,
            -1,
            base_rate + where(add_ftc, ftc / WEEKS_IN_YEAR, 0),
        )

"""Accommodation Supplement weekly income and regulation 18 reduction."""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import (
    NZD,
    WEEKS_IN_YEAR,
    YEAR,
    BenefitUnit,
    Person,
    Variable,
    np,
    where,
)


def regulation_community_spouse(person, period, parameters):
    thresholds = parameters(
        period
    ).gov.msd.accommodation_supplement.income_test.thresholds
    return thresholds.community_spouse_rules & person(
        "accommodation_supplement_is_community_spouse", period
    )


def partner_value(person, values):
    """Find the other adult's value in a benefit unit with two adults."""
    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    linked = adult & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
    return where(linked, unit.sum(values, role=BenefitUnit.ADULT) - values, 0)


def relevant_weekly_income(person, period, includes_partner):
    own = person("accommodation_supplement_weekly_assessable_income", period)
    return own + where(includes_partner, partner_value(person, own), 0)


def partnered_jobseeker_rates(rates, has_children):
    """Return the clause 1(g), (h) and (j) rates, in that order."""
    return (
        where(has_children, rates.partnered_with_children, rates.couple_one_eligible),
        where(
            has_children, rates.partner_on_super_with_children, rates.partner_on_super
        ),
        where(has_children, rates.couple_with_children, rates.couple_both_eligible),
    )


def partner_jobseeker_awards(person, period, parameters):
    """Identify the partner's award for Schedule 4 Part 1 clauses 1(g) and (h)."""
    age = person("age", period)
    super_age = parameters(
        period
    ).gov.msd.superannuation.payment_rates.eligibility.age_threshold
    jobseeker = person("receiving_jobseeker_support", period) & (age >= 16)
    super_or_pension = (
        person("receiving_nz_super", period) & (age >= super_age)
    ) | person("receiving_veterans_pension", period)
    linked_jobseeker = partner_value(person, jobseeker.astype(int)) > 0
    linked_super = partner_value(person, super_or_pension.astype(int)) > 0
    partner_main = linked_jobseeker | (
        person("jobseeker_partner_has_main_benefit", period) & ~linked_super
    )
    partner_super = linked_super | person(
        "jobseeker_partner_has_super_or_veterans_pension", period
    )
    return partner_main, partner_super


class accommodation_supplement_weekly_assessable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    unit = NZD
    label = "Person's assessed weekly income for Accommodation Supplement"
    documentation = (
        "The default approximates Schedule 3 Part 2 income before tax: it adds "
        "the person's annual employment, self-employment and investment income "
        "and divides by 52. The Accommodation Supplement uses its own measure "
        "because Jobseeker assessable income is already combined and can reflect "
        "a Jobseeker childcare disregard. Supply the person's assessed weekly "
        "amount when income varies within the year, or to include other income "
        "and apply statutory disregards, including for board and accommodation "
        "income under clause 8. Leave out statutory payments under clause 8(1)(a), "
        "including Jobseeker Support, NZ Super and veteran's pension. Report the "
        "applicant and any partner as the two adults of a benefit unit."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6784812/"

    def formula(person, period, parameters):
        annual = (
            person("employment_income", period)
            + person("self_employment_income", period)
            + person("investment_income", period)
        )
        return annual / WEEKS_IN_YEAR


class accommodation_supplement_relevant_weekly_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    unit = NZD
    label = "Relevant weekly Accommodation Supplement income under regulation 18"
    documentation = (
        "The applicant's assessed weekly income plus the income of the other "
        "adult in their benefit unit if partnered. Regulation 18(2A) assesses "
        "community spouses on their own income. For an unlinked partner, "
        "supply the combined amount on the applicant's income input."
    )

    def formula_2018_11_26(person, period, parameters):
        partnered = person("accommodation_supplement_is_partnered", period)
        community_spouse = regulation_community_spouse(person, period, parameters)
        return relevant_weekly_income(person, period, partnered & ~community_spouse)


class accommodation_supplement_weekly_income_level(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    unit = NZD
    label = "Weekly income that stops Jobseeker Support under regulation 18(3)"
    documentation = (
        "The first whole dollar at which Jobseeker Support pays zero. Regulation "
        "18(3)(b) applies Income Test 3 to the sole-parent rates. The formula "
        "uses the dated Schedule 4 Part 1 rates available from April 2022."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/sections/LMS96265/"

    def formula_2022_04_01(person, period, parameters):
        jobseeker = parameters(period).gov.msd.jobseeker
        rates = jobseeker.payment_rates.rates
        children = person("accommodation_supplement_dependent_children", period)
        sole_parent = person("is_sole_parent", period)
        partnered = (
            person("accommodation_supplement_is_partnered", period) & ~sole_parent
        )
        youngest_14 = person("jobseeker_youngest_child_14_or_over", period)
        partner_main, partner_super = partner_jobseeker_awards(
            person, period, parameters
        )
        has_children = (children > 0) | person("jobseeker_has_dependent_child", period)
        clause_g, clause_h, clause_j = partnered_jobseeker_rates(rates, has_children)
        single_rate = where(
            sole_parent | has_children,
            where(
                youngest_14, rates.single_youngest_child_14_or_over, rates.sole_parent
            ),
            rates.single_25_plus,
        )
        couple_rate = where(
            partner_main, clause_g, where(partner_super, clause_h, clause_j)
        )
        maximum_rate = where(partnered, couple_rate, single_rate)

        test_3 = jobseeker.income_test.income_test_3
        test_4 = jobseeker.income_test.income_test_4
        uses_test_4 = partnered & (partner_main | partner_super)
        # Both tests have a single positive marginal reduction rate.
        return np.ceil(
            where(
                uses_test_4,
                test_4.thresholds[1] + maximum_rate / test_4.rates[1],
                test_3.thresholds[1] + maximum_rate / test_3.rates[1],
            )
        )


class accommodation_supplement_weekly_income_reduction(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    unit = NZD
    label = "Weekly Accommodation Supplement reduction for a non-beneficiary"
    documentation = (
        "Regulation 18 counts complete dollars of weekly income above the "
        "applicable level. Section 423(3) adds one dollar of weekly income "
        "per complete $100 of cash assets above the applicable threshold. "
        "For assessment dates before 1 April 2022, supply any applicable "
        "reduction as an input because the model lacks the Jobseeker rates."
    )
    reference = [
        "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/sections/LMS96265/",
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6783993/",
    ]

    def formula_2022_04_01(person, period, parameters):
        thresholds = parameters(
            period
        ).gov.msd.accommodation_supplement.income_test.thresholds
        partnered = person("accommodation_supplement_is_partnered", period)
        children = person("accommodation_supplement_dependent_children", period)
        assets = person("accommodation_supplement_cash_assets", period)
        sole_parent = person("is_sole_parent", period)
        asset_threshold = where(
            partnered | sole_parent | (children > 0),
            thresholds.cash_assets_income_threshold_couple,
            thresholds.cash_assets_income_threshold_single,
        )
        deemed = np.floor(
            np.maximum(assets - asset_threshold, 0)
            / thresholds.cash_assets_per_dollar_of_weekly_income
        )
        income = person("accommodation_supplement_relevant_weekly_income", period)
        level = person("accommodation_supplement_weekly_income_level", period)
        excess = np.floor(np.maximum(income + deemed - level, 0))
        beneficiary = person("accommodation_supplement_is_beneficiary", period)
        return where(beneficiary, 0, excess * thresholds.income_reduction_rate)

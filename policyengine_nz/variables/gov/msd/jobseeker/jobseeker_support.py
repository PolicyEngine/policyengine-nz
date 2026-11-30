"""Jobseeker Support payment calculation."""

from policyengine_nz.model_api import *


class receiving_jobseeker_support(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving Jobseeker Support"
    documentation = (
        "Whether MSD granted the person Jobseeker Support in their own right, under "
        "section 20 or on the ground of hardship under section 25. The model does "
        "not test entitlement."
    )
    reference = [
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6783145/",
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6783157/",
    ]


class is_sole_parent(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Is sole parent"
    documentation = (
        "Whether the person is a single beneficiary with a dependent child for "
        "benefit purposes, including a person treated as single under Schedule 4 "
        "Part 1 clause 6. For Jobseeker Support it selects the clause 1(e) or 1(f) "
        "rate even when has_partner is set."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"


class has_partner(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Has partner"
    documentation = "Whether person has a partner/spouse for benefit purposes"
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6783126/"


class jobseeker_lives_with_parent(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Lives with a parent under Jobseeker Support rules"
    documentation = (
        "Whether the person lives in the same home as a parent, guardian or person "
        "acting as a parent, after the exclusions in Schedule 4 Part 1 clause 8. For "
        "a single beneficiary under 20 without a dependent child, it selects the "
        "clause 1(a) rate. Clause 1(a) sets no child condition, and clause 1(f) "
        "covers only 'any other' single beneficiary with dependent children. Like "
        "rulespec-nz, though, the formula gives a single beneficiary with a "
        "dependent child the clause 1(e) or 1(f) rate at any age, since the model "
        "holds no youngest-child age to separate clause 1(e) from 1(f). The model "
        "treats clause 1(a)(ii), a benefit that commenced on or after 1 July 1998, "
        "as met: anyone under 20 on or after 1 April 2022 was born after that date."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"


class jobseeker_has_dependent_child(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Beneficiary or partner has a dependent child for Jobseeker Support"
    documentation = (
        "Whether the beneficiary or their partner has a dependent child, as "
        "Schedule 2 defines it and Schedule 4 Part 1 clause 7 narrows it. By "
        "default, whether the person is an adult in a benefit unit with a member "
        "in the child role aged under 18. Set it where the definition differs, for "
        "example for a child who attracts an orphan's benefit or an unsupported "
        "child's benefit, or a financially independent 16 or 17 year old. If you "
        "set it for anyone, set it for every adult: policyengine-core takes it as "
        "false for each person left unset."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"

    def formula(person, period, parameters):
        children = person.benefit_unit.sum(
            person("is_child", period), role=BenefitUnit.CHILD
        )
        return person.has_role(BenefitUnit.ADULT) & (children > 0)


class jobseeker_partner_has_own_benefit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner has a benefit in their own right"
    documentation = (
        "Whether the person's partner has, in their own right, a main "
        "benefit, NZ Superannuation or a veteran's pension (Schedule 4 Part 1 "
        "clauses 1(g) and 1(h)). Set it for a partner outside the benefit unit or on "
        "a benefit the model does not compute. A partner in the same two-adult "
        "benefit unit who receives Jobseeker Support or NZ Superannuation counts "
        "without it."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"


class jobseeker_2013_transfer(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Qualifying Jobseeker Support transfer in July 2013"
    documentation = (
        "Whether the person moved to Jobseeker Support on 15 July 2013 under "
        "Schedule 32 clause 2(9) and (11), or clause 10(6) and (8), of the Social "
        "Security Act 1964 (Schedule 4 Part 1 clause 1(c))."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"


class jobseeker_weekly_assessable_income(Variable):
    value_type = float
    entity = BenefitUnit
    definition_period = YEAR
    label = "Weekly income for the Jobseeker Support income tests"
    documentation = (
        "A weekly amount, although the period is a year: the total weekly income of "
        "the beneficiary and any partner, as Income Tests 1, 3 and 4 in Schedule 2 "
        "count it, after any clause 5 childcare disregard. The model does not "
        "compute it, and it defaults to 0, so the formula deducts nothing under the "
        "income tests unless a caller sets it."
    )
    unit = NZD
    reference = [
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6784552.html",
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6784556.html",
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6784558.html",
    ]


class jobseeker_support(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Jobseeker Support"
    documentation = (
        "52 times the weekly Jobseeker Support MSD pays the person, at the rates in "
        "force on the first day of the period: for a calendar year Y, the rates "
        "from 1 April of Y - 1, without the increase on 1 April of Y. Under "
        "regulation 191(2) of the Social Security Regulations 2018, MSD pays a "
        "clause 1(j) couple rate half to the beneficiary and half to the partner: "
        "in a benefit unit of two partners each gets half, and a beneficiary whose "
        "partner is not in the benefit unit gets half. The model pays a clause 1(g) "
        "or 1(h) rate wholly to its recipient, so a partner on NZ Superannuation "
        "gets no Jobseeker Support. Not modelled: entitlement, "
        "the clause 2 housekeeper amount, the clause 3 special rate, the half rates "
        "under sections 183C and 23C, apportionment that MSD determines under "
        "regulation 191(3), and instalment rounding."
    )
    reference = [
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/",
        "https://www.legislation.govt.nz/regulation/public/2018/0202/latest/LMS96732.html",
    ]
    unit = NZD

    def formula(person, period, parameters):
        # Check eligibility
        receiving_jobseeker = person("receiving_jobseeker_support", period)
        age = person("age", period)
        has_partner = person("has_partner", period)
        is_sole_parent = person("is_sole_parent", period)

        # Get payment rates
        p = parameters(period).gov.msd.jobseeker.payment_rates.rates

        # Determine rate based on circumstances
        rate_weekly = select(
            [
                is_sole_parent,
                (age >= 18) * (age <= 24) * not_(has_partner),
                (age >= 25) * not_(has_partner),
                has_partner,  # Simplified - would need to check if partner also eligible
            ],
            [
                p.sole_parent,
                p.single_18_24,
                p.single_25_plus,
                p.couple_one_eligible,  # Simplified - using one eligible rate
            ],
            default=0,
        )

        # Convert to annual amount
        annual_amount = rate_weekly * WEEKS_IN_YEAR

        return where(receiving_jobseeker, annual_amount, 0)

    def formula_2022_04_01(person, period, parameters):
        receiving = person("receiving_jobseeker_support", period)
        age = person("age", period)
        sole_parent = person("is_sole_parent", period)
        partnered = person("has_partner", period) & ~sole_parent

        # Link partners only in a benefit unit of exactly two partnered adults.
        unit = person.benefit_unit
        couple_unit = (unit.nb_persons(BenefitUnit.ADULT) == 2) & (
            unit.sum(partnered, role=BenefitUnit.ADULT) == 2
        )
        with_partner = person.has_role(BenefitUnit.ADULT) & couple_unit

        own_child = person("jobseeker_has_dependent_child", period)
        has_child = sole_parent | where(
            with_partner, unit.any(own_child, role=BenefitUnit.ADULT), own_child
        )
        own_right = receiving | (person("nz_superannuation", period) > 0)
        partner_own_right = with_partner & (
            unit.sum(own_right, role=BenefitUnit.ADULT) - own_right > 0
        )
        separate_benefits = partnered & (
            partner_own_right | person("jobseeker_partner_has_own_benefit", period)
        )
        single_parent = ~partnered & has_child
        childless_single = ~partnered & ~has_child
        young_single = childless_single & (age < 25)
        young_at_home = (
            young_single & (age < 20) & person("jobseeker_lives_with_parent", period)
        )
        protected_rate = (
            childless_single & (age >= 25) & person("jobseeker_2013_transfer", period)
        )

        jobseeker = parameters(period).gov.msd.jobseeker
        rates = jobseeker.payment_rates.rates
        weekly_rate = select(
            [
                separate_benefits,
                partnered,
                single_parent,
                young_at_home,
                young_single,
                protected_rate,
                childless_single & (age >= 25),
            ],
            [
                where(
                    has_child, rates.partnered_with_children, rates.couple_one_eligible
                ),
                where(
                    has_child, rates.couple_with_children, rates.couple_both_eligible
                ),
                rates.sole_parent,
                rates.single_under_20_living_with_parent,
                rates.single_18_24,
                rates.single_2013_transfer,
                rates.single_25_plus,
            ],
            default=0,
        )

        income = unit("jobseeker_weekly_assessable_income", period)
        tests = jobseeker.income_test
        reduction = select(
            [single_parent | protected_rate, separate_benefits],
            [tests.income_test_1.calc(income), tests.income_test_4.calc(income)],
            default=tests.income_test_3.calc(income),
        )
        grant = where(receiving, max_(0, weekly_rate - reduction), 0)

        # Under regulation 191(2), MSD pays a clause 1(j) couple rate half to the
        # beneficiary and half to the partner. The model pays a clause 1(g) or 1(h)
        # rate wholly to its recipient.
        partner_share = where(partnered & ~separate_benefits, grant / 2, 0)
        from_partner = where(
            with_partner,
            unit.sum(partner_share, role=BenefitUnit.ADULT) - partner_share,
            0,
        )
        weekly_payment = grant - partner_share + from_partner
        return weekly_payment * WEEKS_IN_YEAR

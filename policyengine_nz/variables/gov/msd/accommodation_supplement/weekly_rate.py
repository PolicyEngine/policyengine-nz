from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import (
    NZD,
    WEEKS_IN_YEAR,
    YEAR,
    BenefitUnit,
    Person,
    Variable,
    min_,
    np,
    select,
    where,
)
from policyengine_nz.working_for_families import orphans_or_unsupported_child_paid
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    dependent_child_age_and_status,
    has_asset_dependent_child,
    partner_value,
    schedule_4_included_children,
    stored_or_calculated_amount,
)
from policyengine_nz.working_for_families import entity_values

# Period N is the tax year ending 31 March N, and the formulas read parameters
# on 1 January N. Each input states the applicant's circumstances on that date.
# policyengine-core answers a request for a month from the period with the
# month's calendar year, so April to December 2026 read period 2026, the tax
# year that ended on 31 March 2026. The inputs and the cash assets test are
# stocks, so that answer is the year's value, and for the amount it is a twelfth.


class accommodation_supplement_area(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Applicant's statutory Accommodation Supplement area (1 to 4)"
    documentation = (
        "Area under Schedule 4, Part 7, clause 8. Any other value gives a "
        "supplement of 0."
    )


class accommodation_supplement_is_partnered(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Accommodation Supplement applicant is in a relationship"

    def formula(person, period, parameters):
        from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
            partnered_with_youth_grant,
            youth_payment_grant_mask,
        )

        youth = youth_payment_grant_mask(person, period, parameters)
        return partnered_with_youth_grant(person, period, youth)


class accommodation_supplement_is_community_spouse(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Applicant is a community spouse or partner under Schedule 2"
    documentation = (
        "Sets the cap under Schedule 4, Part 7, clause 6A, which the Social "
        "Security (Accommodation Supplement) Amendment Act 2022, section 9 "
        "inserted on 26 November 2022. Before then a community spouse or "
        "partner gets the cap of a person in a relationship."
    )


class accommodation_supplement_outside_2022_amendment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = False
    label = "Applicant is outside the groups the 2022 community spouse rule applies to"
    documentation = (
        "Schedule 1, clause 94 applies the 2022 amendments only to a person "
        "who was entitled to, had applied for and was receiving a supplement "
        "immediately before 26 November 2022, an applicant whose application "
        "was made but not withdrawn or determined before then, and an "
        "applicant whose application is made after it. True for anyone else, "
        "such as a person whose supplement was suspended at that commencement "
        "and later restored without a new application. It keeps clause 6A "
        "from applying until 1 April 2027, when Schedule 1, clause 132 "
        "applies clause 6A, as the 2026 Act replaced it, to every supplement."
    )


class accommodation_supplement_dependent_children(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = (
        "Applicant's dependent children, including any covered by an orphan's "
        "or unsupported child's benefit"
    )
    documentation = (
        "Count every dependent child. Members under 18 in the benefit "
        "unit's child role, except a financially independent one of 16 or 17, "
        "are also counted automatically when this input is "
        "lower. Regulation 15 counts them all for the cash assets limit. "
        "Schedule 4, Part 7, clause 7 excludes children covered by an orphan's "
        "or unsupported child's benefit from cap selection. From period 2027 "
        "the model counts the children under 18 for whom it pays one of those "
        "benefits. An 18-year-old included here must be entered in "
        "accommodation_supplement_excluded_children. An entered count replaces "
        "the model's for everyone in the run that year. For earlier periods, "
        "record those children there."
    )


class accommodation_supplement_excluded_children(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Applicant's dependent children covered by an orphan's or unsupported child's benefit"
    documentation = (
        "Included in accommodation_supplement_dependent_children and removed "
        "from it for Schedule 4 rate and cap selection (Schedule 4, Part 1, "
        "clause 7 and Part 7, clause 7). An entered count overrides the formula "
        "for everyone in the run that year. From period 2027 an entered count "
        "applies only to its own year."
    )

    def formula_2026_04_01(person, period, parameters):
        excluded = (
            person.has_role(BenefitUnit.CHILD)
            & dependent_child_age_and_status(person, period)
            & orphans_or_unsupported_child_paid(person, period)
        )
        return where(
            person.has_role(BenefitUnit.ADULT),
            person.benefit_unit.sum(excluded),
            excluded.astype(int),
        )


class accommodation_supplement_is_homeowner(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Applicant is assessed under the homeowner cost rules"
    documentation = (
        "True for mortgage and other home ownership payments (Schedule 4, "
        "Part 7, clauses 4 to 6; from 1 April 2027, clauses 4 to 6AA). False "
        "for rent, board or, from 2 March "
        "2026, contributions (clauses 1 to 3)."
    )


class accommodation_supplement_receives_supported_living_payment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = False
    label = (
        "Person receives Supported Living Payment or an equivalent emergency benefit"
    )
    documentation = (
        "Report the person's own receipt under Schedule 4 Part 7 clause 6B(a) to (c). "
        "This covers restricted work capacity or total blindness, caring for another "
        "person, or an emergency benefit equivalent under section 63(4) to either "
        "payment. The threshold also counts a positive supported_living_payment, so "
        "this input is needed only for a payment that the model does not "
        "calculate. A partner's receipt "
        "counts only if the partner is the other adult in the applicant's benefit "
        "unit, so include a partner who receives one of these payments there."
    )


class accommodation_supplement_is_specified_person(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = False
    label = "Specified person for the Accommodation Supplement homeowner threshold"
    documentation = (
        "From 1 April 2027, Schedule 4 Part 7 clause 6B (2026 Act No 54, "
        "section 15) counts the applicant's or partner's Supported Living Payment, "
        "equivalent emergency benefit, NZ Super or veteran's pension. "
        "Clause 6A treats a community spouse as single, so there is no partner "
        "for clause 6B. Regulations 17(2)(ea) and (i), 18(2A)(b) and section "
        "67(e)(ii) also leave out the partner in long-term residential care. "
        "Counting that partner's payment among the other unchanged circumstances "
        "would keep the 30% threshold instead of 40%, worth $26.08 a week on a "
        "$372.55 base before caps and rounding. Official papers on the 2026 "
        "change lean that way. The Cabinet paper (paragraphs 31 to 34), the "
        "disclosure statement and Work and Income's page of 14 May 2026 exempt "
        "recipients and their partners in general words. None of them mentions a "
        "community spouse. A supplied value replaces the formula for everyone in "
        "the run, for its own period only. It does not carry over to later years, "
        "but accommodation_supplement_receives_supported_living_payment does. For "
        "a community spouse, a supplied value must reflect only their own payments."
    )

    def formula_2027_04_01(person, period, parameters):
        own = (
            entity_values(
                person,
                "accommodation_supplement_receives_supported_living_payment",
                period,
            )
            | (entity_values(person, "supported_living_payment", period) > 0)
            | (entity_values(person, "nz_superannuation", period) > 0)
            | entity_values(person, "receiving_veterans_pension", period)
        )
        partner = (
            (partner_value(person, own.astype(int)) > 0)
            | entity_values(
                person, "jobseeker_partner_has_super_or_veterans_pension", period
            )
            | entity_values(
                person,
                "supported_living_payment_partner_has_super_or_veterans_pension",
                period,
            )
        )
        partnered = entity_values(
            person, "accommodation_supplement_is_partnered", period
        )
        community = entity_values(
            person, "accommodation_supplement_is_community_spouse", period
        )
        return own | (partnered & ~community & partner)


class accommodation_supplement_weekly_costs(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    unit = NZD
    label = "Applicant's assessed weekly costs counted for the Accommodation Supplement"
    documentation = (
        "Weekly amount on 1 January of the period, assessed outside the model. "
        "For tax years to 2025-26, supply weekly accommodation costs, with "
        "accommodation costs as defined in section 65(2) before its repeal on "
        "2 March 2026. From 2026-27, supply weekly qualifying accommodation "
        "costs under Schedule 4, Part 7, clause 7, as substituted by the Social "
        "Assistance Legislation (Accommodation Supplement and Income-related "
        "Rent) Amendment Act 2025. For joint tenants in a relationship, supply "
        "the total of both members' costs, since section 68(1) treats a couple "
        "as one joint tenant; from 2 March 2026 that is the total of the "
        "qualifying costs assessed for each member. A NaN amount, which only a "
        "calculation can supply since Core refuses NaN in a numeric input, "
        "counts as no costs."
    )


def _weekly_amount_before_abatement(
    person, period, parameters, single_rate, homeowner_share
):
    p = parameters(period).gov.msd.accommodation_supplement
    area = entity_values(person, "accommodation_supplement_area", period)
    valid_area = (area >= 1) & (area <= 4)
    area_key = np.array(["", "area_1", "area_2", "area_3", "area_4"])[
        where(valid_area, area, 1)
    ]

    partnered = entity_values(person, "accommodation_supplement_is_partnered", period)
    partnered_for_rate = partnered & np.logical_not(single_rate)
    included_children = schedule_4_included_children(person, period)
    larger_family = (included_children >= 2) | (
        partnered_for_rate & (included_children == 1)
    )
    rate_category = select(
        [
            larger_family,
            partnered_for_rate,
            included_children == 1,
        ],
        [
            "family_2_plus_children",
            "couple",
            "family_1_child",
        ],
        default="single",
    )
    cap = p.payment_rates.rates[area_key][rate_category]

    thresholds = p.income_test.thresholds
    homeowner = entity_values(person, "accommodation_supplement_is_homeowner", period)
    share = where(
        homeowner,
        homeowner_share,
        thresholds.rent_or_board_base_rate_share,
    )
    base_rate = calculation_amount(
        entity_values(person, "accommodation_supplement_weekly_base_rate", period)
    )
    costs = calculation_amount(
        entity_values(person, "accommodation_supplement_weekly_costs", period)
    )
    # fmax takes 0 where the costs are NaN.
    gross = thresholds.subsidy_rate * np.fmax(0, costs - share * base_rate)
    return where(valid_area & (base_rate >= 0), min_(gross, cap), 0)


class accommodation_supplement_before_abatement(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    unit = NZD
    label = "Annualised Accommodation Supplement before income abatement and rounding"
    documentation = (
        "52 times the weekly rate on 1 January of the period, before abatement "
        "under regulation 18 and rounding under regulation 19. A rate that "
        "changes within the tax year does not change this amount. The weeks "
        "from 2 to 31 March 2026 fall in period 2026, and their rates do not "
        "enter it: Schedule 1, clause 105 applies the new cost rules to "
        "existing grants for weeks starting on or after 2 March 2026, subject "
        "to clause 104, which keeps the earlier rules for the section 301 "
        "decision on an application made before that date that was not "
        "withdrawn, did not lapse and was not decided. The amount is 0 "
        "for an area outside 1 to 4, an unassessed (-1) base rate or a tax "
        "year before 2018-19, since the Act's supplement starts on 26 November "
        "2018. The 2027 homeowner thresholds hold for every supplement from "
        "2027-28 (Schedule 1, clause 132)."
    )
    reference = [
        "https://www.legislation.govt.nz/act/public/2018/32/en/2018-11-26/sections/LMS118453/",
        "https://www.legislation.govt.nz/act/public/2018/32/en/2022-11-26/sections/LMS118453/",
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS789928/",
        "https://www.legislation.govt.nz/act/public/2026/54/en/latest/sections/LMS1607698/",
    ]

    def formula_2018_11_26(person, period, parameters):
        weekly = entity_values(
            person, "accommodation_supplement_weekly_before_abatement", period
        )
        return weekly * WEEKS_IN_YEAR


def _weekly_before_abatement_2018(person, period, parameters):
    thresholds = parameters(
        period
    ).gov.msd.accommodation_supplement.income_test.thresholds
    return _weekly_amount_before_abatement(
        person,
        period,
        parameters,
        single_rate=False,
        homeowner_share=thresholds.homeowner_base_rate_share,
    )


def _weekly_before_abatement_2022(person, period, parameters):
    thresholds = parameters(
        period
    ).gov.msd.accommodation_supplement.income_test.thresholds
    community_spouse = entity_values(
        person, "accommodation_supplement_is_community_spouse", period
    )
    outside = entity_values(
        person, "accommodation_supplement_outside_2022_amendment", period
    )
    return _weekly_amount_before_abatement(
        person,
        period,
        parameters,
        single_rate=community_spouse & ~outside,
        homeowner_share=thresholds.homeowner_base_rate_share,
    )


def _weekly_before_abatement_2027(person, period, parameters):
    thresholds = parameters(
        period
    ).gov.msd.accommodation_supplement.income_test.thresholds
    specified = entity_values(
        person, "accommodation_supplement_is_specified_person", period
    )
    homeowner_share = where(
        specified,
        thresholds.specified_person_homeowner_base_rate_share,
        thresholds.homeowner_base_rate_share,
    )
    return _weekly_amount_before_abatement(
        person,
        period,
        parameters,
        single_rate=entity_values(
            person, "accommodation_supplement_is_community_spouse", period
        ),
        homeowner_share=homeowner_share,
    )


def _payable_supplement(person, period, computed_weekly):
    weekly = stored_or_calculated_amount(
        person,
        "accommodation_supplement_weekly_before_abatement",
        period,
        computed_weekly,
    )
    meets_assets_test = entity_values(
        person, "accommodation_supplement_meets_cash_assets_test", period
    )
    reduction = entity_values(
        person, "accommodation_supplement_weekly_income_reduction", period
    )
    rounded = np.ceil(np.round(np.fmax(weekly - reduction, 0), 11))
    excluded = entity_values(
        person, "accommodation_supplement_is_excluded_by_pension_income", period
    )
    return where(meets_assets_test & ~excluded, rounded * WEEKS_IN_YEAR, 0)


class accommodation_supplement_weekly_before_abatement(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    unit = NZD
    label = "Weekly Accommodation Supplement before income abatement and rounding"

    def formula_2018_11_26(person, period, parameters):
        return _weekly_before_abatement_2018(person, period, parameters)

    # Clause 6A, for the groups in Schedule 1, clause 94.
    def formula_2022_11_26(person, period, parameters):
        return _weekly_before_abatement_2022(person, period, parameters)

    # Clause 6A and the homeowner thresholds, for every supplement.
    def formula_2027_04_01(person, period, parameters):
        return _weekly_before_abatement_2027(person, period, parameters)


class accommodation_supplement_cash_assets(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1
    unit = NZD
    label = "Applicant's assessed cash assets after applicable exemptions and partner aggregation"
    documentation = (
        "The default of -1 means not assessed and fails the cash assets test, as "
        "does a NaN amount, which only a calculation can supply since Core "
        "refuses NaN in a numeric input. Before 26 November 2022, and afterwards "
        "for a person outside Schedule 1, clause 94's groups, former section "
        "69(2) leaves out the assets of a spouse or partner in the "
        "circumstances of section 67(c)."
    )


class accommodation_supplement_meets_cash_assets_test(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Applicant meets the Accommodation Supplement cash assets requirement"
    documentation = (
        "Regulation 15(1) has kept its limits since it started on 26 November "
        "2018, so the test applies from the 2018-19 tax year. Earlier years give "
        "false."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/2018-10-15/sections/LMS96256/"

    def formula_2018_11_26(person, period, parameters):
        thresholds = parameters(
            period
        ).gov.msd.accommodation_supplement.income_test.thresholds
        partnered = entity_values(
            person, "accommodation_supplement_is_partnered", period
        )
        has_children = has_asset_dependent_child(person, period)
        limit = where(
            partnered | has_children,
            thresholds.cash_assets_limit_couple,
            thresholds.cash_assets_limit_single,
        )
        assets = entity_values(person, "accommodation_supplement_cash_assets", period)
        return (assets >= 0) & (assets <= limit)


class accommodation_supplement(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    unit = NZD
    label = "Annualised payable Accommodation Supplement"
    documentation = (
        "52 times the weekly amount on 1 January of the period, rounded up to "
        "the complete dollar under regulation 19 after the regulation 18 income "
        "reduction. Cash assets must be assessed and within the regulation 15 "
        "limit. Section 67(e) excludes NZ Super and veteran's pension recipients "
        "whose other income is above the Schedule 5 Part 2 limit. It assumes "
        "the applicant meets the other eligibility requirements."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/sections/LMS96266/"

    def formula_2018_11_26(person, period, parameters):
        return _payable_supplement(
            person,
            period,
            _weekly_before_abatement_2018(person, period, parameters),
        )

    # Clause 6A, for the groups in Schedule 1, clause 94.
    def formula_2022_11_26(person, period, parameters):
        return _payable_supplement(
            person,
            period,
            _weekly_before_abatement_2022(person, period, parameters),
        )

    # Clause 6A and the homeowner thresholds, for every supplement.
    def formula_2027_04_01(person, period, parameters):
        return _payable_supplement(
            person,
            period,
            _weekly_before_abatement_2027(person, period, parameters),
        )

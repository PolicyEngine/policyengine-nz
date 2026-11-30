from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import (
    NZD,
    WEEKS_IN_YEAR,
    YEAR,
    Person,
    Variable,
    max_,
    min_,
    np,
    select,
    where,
)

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


class accommodation_supplement_is_community_spouse(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Applicant is a community spouse or partner under Schedule 2"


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
        "Count every dependent child. Regulation 15 counts them all for the "
        "cash assets limit. Schedule 4, Part 7, clause 7 excludes children "
        "covered by an orphan's or unsupported child's benefit from cap "
        "selection; record those in accommodation_supplement_excluded_children."
    )


class accommodation_supplement_excluded_children(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Applicant's dependent children covered by an orphan's or unsupported child's benefit"
    documentation = (
        "Included in accommodation_supplement_dependent_children and removed "
        "from it for cap selection only (Schedule 4, Part 7, clause 7)."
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


class accommodation_supplement_is_specified_person(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = False
    label = (
        "Applicant, or their spouse or partner, receives supported living "
        "payment, an equivalent emergency benefit, New Zealand superannuation "
        "or veteran's pension"
    )
    documentation = (
        "Specified person under Schedule 4, Part 7, clause 6B, inserted by the "
        "Social Security (Jobseeker Support and Accommodation Supplement) "
        "Amendment Act 2026, section 15: the applicant, or their spouse or "
        "partner, receives supported living payment (on the ground of "
        "restricted work capacity or total blindness, or of caring for another "
        "person), an emergency benefit whose section 63(4) equivalent is one of "
        "those supported living payments, New Zealand superannuation, or "
        "veteran's pension. It sets the homeowner entry threshold from 1 April "
        "2027."
    )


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
        "qualifying costs assessed for each member. A missing (NaN) amount "
        "counts as no costs."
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
        "Weekly amount on 1 January of the period. The default of -1 means not "
        "assessed and gives a supplement of 0, as does a missing (NaN) amount."
    )


def _annual_amount_before_abatement(person, period, parameters, homeowner_share):
    p = parameters(period).gov.msd.accommodation_supplement
    area = person("accommodation_supplement_area", period)
    valid_area = (area >= 1) & (area <= 4)
    area_key = np.array(["", "area_1", "area_2", "area_3", "area_4"])[
        where(valid_area, area, 1)
    ]

    partnered = person("accommodation_supplement_is_partnered", period)
    community_spouse = person("accommodation_supplement_is_community_spouse", period)
    partnered_for_rate = partnered & ~community_spouse
    children = person("accommodation_supplement_dependent_children", period)
    excluded = person("accommodation_supplement_excluded_children", period)
    included_children = max_(children - excluded, 0)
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
    homeowner = person("accommodation_supplement_is_homeowner", period)
    share = where(
        homeowner,
        homeowner_share,
        thresholds.rent_or_board_base_rate_share,
    )
    base_rate = person("accommodation_supplement_weekly_base_rate", period)
    costs = person("accommodation_supplement_weekly_costs", period)
    # fmax takes 0 where the costs are missing (NaN).
    gross = thresholds.subsidy_rate * np.fmax(0, costs - share * base_rate)
    weekly_rate = where(valid_area & (base_rate >= 0), min_(gross, cap), 0)
    return weekly_rate * WEEKS_IN_YEAR


class accommodation_supplement_before_abatement(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    unit = NZD
    label = "Annualised Accommodation Supplement before income abatement and rounding"
    documentation = (
        "52 times the weekly rate on 1 January of the period, before abatement "
        "under regulation 18 and rounding under regulation 19. A rate that "
        "changes within the tax year does not change this amount: from 2 March "
        "2026, Schedule 1, clauses 104 and 105 apply the new cost rules to some "
        "grants, and the weeks from 2 to 31 March 2026 at the new rate are "
        "outside period 2026. It is 0 for an area outside 1 to 4 or an "
        "unassessed (-1) base rate. The formula starts with the 2023-24 tax "
        "year. The 2027 homeowner thresholds hold for every supplement from "
        "2027-28 (Schedule 1, clause 132)."
    )
    reference = [
        "https://www.legislation.govt.nz/act/public/2018/32/en/2023-04-01/sections/LMS118453/",
        "https://www.legislation.govt.nz/act/public/2026/54/en/latest/sections/LMS1607698/",
    ]

    def formula_2023_04_01(person, period, parameters):
        thresholds = parameters(
            period
        ).gov.msd.accommodation_supplement.income_test.thresholds
        return _annual_amount_before_abatement(
            person, period, parameters, thresholds.homeowner_base_rate_share
        )

    def formula_2027_04_01(person, period, parameters):
        thresholds = parameters(
            period
        ).gov.msd.accommodation_supplement.income_test.thresholds
        specified = person("accommodation_supplement_is_specified_person", period)
        homeowner_share = where(
            specified,
            thresholds.specified_person_homeowner_base_rate_share,
            thresholds.homeowner_base_rate_share,
        )
        return _annual_amount_before_abatement(
            person, period, parameters, homeowner_share
        )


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
        "does a missing (NaN) amount."
    )


class accommodation_supplement_meets_cash_assets_test(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Applicant meets the Accommodation Supplement cash assets requirement"
    documentation = (
        "Regulation 15(1) reads the same from 1 April 2022, so the test applies "
        "from the 2022-23 tax year."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/2022-04-01/sections/LMS96256/"

    def formula_2022_04_01(person, period, parameters):
        thresholds = parameters(
            period
        ).gov.msd.accommodation_supplement.income_test.thresholds
        partnered = person("accommodation_supplement_is_partnered", period)
        children = person("accommodation_supplement_dependent_children", period)
        limit = where(
            partnered | (children > 0),
            thresholds.cash_assets_limit_couple,
            thresholds.cash_assets_limit_single,
        )
        assets = person("accommodation_supplement_cash_assets", period)
        return (assets >= 0) & (assets <= limit)

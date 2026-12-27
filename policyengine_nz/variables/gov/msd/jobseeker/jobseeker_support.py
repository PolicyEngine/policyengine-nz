"""Jobseeker Support payment calculation."""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    has_explicit_input,
)
from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
    independent_from_16,
    partnered_with_youth_grant,
    youth_payment_grant_mask,
)
from policyengine_nz.working_for_families import (
    entity_values,
    orphans_or_unsupported_child_paid,
)

# The youngest age in section 25(4). A grant to a person below this age, such as
# one whose age is unset and reads as 0, pays nothing.
MINIMUM_AGE = 16


def _children_under(person, period, age_limit):
    """Count the child-role members of each person's benefit unit under an age,
    excluding a financially independent person of 16 or 17 (Social Security Act
    2018 Schedule 2) and children paid Orphan's Benefit or Unsupported Child's
    Benefit (Schedule 4 Part 1 clause 7)."""
    ob_ucb_paid = orphans_or_unsupported_child_paid(person, period)
    return person.benefit_unit.sum(
        (entity_values(person, "age", period) < age_limit)
        & ~ob_ucb_paid
        & ~independent_from_16(person, period),
        role=BenefitUnit.CHILD,
    )


class receiving_jobseeker_support(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving Jobseeker Support"
    documentation = (
        "Whether MSD granted the person Jobseeker Support in their own right, under "
        "section 20 or on the ground of hardship under section 25. Full-time work can "
        "end payment even with a grant. The model tests no other entitlement "
        "conditions and pays nothing on a grant to a person aged under "
        "16 (the youngest age in section 25(4)). An unset age reads as 0. The "
        "partner's share of a clause 1(j) couple rate does not depend on the "
        "partner's age."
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
        "rate even when has_partner is set. With has_partner it states that clause "
        "6 applies. Clause 6 treats the person as single only for clauses 1(e), "
        "1(f) and 4, so the model then skips clause 1(a), even for a person under "
        "20 living with a parent."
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
        "a single beneficiary under 20 (one without has_partner), it selects the "
        "clause 1(a) rate, with or without a dependent child under 14: clause 1(a) "
        "sets no child condition, and clause 1(f) covers only 'any other' single "
        "beneficiary with dependent children. Clause 1(e) covers 'any single "
        "beneficiary' whose youngest dependent child is at least 14, so the model "
        "applies it before clause 1(a). The model "
        "treats clause 1(a)(ii), a benefit that commenced on or after 1 July 1998, "
        "as met: anyone under 20 on or after 1 April 2022 was born after that date."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"


class JobseekerDependentChildStatus(Enum):
    AUTOMATIC = "Set by the members in the child role of the benefit unit"
    NONE = "No dependent child"
    YOUNGEST_UNDER_14 = "Youngest dependent child aged under 14"
    YOUNGEST_14_OR_OVER = "Youngest dependent child aged 14 or over"


class jobseeker_dependent_child_status(Variable):
    value_type = Enum
    possible_values = JobseekerDependentChildStatus
    default_value = JobseekerDependentChildStatus.AUTOMATIC
    entity = Person
    definition_period = YEAR
    label = "Dependent child status for Jobseeker Support"
    documentation = (
        "Whether the beneficiary or their partner has a dependent child, as "
        "Schedule 2 defines it and Schedule 4 Part 1 clause 7 narrows it, and "
        "whether the youngest is at least 14 (clause 1(e)). AUTOMATIC, the default, "
        "counts the members in the child role of an adult's benefit unit aged under "
        "18, treating unset age as 0. It excludes children for whom the model "
        "pays Orphan's Benefit or Unsupported Child's Benefit, and a 16- or "
        "17-year-old who is financially independent: marked "
        "is_financially_independent, or with an own Youth Payment or Young "
        "Parent Payment above $0 that covers more than half of the year's days "
        "at those ages. Override it for other exceptions. "
        "A value set for one person classifies that person only. "
        "For a couple, a dependent child of either partner counts, so either "
        "partner's value can change what both receive."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"


class jobseeker_has_dependent_child(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Beneficiary or partner has a dependent child for Jobseeker Support"
    documentation = "Set jobseeker_dependent_child_status to change this result."
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"

    def formula(person, period, parameters):
        children = _children_under(person, period, 18)
        status = entity_values(person, "jobseeker_dependent_child_status", period)
        return where(
            status == JobseekerDependentChildStatus.AUTOMATIC,
            person.has_role(BenefitUnit.ADULT) & (children > 0),
            status != JobseekerDependentChildStatus.NONE,
        )


class jobseeker_youngest_child_14_or_over(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Youngest dependent child is at least 14 for Jobseeker Support"
    documentation = "Set jobseeker_dependent_child_status to change this result."
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"

    def formula(person, period, parameters):
        under_14 = _children_under(person, period, 14)
        status = entity_values(person, "jobseeker_dependent_child_status", period)
        return where(
            status == JobseekerDependentChildStatus.AUTOMATIC,
            np.asarray(
                entity_values(person, "jobseeker_has_dependent_child", period),
                dtype=bool,
            )
            & (under_14 == 0),
            status == JobseekerDependentChildStatus.YOUNGEST_14_OR_OVER,
        )


class jobseeker_partner_has_main_benefit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner has a main benefit in their own right"
    documentation = (
        "Whether the person's partner has a main benefit in their own right "
        "(Schedule 4 Part 1 clause 1(g)). Set it for a partner outside the benefit "
        "unit or on a benefit the model does not compute. A partner linked in the "
        "same benefit unit who receives Jobseeker Support, Supported Living "
        "Payment, Youth Payment or Young Parent Payment counts without it, and a "
        "linked partner who receives NZ "
        "Superannuation counts under clause 1(h) "
        "whatever this input says, since section 18 bars both in their own right. "
        "A linked partner set to receive both counts under clause 1(g). "
        "Where no linked partner's award decides, this input takes precedence over "
        "jobseeker_partner_has_super_or_veterans_pension. When full-time work ends "
        "this person's grant, this input keeps the In-Work Tax Credit and the "
        "Minimum Family Tax Credit blocked (Income Tax Act 2007 sections MD 8(a) "
        "and MC 6(b)). Leave it unset for a linked partner whose benefit is "
        "Jobseeker Support, because full-time work can end that grant too."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"


class jobseeker_partner_has_super_or_veterans_pension(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner has NZ Superannuation or a veteran's pension in their own right"
    documentation = (
        "Whether the person's partner has NZ Superannuation or a veteran's pension "
        "in their own right (Schedule 4 Part 1 clause 1(h)). Set it for a partner "
        "outside the benefit unit or on a veteran's pension. A partner linked in "
        "the same benefit unit who receives NZ Superannuation (receiving_nz_super "
        "at or above its age threshold) counts without it, whatever the amount. A "
        "linked partner who receives Jobseeker Support counts under clause 1(g), "
        "whatever this input says and even if receiving_nz_super is also set."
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
    quantity_type = QuantityType.STOCK
    label = "Weekly income for the Jobseeker Support income tests"
    documentation = (
        "A weekly amount, although the period is a year: the total weekly income of "
        "the beneficiary and any partner, as Income Tests 1, 3 and 4 in Schedule 2 "
        "count it, after any clause 5 childcare disregard. It is a stock, so a "
        "month reads the same weekly amount. The formula drops cents before the "
        "income test, as Work and Income's worked example does. The model does not "
        "compute it, and it defaults to 0, so the formula deducts nothing under the "
        "income tests unless a caller sets it. A NaN amount, which only a "
        "calculation can supply since Core refuses NaN in a numeric input, gives "
        "no payment."
    )
    unit = NZD
    reference = [
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6784552.html",
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6784556.html",
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6784558.html",
    ]


class jobseeker_partner_ineligible(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner is in a Schedule 4 Part 1 clause 3 period of non-entitlement"
    documentation = (
        "Whether the beneficiary's partner is in a period of non-entitlement "
        "or ineligibility under sections 225 to 229 (voluntary unemployment "
        "or misconduct), sections 234 to 238 (sanctions), or because of a "
        "strike under clause 3(c) and section 26(b). Checked before clause "
        "1(j) so couples do not take both clause 3 and the sections 245-247 "
        "split; ignored if the partner has their own benefit or NZ Super."
    )
    reference = [
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/",
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6783160/",
    ]


class jobseeker_partner_ineligible_weeks(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = float(WEEKS_IN_YEAR)
    label = "Weeks in the year the partner is ineligible under clause 3"
    documentation = (
        "Number of weeks (0 to 52) in the period during which the partner's "
        "Schedule 4 Part 1 clause 3 non-entitlement period applies (for "
        "example, 13 weeks for a section 225 voluntary-unemployment bar "
        "under section 227(1)(c), or 52 weeks for a full-year strike). "
        "Clause 3 applies for these weeks (paid wholly to the beneficiary "
        "under Income Test 4), and the ordinary clause 1 rate applies for "
        "the remaining weeks of the year. Defaults to 52 when "
        "jobseeker_partner_ineligible is true."
    )
    reference = [
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/",
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6783597/",
    ]


class jobseeker_housekeeper_increase_weekly(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Assessed weekly housekeeper increase (before clause 2 cap)"
    documentation = (
        "Weekly housekeeper increase assessed by MSD for the beneficiary "
        "under Schedule 4 Part 1 clause 2. The Act and Regulations name no "
        "qualifying cases for a new increase; Schedule 1 clauses 4 and "
        "5(5)-(6) save increases already in place under the Social Security "
        "Act 1964 at the 26 November 2018 changeover (at most $179.44 a week "
        "at changeover), and clause 2 may be repealed if the Regulatory "
        "Systems (Social Security) Amendment Bill (No 2) passes."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"
    unit = NZD


class jobseeker_weekly_housekeeper_increase(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Capped weekly housekeeper increase (clause 2)"
    documentation = (
        "Weekly housekeeper increase capped at the Schedule 4 Part 1 clause 2 "
        "maximum (floored at zero). Open statutory point: the Act does not "
        "settle whether Income Test 1, 3 or 4 reduces a clause 2 increase; "
        "the model adds this capped increase to the beneficiary's applicable "
        "weekly rate before applying the income test."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        age = entity_values(person, "age", period)
        receiving = np.asarray(
            entity_values(person, "receiving_jobseeker_support", period), dtype=bool
        ) & (age >= MINIMUM_AGE)
        raw = np.asarray(
            entity_values(person, "jobseeker_housekeeper_increase_weekly", period),
            dtype=np.float64,
        )
        max_increase = float(
            parameters(
                period
            ).gov.msd.jobseeker.payment_rates.supplements.housekeeper_increase_maximum
        )
        with np.errstate(invalid="ignore"):
            capped = np.minimum(np.fmax(0.0, raw), max_increase)
        return where(receiving, capped, 0.0)


class jobseeker_weekly_work_hours(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1
    label = "Average weekly hours in the longest job or business"
    documentation = (
        "Negative values use work_hours_per_week (default 0). We read Schedule 2 "
        "as testing one contract at a time, so enter the longest job rather than "
        "adding two jobs under 30 hours. Enter 30 if an agreement calls the work "
        "full-time. Enter 0 for earnings lost through illness or injury, or for "
        "temporary full-time work that section 21(3) allowed. Until 30 June 2025 it "
        "covered grants at the clause 1(c), (e) or (f) rate, and since then it "
        "covers only some grants that began before 1 July 2025 (Schedule 1 clause "
        "102(3)). The hours count for every week of the year, so the model can't end "
        "a grant partway through a year. Give the hours for each year: they do not "
        "carry over to later years, although the grant does."
    )
    reference = [
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6784375/",
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6783146/",
    ]


def _full_time(person, period, msd):
    # Core otherwise carries an earlier year's hours forward.
    def current_hours(name, default):
        if has_explicit_input(person, name, period):
            return entity_values(person, name, period)
        return np.full(person.count, default)

    hours = current_hours("jobseeker_weekly_work_hours", -1)
    fallback = current_hours("work_hours_per_week", 0)
    return np.where(hours < 0, fallback, hours) >= msd.jobseeker.full_time_hours


class jobseeker_support_ended_by_full_time_work(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Full-time work ends Jobseeker Support for the whole year"
    documentation = (
        "Whether hours rule out every week of a grant, regardless of income. It "
        "reads the grant and the hours, not an amount supplied for "
        "jobseeker_support."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6783146/"

    def formula_2022_04_01(person, period, parameters):
        return jobseeker_support.formula_2022_04_01(
            person, period, parameters, hours_only=True
        )


class jobseeker_support(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Jobseeker Support"
    documentation = (
        "52 times the weekly Jobseeker Support MSD pays the person, at the rates in "
        "force on the period's start date. A bare year N starts on 1 January N and "
        "stands for the tax year ending on 31 March N, so it reads the rates from 1 "
        "April N - 1. The amount is net cash. The model assumes MSD pays the "
        "income tax on each instalment to Inland Revenue on top of it, as "
        "section 350(2) allows, and that tax counts as the person's income "
        "(section 351). jobseeker_support_tax models that tax. Under "
        "regulation 191(2) of "
        "the Social Security Regulations 2018, MSD pays a "
        "clause 1(j) couple rate half to the beneficiary and half to the partner: "
        "in a benefit unit of two partners in one household each gets half, and a "
        "beneficiary whose partner is not linked gets half. Each share counts as "
        "that person's income (regulation 191(4)). The model pays a clause 1(g) "
        "or 1(h) rate wholly to its recipient, so a partner on NZ Superannuation "
        "gets no Jobseeker Support. From April 2022, full-time work by the "
        "grantee stops payment for a single person (including clause 6) and "
        "during clause 3 weeks. Otherwise the couple keeps both shares if the "
        "partner can take over, including when both have grants. A partner in "
        "full-time work or on a different main benefit or pension cannot take "
        "over. An unlinked partner's hours are unknown, so payment continues "
        "unless another benefit or pension is specified. The model omits other "
        "entitlement tests, the half rates "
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
        receiving_jobseeker = np.asarray(
            entity_values(person, "receiving_jobseeker_support", period), dtype=bool
        )
        age = entity_values(person, "age", period)
        has_partner = np.asarray(
            entity_values(person, "has_partner", period), dtype=bool
        )
        is_sole_parent = np.asarray(
            entity_values(person, "is_sole_parent", period), dtype=bool
        )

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

    def formula_2022_04_01(person, period, parameters, *, hours_only=False):
        age = entity_values(person, "age", period)
        has_grant = np.asarray(
            entity_values(person, "receiving_jobseeker_support", period), dtype=bool
        )
        receiving = has_grant & (age >= MINIMUM_AGE)
        sole_parent = np.asarray(
            entity_values(person, "is_sole_parent", period), dtype=bool
        )
        receiving_youth = youth_payment_grant_mask(person, period, parameters)
        has_partner = partnered_with_youth_grant(person, period, receiving_youth)
        partnered = has_partner & ~sole_parent

        # Link partners only in a benefit unit of exactly two adults, both
        # partnered and in one household. Sums over a role keep a place for a
        # benefit unit without members.
        unit = person.benefit_unit
        adult = person.has_role(BenefitUnit.ADULT)
        household = person.household.members_entity_id

        def partner_sum(values):
            return unit.sum(values, role=BenefitUnit.ADULT) - values

        with_partner = (
            adult
            & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
            & (unit.sum(partnered, role=BenefitUnit.ADULT) == 2)
            & (partner_sum(household) == household)
        )

        own_child = np.asarray(
            entity_values(person, "jobseeker_has_dependent_child", period), dtype=bool
        )
        # A linked partner who holds Sole Parent Support (via grant or direct
        # payment) may also have is_sole_parent=True; recognize the partner
        # link in a two-adult partnered benefit unit so the Jobseeker partner
        # takes clause 1(g) and includes the partner's dependent children.
        msd = parameters(period).gov.msd
        super_age = msd.superannuation.payment_rates.eligibility.age_threshold
        sps_min_age = msd.sole_parent_support.payment_rates.eligibility.minimum_age
        receiving_super = np.asarray(
            entity_values(person, "receiving_nz_super", period), dtype=bool
        ) & (age >= super_age)
        direct_sps = (
            np.asarray(
                entity_values(person, "sole_parent_support", period),
                dtype=np.float64,
            )
            > 0.0
            if has_explicit_input(person, "sole_parent_support", period)
            else np.zeros(person.count, dtype=bool)
        )
        receiving_sps = (
            np.asarray(
                entity_values(person, "receiving_sole_parent_support", period),
                dtype=bool,
            )
            & (age >= sps_min_age)
        ) | direct_sps
        with_sps_partner = (
            adult
            & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
            & has_partner
            & (partner_sum(has_partner) > 0)
            & (partner_sum(receiving_sps) > 0)
            & (partner_sum(household) == household)
        )
        has_child = (
            sole_parent
            | own_child
            | ((with_partner | with_sps_partner) & (partner_sum(own_child) > 0))
            | (with_sps_partner & (partner_sum(sole_parent) > 0))
        )

        from policyengine_nz.variables.gov.msd.supported_living_payment.supported_living_payment import (
            slp_eligible_grant_mask,
        )

        receiving_slp = slp_eligible_grant_mask(person, period, parameters)
        # A partner's own grant is a fact about the award, whatever the amount.
        # Keep partner_jobseeker to Jobseeker Support: only a partner without
        # another benefit can take over a grant that full-time work ends.
        partner_jobseeker = with_partner & (partner_sum(receiving) > 0)
        partner_slp = with_partner & (partner_sum(receiving_slp.astype(int)) > 0)
        partner_youth = with_partner & (partner_sum(receiving_youth.astype(int)) > 0)
        linked_benefit = (
            partner_jobseeker | with_sps_partner | partner_slp | partner_youth
        )
        linked_super = with_partner & (partner_sum(receiving_super) > 0)
        # A linked partner's award decides before either input. Section 18 bars a
        # main benefit together with NZ Superannuation or a veteran's pension.
        partner_on_benefit = linked_benefit | (
            np.asarray(
                entity_values(person, "jobseeker_partner_has_main_benefit", period),
                dtype=bool,
            )
            & ~linked_super
        )
        partner_on_super = linked_super | np.asarray(
            entity_values(
                person, "jobseeker_partner_has_super_or_veterans_pension", period
            ),
            dtype=bool,
        )
        own_benefit_couple = partnered & (partner_on_benefit | partner_on_super)

        # With two grants, one remaining grant pays the same two halves.
        # Keep the existing split without moving a grant between partners.
        full_time = _full_time(person, period, msd)
        other_benefit = own_benefit_couple & ~partner_jobseeker
        partner_full_time = with_partner & (partner_sum(full_time) > 0)
        ineligible = np.asarray(
            entity_values(person, "jobseeker_partner_ineligible", period), dtype=bool
        )
        cl3_active = partnered & ineligible & ~own_benefit_couple
        raw_cl3_weeks = np.asarray(
            entity_values(person, "jobseeker_partner_ineligible_weeks", period),
            dtype=np.float64,
        )
        ended = (
            has_grant
            & full_time
            & (
                ~partnered
                | other_benefit
                | partner_full_time
                | (cl3_active & (raw_cl3_weeks == WEEKS_IN_YEAR))
            )
        )
        if hours_only:
            return ended
        receiving &= ~ended

        # Each condition below applies where none above it does. Clause 1(e)
        # covers any single beneficiary whose youngest dependent child is at
        # least 14, clause 1(a) sets no child condition, and clause 1(f) covers
        # any other single beneficiary with dependent children. Clause 6 treats a
        # person with a partner as single for clauses 1(e) and 1(f) only.
        rates = msd.jobseeker.payment_rates.rates
        tests = msd.jobseeker.income_test
        # The income tests count whole dollars.
        raw_income = np.asarray(unit("jobseeker_weekly_assessable_income", period))
        if raw_income.shape == (person.count, 1):
            raw_income = raw_income[:, 0]
        with np.errstate(invalid="ignore"):
            income = np.floor(raw_income)
        test_1 = tests.income_test_1.calc(income)
        test_3 = tests.income_test_3.calc(income)
        test_4 = tests.income_test_4.calc(income)

        housekeeper = np.asarray(
            entity_values(person, "jobseeker_weekly_housekeeper_increase", period),
            dtype=np.float64,
        )

        # Schedule 4 Part 1 clause 3: partner in a period of non-entitlement
        # (ss 225-229, ss 234-238, or strike under cl 3(c) / s 26(b)). Runs
        # before clause 1(j) only when the partner has no own benefit/super,
        # chooses cl 3(ii) on the claimant's own dependent children, applies
        # Income Test 4, and pays wholly to the beneficiary for those weeks.
        with np.errstate(invalid="ignore"):
            invalid_weeks = cl3_active & (
                ~np.isfinite(raw_cl3_weeks)
                | (raw_cl3_weeks < 0.0)
                | (raw_cl3_weeks > float(WEEKS_IN_YEAR))
            )
        if np.any(invalid_weeks):
            raise ValueError(
                "jobseeker_partner_ineligible_weeks must be a finite number "
                f"between 0 and {WEEKS_IN_YEAR}."
            )
        cl3_weeks = np.where(cl3_active, raw_cl3_weeks, 0.0)
        other_weeks = float(WEEKS_IN_YEAR) - cl3_weeks
        cl3_rate = where(
            own_child,
            rates.partner_ineligible_with_children,
            rates.partner_ineligible,
        )
        cl3_weekly_grant = where(
            receiving & cl3_active & ~full_time,
            np.fmax(0, cl3_rate + housekeeper - test_4),
            0,
        )

        clauses = [
            # 1(g) and 1(h)
            (
                partnered & partner_on_benefit,
                where(
                    has_child, rates.partnered_with_children, rates.couple_one_eligible
                ),
                test_4,
            ),
            (
                partnered & partner_on_super,
                where(
                    has_child,
                    rates.partner_on_super_with_children,
                    rates.partner_on_super,
                ),
                test_4,
            ),
            # 1(j)
            (
                partnered,
                where(
                    has_child, rates.couple_with_children, rates.couple_both_eligible
                ),
                test_3,
            ),
            # 1(e)
            (
                has_child
                & np.asarray(
                    entity_values(
                        person, "jobseeker_youngest_child_14_or_over", period
                    ),
                    dtype=bool,
                ),
                rates.single_youngest_child_14_or_over,
                test_1,
            ),
            # 1(a)
            (
                (age < 20)
                & np.asarray(
                    entity_values(person, "jobseeker_lives_with_parent", period),
                    dtype=bool,
                )
                & ~has_partner,
                rates.single_under_20_living_with_parent,
                test_3,
            ),
            # 1(f), which shares no one with 1(b) to 1(d)
            (has_child, rates.sole_parent, test_1),
            # 1(b)
            (age < 25, rates.single_18_24, test_3),
            # 1(c)
            (
                np.asarray(
                    entity_values(person, "jobseeker_2013_transfer", period), dtype=bool
                ),
                rates.single_2013_transfer,
                test_1,
            ),
        ]
        conditions = [condition for condition, _, _ in clauses]
        # The rest fall under 1(d).
        weekly_rate = select(
            conditions, [rate for _, rate, _ in clauses], default=rates.single_25_plus
        )
        reduction = select(conditions, [test for _, _, test in clauses], default=test_3)
        # fmax pays nothing where the income is NaN.
        grant = where(receiving, np.fmax(0, weekly_rate + housekeeper - reduction), 0)

        # Under regulation 191(2), MSD pays a clause 1(j) couple rate half to the
        # beneficiary and half to the partner. The model pays a clause 1(g), 1(h),
        # or clause 3 rate wholly to its recipient.
        partner_share_annual = where(
            partnered & ~own_benefit_couple, (grant / 2) * other_weeks, 0
        )
        from_partner_annual = where(with_partner, partner_sum(partner_share_annual), 0)
        cl1_annual = grant * other_weeks - partner_share_annual + from_partner_annual
        return cl3_weekly_grant * cl3_weeks + cl1_annual

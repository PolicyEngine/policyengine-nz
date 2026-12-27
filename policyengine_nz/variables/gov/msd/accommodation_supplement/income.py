"""Accommodation Supplement weekly income and regulation 18 reduction."""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import (
    ETERNITY,
    NZD,
    WEEKS_IN_YEAR,
    YEAR,
    BenefitUnit,
    Person,
    Variable,
    max_,
    np,
    where,
)
from policyengine_nz.working_for_families import entity_values


def calculation_amount(values):
    """Recover cent amounts from core's float32 storage without losing fractions."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        amounts = values.astype(float)
        cents = np.round(amounts, 2)
        matched = cents.astype(values.dtype) == values
    return where(matched, cents, amounts)


def dependent_child_age_and_status(person, period):
    """Schedule 2, before the separate exclusions for care payments."""
    from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
        independent_from_16,
    )

    return (entity_values(person, "age", period) < 18) & ~independent_from_16(
        person, period
    )


def total_dependent_children(person, period):
    """Count dependent children from explicit inputs or linked under-18 child roles."""
    linked = where(
        person.has_role(BenefitUnit.ADULT),
        person.benefit_unit.sum(
            dependent_child_age_and_status(person, period), role=BenefitUnit.CHILD
        ),
        0,
    )
    return max_(
        entity_values(person, "accommodation_supplement_dependent_children", period),
        linked,
    )


def _partner_sps_sole_parent(person, period):
    """Whether a linked partnered adult receives Sole Parent Support as a sole parent."""
    from policyengine_core.errors import ParameterNotFoundError
    from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
        partnered_with_youth_grant,
        youth_payment_grant_mask,
    )

    try:
        sps_min_age = person.simulation.tax_benefit_system.parameters(
            period
        ).gov.msd.sole_parent_support.payment_rates.eligibility.minimum_age
    except ParameterNotFoundError:
        sps_min_age = 20
    age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
    direct_sps = (
        np.asarray(
            entity_values(person, "sole_parent_support", period), dtype=np.float64
        )
        > 0.0
        if has_explicit_input(person, "sole_parent_support", period)
        else np.zeros(person.count, dtype=bool)
    )
    receiving_sps = (
        np.asarray(
            entity_values(person, "receiving_sole_parent_support", period), dtype=bool
        )
        & (age >= sps_min_age)
    ) | direct_sps
    sps_sole_parent = receiving_sps & np.asarray(
        entity_values(person, "is_sole_parent", period), dtype=bool
    )
    if not np.any(sps_sole_parent):
        return sps_sole_parent
    # The same couple as accommodation_supplement_is_partnered takes by default.
    # A supplement-only override doesn't establish a link to a partner on Sole
    # Parent Support.
    parameters = person.simulation.tax_benefit_system.parameters
    youth = youth_payment_grant_mask(person, period, parameters)
    has_partner = partnered_with_youth_grant(person, period, youth)
    partnered_pair = has_partner & (partner_value(person, has_partner.astype(int)) > 0)
    return partnered_pair & (partner_value(person, sps_sole_parent.astype(int)) > 0)


def schedule_4_child_counts(person, period, partnered_beneficiary=None):
    """Return included and excluded children for Schedule 4 rates and caps."""
    total = total_dependent_children(person, period)
    excluded = entity_values(
        person, "accommodation_supplement_excluded_children", period
    )
    fallback = (
        entity_values(person, "is_sole_parent", period)
        | entity_values(person, "jobseeker_has_dependent_child", period)
        | _partner_sps_sole_parent(person, period)
    ).astype(int)
    if partnered_beneficiary is not None and partnered_beneficiary.any():
        # For regulation 17(2)(d), both rates cover the same children. A
        # clause 7 exclusion reported by either adult counts only once.
        both = partnered_beneficiary & (
            partner_value(person, partnered_beneficiary.astype(int)) > 0
        )

        def couple_count(count):
            return where(both, max_(count, partner_value(person, count)), count)

        total = couple_count(total)
        excluded = couple_count(excluded)
        fallback = couple_count(fallback)
    included = where((total > 0) | (excluded > 0), max_(total - excluded, 0), fallback)
    return included, excluded


def schedule_4_included_children(person, period):
    """Count non-excluded dependent children for Schedule 4 rates and caps."""
    return schedule_4_child_counts(person, period)[0]


def has_asset_dependent_child(person, period):
    """Return whether a child raises the asset limit or deeming threshold."""
    return (
        (total_dependent_children(person, period) > 0)
        | entity_values(person, "is_sole_parent", period)
        | entity_values(person, "jobseeker_has_dependent_child", period)
        | _partner_sps_sole_parent(person, period)
    )


def regulation_community_spouse(person, period, parameters):
    thresholds = parameters(
        period
    ).gov.msd.accommodation_supplement.income_test.thresholds
    return thresholds.community_spouse_rules & entity_values(
        person, "accommodation_supplement_is_community_spouse", period
    )


def partner_value(person, values):
    """Find the other adult in an explicit unit or a shared household."""
    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)

    def partner_sum(amounts):
        return unit.sum(amounts, role=BenefitUnit.ADULT) - amounts

    # As for Winter Energy Payment, Core's default unit can span unrelated
    # households. An explicit unit can link partners who live apart.
    explicit = entity_values(person, "benefit_unit_is_explicit", ETERNITY)
    linked = adult & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
    if not explicit.all():
        household = person.household.members_entity_id
        linked &= explicit | (partner_sum(household) == household)
    return where(linked, partner_sum(values), 0)


def has_explicit_input(person, variable_name: str, period) -> bool:
    """Return whether `variable_name` has a branch-visible user input at `period`."""
    holder = person.simulation.get_holder(variable_name)
    branch = person.simulation.branch_name
    store_history = getattr(person.simulation, "_store_history", None)
    if store_history is not None:
        from policyengine_core.data_storage.store_history import (
            next_sequence_number,
        )

        store_history.record_store(variable_name, period, next_sequence_number())
    return period in holder.get_input_periods(branch)


def entered_amounts(person, name, period):
    """Return for whom an amount of ``name`` was entered, and the amounts.

    An amount entered for everybody is in ``name`` itself. The system moves one
    entered for some people to ``<name>_partial_override``, so that the formula
    of ``name`` still works out the others.
    """
    if has_explicit_input(person, name, period):
        entered = np.ones(person.count, dtype=bool)
        return entered, calculation_amount(entity_values(person, name, period))
    return partly_entered_amounts(person, name, period)


def partly_entered_amounts(person, name, period):
    """Return the same for the formula of ``name``, which runs only when the
    amount wasn't entered for everybody."""
    if has_explicit_input(person, f"{name}_has_partial_override", period):
        entered = entity_values(person, f"{name}_has_partial_override", period)
        amounts = entity_values(person, f"{name}_partial_override", period)
        return entered, where(entered, calculation_amount(amounts), 0.0)
    return np.zeros(person.count, dtype=bool), np.zeros(person.count)


def _calculated_person_weekly_income(person, period):
    assessed = entity_values(
        person, "accommodation_supplement_assessed_weekly_income", period
    )
    annual = (
        calculation_amount(entity_values(person, "employment_income", period))
        + calculation_amount(entity_values(person, "self_employment_income", period))
        + calculation_amount(entity_values(person, "investment_income", period))
    )
    return where(
        assessed >= 0,
        calculation_amount(assessed),
        annual / WEEKS_IN_YEAR,
    )


def stored_or_calculated_amount(person, name, period, calculated):
    """Respect explicit inputs and recover full precision for derived amounts."""
    stored = entity_values(person, name, period)
    if has_explicit_input(person, name, period):
        return calculation_amount(stored)
    return where(
        calculated.astype(stored.dtype) == stored,
        calculated,
        calculation_amount(stored),
    )


def relevant_weekly_income(person, period, includes_partner):
    own = stored_or_calculated_amount(
        person,
        "accommodation_supplement_weekly_assessable_income",
        period,
        _calculated_person_weekly_income(person, period),
    )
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
    age = entity_values(person, "age", period)
    super_age = parameters(
        period
    ).gov.msd.superannuation.payment_rates.eligibility.age_threshold
    jobseeker = entity_values(person, "receiving_jobseeker_support", period) & (
        age >= 16
    )
    sps_min_age = parameters(
        period
    ).gov.msd.sole_parent_support.payment_rates.eligibility.minimum_age
    direct_sps = (
        np.asarray(
            entity_values(person, "sole_parent_support", period), dtype=np.float64
        )
        > 0.0
        if has_explicit_input(person, "sole_parent_support", period)
        else np.zeros(person.count, dtype=bool)
    )
    sps = (
        entity_values(person, "receiving_sole_parent_support", period)
        & (age >= sps_min_age)
    ) | direct_sps
    from policyengine_nz.variables.gov.msd.supported_living_payment.supported_living_payment import (
        slp_eligible_grant_mask,
    )
    from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
        youth_payment_grant_mask,
    )

    youth = youth_payment_grant_mask(person, period, parameters)
    slp = slp_eligible_grant_mask(person, period, parameters)
    super_or_pension = (
        entity_values(person, "receiving_nz_super", period) & (age >= super_age)
    ) | entity_values(person, "receiving_veterans_pension", period)
    linked_main = partner_value(person, (jobseeker | sps | slp | youth).astype(int)) > 0
    linked_super = partner_value(person, super_or_pension.astype(int)) > 0
    partner_main = linked_main | (
        entity_values(person, "jobseeker_partner_has_main_benefit", period)
        & ~linked_super
    )
    partner_super = linked_super | entity_values(
        person, "jobseeker_partner_has_super_or_veterans_pension", period
    )
    return partner_main, partner_super


class accommodation_supplement_assessed_weekly_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1
    unit = NZD
    label = "Assessed weekly income override for Accommodation Supplement"
    documentation = (
        "Supply for an individual when mixing assessed weekly incomes and "
        "modelled annual incomes in the same simulation, or when income "
        "varies within the year or requires statutory disregards under "
        "Schedule 3 Part 2. Leave at -1 to divide the person's annual "
        "employment, self-employment and investment income by 52."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6784812/"


class accommodation_supplement_weekly_assessable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    unit = NZD
    label = "Person's assessed weekly income for Accommodation Supplement"
    documentation = (
        "Uses accommodation_supplement_assessed_weekly_income when at least "
        "0, and otherwise divides the person's annual employment, "
        "self-employment and investment income by 52 to approximate Schedule "
        "3 Part 2 before tax. Accommodation Supplement uses its own input "
        "because Jobseeker assessable income is already combined and can "
        "reflect a Jobseeker childcare disregard. Supply "
        "accommodation_supplement_assessed_weekly_income (or set this "
        "variable directly for an entire run) when income varies within the "
        "year or includes other income or disregards such as board and "
        "accommodation income under clause 8. Leave out statutory payments "
        "under clause 8(1)(a), including Jobseeker Support, Youth Payment, NZ "
        "Super and veteran's pension. Report the applicant and any partner as the two "
        "adults of a benefit unit. Core stores each numeric input in 32 bits, "
        "preserving whole cents between -$131,072 and $131,072; larger annual "
        "inputs can lose a cent or more before recovery, so supply "
        "accommodation_supplement_assessed_weekly_income when offsetting "
        "annual amounts exceed that range."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6784812/"

    def formula(person, period, parameters):
        return _calculated_person_weekly_income(person, period)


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
        partnered = entity_values(
            person, "accommodation_supplement_is_partnered", period
        )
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
        "18(3)(b) applies Income Test 3 to the sole-parent rates for Schedule 2 "
        "sole parents. Regulation 18(3)(c) retains Income Test 1 for a partnered "
        "person assessed at a sole-parent rate under Schedule 4 Part 1 clause 6. "
        "The formula uses the dated Schedule 4 Part 1 rates available from April "
        "2022. Regulation 18(3) does not name community spouses. We use the "
        "single or sole-parent level under (a) or (b), consistent with the "
        "single base rate in regulation 17(2)(i) and own income in 18(2A). "
        "Reading (c) as retaining the couple rate because they remain partnered "
        "could pay up to $93.25 more per week in 2027 ($52.75 with a child) "
        "before rounding."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/sections/LMS96265/"

    def formula_2022_04_01(person, period, parameters):
        jobseeker = parameters(period).gov.msd.jobseeker
        rates = jobseeker.payment_rates.rates
        sole_parent = entity_values(person, "is_sole_parent", period)
        partnered = entity_values(
            person, "accommodation_supplement_is_partnered", period
        )
        partnered = partnered & ~regulation_community_spouse(person, period, parameters)
        has_children = schedule_4_included_children(person, period) > 0
        clause_6 = partnered & sole_parent & has_children
        youngest_14 = entity_values(
            person, "jobseeker_youngest_child_14_or_over", period
        )
        partner_main, partner_super = partner_jobseeker_awards(
            person, period, parameters
        )
        clause_g, clause_h, clause_j = partnered_jobseeker_rates(rates, has_children)
        sole_parent_rate = where(
            youngest_14, rates.single_youngest_child_14_or_over, rates.sole_parent
        )
        single_rate = where(
            has_children,
            sole_parent_rate,
            rates.single_25_plus,
        )
        couple_rate = where(
            clause_6,
            sole_parent_rate,
            where(partner_main, clause_g, where(partner_super, clause_h, clause_j)),
        )
        maximum_rate = where(partnered, couple_rate, single_rate)

        test_1 = jobseeker.income_test.income_test_1
        test_3 = jobseeker.income_test.income_test_3
        test_4 = jobseeker.income_test.income_test_4
        test_1_band_1 = (test_1.thresholds[2] - test_1.thresholds[1]) * test_1.rates[1]
        test_1_cut_out = where(
            maximum_rate > test_1_band_1,
            test_1.thresholds[2] + (maximum_rate - test_1_band_1) / test_1.rates[2],
            test_1.thresholds[1] + maximum_rate / test_1.rates[1],
        )
        uses_test_4 = partnered & ~clause_6 & (partner_main | partner_super)
        return np.ceil(
            where(
                clause_6,
                test_1_cut_out,
                where(
                    uses_test_4,
                    test_4.thresholds[1] + maximum_rate / test_4.rates[1],
                    test_3.thresholds[1] + maximum_rate / test_3.rates[1],
                ),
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
        partnered = entity_values(
            person, "accommodation_supplement_is_partnered", period
        )
        assets = calculation_amount(
            entity_values(person, "accommodation_supplement_cash_assets", period)
        )
        has_children = has_asset_dependent_child(person, period)
        asset_threshold = where(
            partnered | has_children,
            thresholds.cash_assets_income_threshold_couple,
            thresholds.cash_assets_income_threshold_single,
        )
        deemed = np.floor(
            np.round(
                np.maximum(assets - asset_threshold, 0)
                / thresholds.cash_assets_per_dollar_of_weekly_income,
                9,
            )
        )
        community_spouse = regulation_community_spouse(person, period, parameters)
        income = stored_or_calculated_amount(
            person,
            "accommodation_supplement_relevant_weekly_income",
            period,
            relevant_weekly_income(person, period, partnered & ~community_spouse),
        )
        level = entity_values(
            person, "accommodation_supplement_weekly_income_level", period
        )
        excess = np.floor(np.round(np.maximum(income + deemed - level, 0), 9))
        beneficiary = entity_values(
            person, "accommodation_supplement_is_beneficiary", period
        )
        return where(beneficiary, 0, excess * thresholds.income_reduction_rate)

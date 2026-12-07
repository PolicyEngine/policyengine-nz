"""Supported Living Payment calculation (Social Security Act 2018, ss 34-42, Sch 4 Pt 3)."""

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SCH4_PT3 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118466/"
)
DEPENDENT_CHILD_AGE_LIMIT = 18.0


def _has_recorded_explicit_input(person, name: str, period) -> bool:
    """Check explicit input while recording a store_history dependency for branches."""
    store_history = getattr(person.simulation, "_store_history", None)
    if store_history is not None:
        store_history.record_store(name, period, next_sequence_number())
    return has_explicit_input(person, name, period)


def _period_only_values(person, name: str, period, default):
    """Read an input only if explicitly supplied for `period` (no auto carry-over)."""
    if not _has_recorded_explicit_input(person, name, period):
        return np.full(person.count, default)
    return entity_values(person, name, period)


class SupportedLivingPaymentCategory(Enum):
    RESTRICTED_OR_BLIND = (
        "Health condition, injury, disability, or total blindness (ss 34-39)"
    )
    CARING = "Caring for another person requiring full-time care (ss 40-42)"


class receiving_supported_living_payment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving Supported Living Payment"
    documentation = (
        "Whether MSD granted the person Supported Living Payment under "
        "sections 34-42 of the Social Security Act 2018. Enforces the "
        "statutory minimum age (16 for restricted work capacity or total "
        "blindness under s 34(2)(a); 18 without dependent children or 20 "
        "with dependent children for caring under s 40(1)(c))."
    )
    reference = SSA + "DLM6783174.html"


class supported_living_payment_category(Variable):
    value_type = Enum
    possible_values = SupportedLivingPaymentCategory
    default_value = SupportedLivingPaymentCategory.RESTRICTED_OR_BLIND
    entity = Person
    definition_period = YEAR
    label = "Supported Living Payment entitlement category"
    documentation = (
        "Whether Supported Living Payment is granted on ground of restricted "
        "work capacity / total blindness (ss 34-39, default) or caring for "
        "another person requiring full-time care (ss 40-42)."
    )
    reference = (SSA + "DLM6783174.html", SSA + "DLM6783184.html")


class supported_living_payment_totally_blind(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Totally blind Supported Living Payment beneficiary (s 34, Sch 4 Pt 3)"
    documentation = (
        "Whether a restricted/blind Supported Living Payment beneficiary is "
        "totally blind, disregarding 100% of personal earnings under Schedule "
        "4 Part 3 clause 1 and enabling the clauses 2-4 blind subsidy when "
        "employed."
    )
    reference = SCH4_PT3


class supported_living_payment_partner_in_residential_care(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner in long-term residential care (Sch 4 Pt 3 cl 5)"
    documentation = (
        "Whether a partnered Supported Living Payment beneficiary's partner "
        "is in long-term residential care so Schedule 4 Part 3 clause 5 "
        "halves both the gross weekly rate and the income test reduction. "
        "Period-specific."
    )
    reference = SCH4_PT3


class supported_living_payment_has_dependent_child(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Has dependent child for Supported Living Payment"
    documentation = (
        "Explicit flag indicating the beneficiary has one or more dependent "
        "children for Schedule 4 Part 3 rates and section 40(1)(c) caring "
        "minimum age, in addition to any under-18 child in the benefit unit "
        "or is_sole_parent."
    )
    reference = SCH4_PT3


class supported_living_payment_weekly_assessable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Weekly assessable income override for Supported Living Payment"
    documentation = (
        "Weekly total income assessed under Schedule 2 Income Test 1 or 2 "
        "before the Schedule 4 Part 3 clause 1 earned-income disregard. "
        "Sentinel -1 divides annual employment, self-employment, and "
        "investment income (including a linked partner's income when "
        "partnered) by 52. Required for a partnered beneficiary without a "
        "linked partner in the benefit unit. Period-specific."
    )
    reference = (SSA + "DLM6784552.html", SSA + "DLM6784554.html", SCH4_PT3)
    unit = NZD


class supported_living_payment_weekly_personal_earnings(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Beneficiary's weekly personal earnings for SLP disregard / blind subsidy"
    documentation = (
        "Beneficiary's own weekly personal earnings used for the Schedule 4 "
        "Part 3 clause 1 earned-income disregard ($20/wk restricted, 100% "
        "totally blind) and the clauses 2-4 blind subsidy. Sentinel -1 "
        "divides annual employment_income + max(0, self_employment_income) "
        "by 52. Period-specific."
    )
    reference = SCH4_PT3
    unit = NZD


class supported_living_payment_partner_has_main_benefit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner receives a main benefit (SLP Sch 4 Pt 3 cl 1(d))"
    documentation = (
        "Whether an unlinked partner receives a main benefit in their own "
        "right (Schedule 4 Part 3 clause 1(d), Income Test 2). Linked "
        "partners' modelled Jobseeker, SLP, or NZ Super awards are detected "
        "automatically."
    )
    reference = SCH4_PT3


class supported_living_payment_partner_has_super_or_veterans_pension(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner receives NZ Super or Veteran's Pension (SLP Sch 4 Pt 3 cl 1(e))"
    documentation = (
        "Whether an unlinked partner receives NZ Superannuation or Veteran's "
        "Pension (Schedule 4 Part 3 clause 1(e), Income Test 2)."
    )
    reference = SCH4_PT3


class supported_living_payment_blind_other_weekly_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = (
        "Other weekly income from all sources for blind subsidy cap (Sch 4 Pt 3 cl 2)"
    )
    documentation = (
        "Weekly income from all sources other than the blind subsidy itself, "
        "used to cap the Schedule 4 Part 3 clauses 2-4 blind subsidy. "
        "Sentinel -1 sums the beneficiary's net weekly SLP payment plus "
        "weekly personal earnings. Period-specific."
    )
    reference = SCH4_PT3
    unit = NZD


def _slp_partner_and_child_context(person, period, parameters):
    """Return eligibility, partner linkage, child status, and partner-benefit flags."""
    p = parameters(period).gov.msd.supported_living_payment.payment_rates
    age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
    receiving = np.asarray(
        entity_values(person, "receiving_supported_living_payment", period), dtype=bool
    )
    cat = entity_values(person, "supported_living_payment_category", period)
    is_caring = np.asarray(cat == SupportedLivingPaymentCategory.CARING, dtype=bool)
    is_restricted_or_blind = ~is_caring
    sole_parent = np.asarray(
        entity_values(person, "is_sole_parent", period), dtype=bool
    )
    has_partner = np.asarray(entity_values(person, "has_partner", period), dtype=bool)
    partnered = has_partner & ~sole_parent

    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    child_role = person.has_role(BenefitUnit.CHILD)
    household = person.household.members_entity_id

    def partner_sum(values):
        return unit.sum(values, role=BenefitUnit.ADULT) - values

    with_partner = (
        adult
        & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
        & (unit.sum(partnered, role=BenefitUnit.ADULT) == 2)
        & (partner_sum(household) == household)
    )

    fin_indep = np.asarray(
        entity_values(person, "is_financially_independent", period), dtype=bool
    )
    with np.errstate(invalid="ignore"):
        dep_child = child_role & (age < DEPENDENT_CHILD_AGE_LIMIT) & ~fin_indep
    linked_child = adult & (unit.sum(dep_child, role=BenefitUnit.CHILD) > 0)
    own_child_flag = np.asarray(
        entity_values(person, "supported_living_payment_has_dependent_child", period),
        dtype=bool,
    )
    has_child = (
        sole_parent
        | linked_child
        | own_child_flag
        | (with_partner & (partner_sum(own_child_flag) > 0))
    )

    min_age_rb = float(p.eligibility.minimum_age_restricted_or_blind)
    min_age_caring = np.where(
        has_child,
        float(p.eligibility.minimum_age_caring_with_children),
        float(p.eligibility.minimum_age_caring_without_children),
    )
    min_age = np.where(is_caring, min_age_caring, min_age_rb)
    with np.errstate(invalid="ignore"):
        eligible_grant = receiving & (age >= min_age)

    msd = parameters(period).gov.msd
    super_age = float(msd.superannuation.payment_rates.eligibility.age_threshold)
    sps_min_age = float(msd.sole_parent_support.payment_rates.eligibility.minimum_age)
    direct_js = (
        np.asarray(entity_values(person, "jobseeker_support", period), dtype=np.float64)
        > 0.0
        if has_explicit_input(person, "jobseeker_support", period)
        else np.zeros(person.count, dtype=bool)
    )
    js_receiving = (
        np.asarray(
            entity_values(person, "receiving_jobseeker_support", period), dtype=bool
        )
        & (age >= 16.0)
    ) | direct_js
    direct_sps = (
        np.asarray(
            entity_values(person, "sole_parent_support", period), dtype=np.float64
        )
        > 0.0
        if has_explicit_input(person, "sole_parent_support", period)
        else np.zeros(person.count, dtype=bool)
    )
    sps_receiving = (
        np.asarray(
            entity_values(person, "receiving_sole_parent_support", period), dtype=bool
        )
        & (age >= sps_min_age)
    ) | direct_sps
    super_receiving = (
        np.asarray(entity_values(person, "receiving_nz_super", period), dtype=bool)
        & (age >= super_age)
    ) | np.asarray(
        entity_values(person, "receiving_veterans_pension", period), dtype=bool
    )

    with_sps_partner = (
        adult
        & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
        & has_partner
        & (partner_sum(has_partner) > 0)
        & (partner_sum(sps_receiving) > 0)
        & (partner_sum(household) == household)
    )
    linked_partner_main = (
        with_partner
        & (partner_sum((eligible_grant | js_receiving | sps_receiving).astype(int)) > 0)
    ) | with_sps_partner
    linked_partner_super = with_partner & (partner_sum(super_receiving.astype(int)) > 0)
    partner_on_main = linked_partner_main | (
        np.asarray(
            entity_values(
                person, "supported_living_payment_partner_has_main_benefit", period
            ),
            dtype=bool,
        )
        & ~linked_partner_super
    )
    partner_on_super = linked_partner_super | np.asarray(
        entity_values(
            person,
            "supported_living_payment_partner_has_super_or_veterans_pension",
            period,
        ),
        dtype=bool,
    )
    return {
        "age": age,
        "eligible_grant": eligible_grant,
        "is_caring": is_caring,
        "is_restricted_or_blind": is_restricted_or_blind,
        "partnered": partnered,
        "with_partner": with_partner,
        "has_child": has_child,
        "partner_on_main": partner_on_main,
        "partner_on_super": partner_on_super,
        "partner_sum": partner_sum,
    }


def _slp_schedule_rate_details(person, period, parameters):
    """Return schedule rate, couple-split flag, residential-care flag, and context."""
    p = parameters(period).gov.msd.supported_living_payment.payment_rates
    ctx = _slp_partner_and_child_context(person, period, parameters)
    partnered = ctx["partnered"]
    has_child = ctx["has_child"]
    is_rb = ctx["is_restricted_or_blind"]
    partner_on_main = ctx["partner_on_main"]
    partner_on_super = ctx["partner_on_super"]
    age = ctx["age"]

    r = p.rates
    under_18_limit = float(p.eligibility.single_under_18_age_limit)
    single_rate = np.where(
        has_child,
        float(r.sole_parent),
        np.where(
            age < under_18_limit,
            float(r.single_under_18),
            float(r.single_18_plus),
        ),
    )
    partner_both_main_rate = np.where(
        has_child,
        float(r.partnered_both_main_benefits_with_children),
        float(r.partnered_both_main_benefits),
    )
    partner_super_rate = np.where(
        has_child,
        float(r.partnered_on_super_with_children),
        float(r.partnered_on_super),
    )
    rb_partner_no_ben_rate = np.where(
        has_child,
        float(r.restricted_partner_without_benefit_with_children),
        float(r.restricted_partner_without_benefit),
    )
    caring_partner_no_ben_rate = np.where(
        has_child,
        float(r.caring_partner_without_benefit_with_children),
        float(r.caring_partner_without_benefit),
    )
    uses_cl1g_couple_split = partnered & ~partner_on_main & ~partner_on_super & is_rb
    partnered_rate = np.where(
        partner_on_main,
        partner_both_main_rate,
        np.where(
            partner_on_super,
            partner_super_rate,
            np.where(is_rb, rb_partner_no_ben_rate, caring_partner_no_ben_rate),
        ),
    )
    schedule_rate = np.where(partnered, partnered_rate, single_rate)
    in_res_care = partnered & np.asarray(
        _period_only_values(
            person,
            "supported_living_payment_partner_in_residential_care",
            period,
            False,
        ),
        dtype=bool,
    )
    divisor = float(p.residential_care_halving_divisor)
    gross_weekly = np.where(in_res_care, schedule_rate / divisor, schedule_rate)
    return (
        ctx,
        schedule_rate,
        gross_weekly,
        uses_cl1g_couple_split,
        in_res_care,
        divisor,
    )


def slp_regulation_17_weekly_rate(person, period, parameters):
    """Return each person's un-abated weekly SLP rate for Accommodation Supplement Reg 17."""
    ctx, _sched, gross_weekly, uses_cl1g, in_res_care, _div = (
        _slp_schedule_rate_details(person, period, parameters)
    )
    eligible = ctx["eligible_grant"]
    with_partner = ctx["with_partner"]
    partner_sum = ctx["partner_sum"]
    split_active = eligible & uses_cl1g & with_partner & ~in_res_care
    own_rate = np.where(
        eligible, np.where(split_active, gross_weekly * 0.5, gross_weekly), 0.0
    )
    partner_share = np.where(
        with_partner & ~eligible,
        partner_sum(np.where(split_active, gross_weekly * 0.5, 0.0)),
        0.0,
    )
    return own_rate + partner_share


def _slp_weekly_personal_earnings(person, period):
    """Return validated non-negative weekly personal earnings for SLP."""
    raw = calculation_amount(
        _period_only_values(
            person, "supported_living_payment_weekly_personal_earnings", period, -1.0
        )
    )
    with np.errstate(invalid="ignore"):
        is_sent = raw == -1.0
        if np.any(~is_sent & (raw < 0.0)):
            raise ValueError(
                "supported_living_payment_weekly_personal_earnings must be "
                "non-negative or -1 to derive from employment and self-employment."
            )
    if np.all(~is_sent):
        derived = np.zeros(person.count, dtype=np.float64)
    else:
        emp = calculation_amount(entity_values(person, "employment_income", period))
        se = calculation_amount(entity_values(person, "self_employment_income", period))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            derived = (
                np.where(np.isnan(emp), np.nan, np.fmax(0.0, emp))
                + np.where(np.isnan(se), np.nan, np.fmax(0.0, se))
            ) / WEEKS_IN_YEAR
    return np.where(is_sent, derived, raw)


class supported_living_payment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Supported Living Payment"
    documentation = (
        "52 times the net weekly Supported Living Payment paid under sections "
        "34-42 and Schedule 4 Part 3 of the Social Security Act 2018 (effective "
        "from 1 April 2026 under SL 2026/36). Covers restricted work capacity "
        "or total blindness (cl 1(a)-(e), 1(g) split 50/50 between partners) "
        "and caring (cl 1(a)-(e), 1(h) paid wholly to the carer), the $20/wk "
        "restricted / 100% totally-blind personal earnings disregard, Income "
        "Test 1 vs Income Test 2, and clause 5 long-term residential care "
        "halving. Earlier periods return 0."
    )
    reference = (SSA + "DLM6783174.html", SCH4_PT3)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        p = parameters(period).gov.msd.supported_living_payment.payment_rates
        raw_inc = calculation_amount(
            _period_only_values(
                person,
                "supported_living_payment_weekly_assessable_income",
                period,
                -1.0,
            )
        )
        with np.errstate(invalid="ignore"):
            inc_sent = raw_inc == -1.0
            if np.any(~inc_sent & (raw_inc < 0.0)):
                raise ValueError(
                    "supported_living_payment_weekly_assessable_income must be "
                    "non-negative or -1 to derive from annual income."
                )
        personal_earnings = _slp_weekly_personal_earnings(person, period)

        ctx = _slp_partner_and_child_context(person, period, parameters)
        eligible_grant = ctx["eligible_grant"]
        if not np.any(eligible_grant):
            return np.zeros(person.count, dtype=np.float64)

        partnered = ctx["partnered"]
        with_partner = ctx["with_partner"]
        has_child = ctx["has_child"]
        is_caring = ctx["is_caring"]
        is_rb = ctx["is_restricted_or_blind"]
        partner_on_main = ctx["partner_on_main"]
        partner_on_super = ctx["partner_on_super"]
        partner_sum = ctx["partner_sum"]
        age = ctx["age"]

        # Unlinked partnered beneficiary requires explicit combined weekly income.
        unlinked_partner = eligible_grant & partnered & ~with_partner & inc_sent
        if np.any(unlinked_partner):
            raise ValueError(
                "Partnered Supported Living Payment without a linked partner "
                "requires an explicit supported_living_payment_weekly_assessable_income."
            )

        # Derive combined weekly assessable income where sentinel -1.
        emp = calculation_amount(entity_values(person, "employment_income", period))
        se = calculation_amount(entity_values(person, "self_employment_income", period))
        inv = calculation_amount(entity_values(person, "investment_income", period))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            own_weekly = (
                np.where(np.isnan(emp), np.nan, np.fmax(0.0, emp))
                + np.where(np.isnan(se), np.nan, np.fmax(0.0, se))
                + np.where(np.isnan(inv), np.nan, np.fmax(0.0, inv))
            ) / WEEKS_IN_YEAR
            own_finite = np.isfinite(own_weekly)
            own_clean = np.where(own_finite, own_weekly, 0.0)
            partner_weekly = np.where(with_partner, partner_sum(own_clean), 0.0)
            partner_nonfinite = np.where(
                with_partner,
                partner_sum((~own_finite).astype(int)) > 0,
                False,
            )
            derived_weekly = np.where(
                with_partner,
                np.where(
                    own_finite & ~partner_nonfinite,
                    own_clean + partner_weekly,
                    np.nan,
                ),
                own_weekly,
            )
            total_weekly = np.where(inc_sent, derived_weekly, raw_inc)

        # Schedule 4 Part 3 clause 1 earned-income disregard (restricted/blind only).
        blind = np.asarray(
            entity_values(person, "supported_living_payment_totally_blind", period),
            dtype=bool,
        )
        max_disregard = float(p.earned_income_disregard_maximum)
        with np.errstate(invalid="ignore"):
            pe_finite = np.isfinite(personal_earnings)
            pe_pos = np.where(pe_finite, np.fmax(0.0, personal_earnings), np.nan)
            disregard = np.where(
                is_rb,
                np.where(blind, pe_pos, np.minimum(max_disregard, pe_pos)),
                0.0,
            )
            net_test_income = np.where(
                np.isfinite(total_weekly) & np.isfinite(disregard),
                np.fmax(0.0, total_weekly - disregard),
                np.nan,
            )

        # Schedule 4 Part 3 clause 1 rates & clause 5 residential-care halving.
        (
            _ctx_r,
            _schedule_rate,
            gross_weekly,
            uses_cl1g_couple_split,
            in_res_care,
            divisor,
        ) = _slp_schedule_rate_details(person, period, parameters)

        # Income Test 2 when partnered and partner has main benefit or super; else Test 1.
        uses_test_2 = partnered & (partner_on_main | partner_on_super)
        with np.errstate(invalid="ignore"):
            finite_inc = np.where(np.isfinite(net_test_income), net_test_income, 0.0)
            red_1 = np.asarray(p.income_test_1.calc(finite_inc), dtype=np.float64)
            red_2 = np.asarray(p.income_test_2.calc(finite_inc), dtype=np.float64)
            full_reduction = np.where(
                np.isfinite(net_test_income),
                np.where(uses_test_2, red_2, red_1),
                np.nan,
            )

        reduction_weekly = np.where(
            in_res_care, full_reduction / divisor, full_reduction
        )

        with np.errstate(invalid="ignore"):
            net_weekly = np.where(
                eligible_grant & np.isfinite(reduction_weekly),
                np.fmax(0.0, gross_weekly - reduction_weekly),
                0.0,
            )

        # Clause 1(g) couple payment splits 50/50 to each linked partner (unless
        # clause 5 residential-care halving already applies to the beneficiary's half).
        split_active = (
            eligible_grant & uses_cl1g_couple_split & with_partner & ~in_res_care
        )
        partner_share = np.where(
            with_partner & ~eligible_grant,
            partner_sum(np.where(split_active, net_weekly * 0.5, 0.0)),
            0.0,
        )
        own_weekly_paid = np.where(split_active, net_weekly * 0.5, net_weekly)
        return (own_weekly_paid + partner_share) * WEEKS_IN_YEAR


class supported_living_payment_blind_subsidy(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Supported Living Payment blind earnings subsidy (Sch 4 Pt 3 cls 2-4)"
    documentation = (
        "Annual earnings subsidy (52 times weekly amount) for an employed "
        "totally blind Supported Living Payment beneficiary under Schedule 4 "
        "Part 3 clauses 2-4 of the Social Security Act 2018: 25% of average "
        "weekly personal earnings, capped so total weekly income from all "
        "sources does not exceed the statutory maximum ($581.89 partnered, "
        "$657.21 single from 1 April 2026). Earlier periods return 0."
    )
    reference = SCH4_PT3
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        p = parameters(period).gov.msd.supported_living_payment.payment_rates
        raw_other = calculation_amount(
            _period_only_values(
                person,
                "supported_living_payment_blind_other_weekly_income",
                period,
                -1.0,
            )
        )
        with np.errstate(invalid="ignore"):
            other_sent = raw_other == -1.0
            if np.any(~other_sent & (raw_other < 0.0)):
                raise ValueError(
                    "supported_living_payment_blind_other_weekly_income must be "
                    "non-negative or -1 to derive automatically."
                )
        earnings = _slp_weekly_personal_earnings(person, period)
        ctx = _slp_partner_and_child_context(person, period, parameters)
        blind = np.asarray(
            entity_values(person, "supported_living_payment_totally_blind", period),
            dtype=bool,
        )
        eligible = (
            ctx["eligible_grant"]
            & ctx["is_restricted_or_blind"]
            & blind
            & np.isfinite(earnings)
            & (earnings > 0.0)
        )
        if not np.any(eligible):
            return np.zeros(person.count, dtype=np.float64)

        slp_weekly = (
            calculation_amount(
                entity_values(person, "supported_living_payment", period)
            )
            / WEEKS_IN_YEAR
        )
        inv = calculation_amount(entity_values(person, "investment_income", period))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            inv_weekly = np.where(
                np.isfinite(inv), np.fmax(0.0, inv) / WEEKS_IN_YEAR, np.nan
            )
            other_weekly = np.where(
                other_sent, slp_weekly + earnings + inv_weekly, raw_other
            )
        bs = p.blind_subsidy
        max_total = float(bs.maximum_total_from_all_sources) + np.where(
            ~ctx["partnered"], float(bs.single_person_weekly_increase), 0.0
        )
        with np.errstate(invalid="ignore"):
            unconstrained = earnings * float(bs.rate)
            headroom = np.fmax(0.0, max_total - other_weekly)
            weekly = np.where(
                eligible & np.isfinite(other_weekly),
                np.minimum(unconstrained, headroom),
                0.0,
            )
        return weekly * WEEKS_IN_YEAR

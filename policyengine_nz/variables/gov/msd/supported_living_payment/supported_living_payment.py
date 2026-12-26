"""Supported Living Payment calculation (Social Security Act 2018, ss 34-42, Sch 4 Pt 3)."""

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
    partner_value,
)
from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
    partnered_with_youth_grant,
    financially_independent,
    youth_payment_grant_mask,
)
from policyengine_nz.working_for_families import care_payment_children, entity_values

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
        "blindness under section 34(c); 18 without dependent children or 20 "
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


CARE_CONDITIONS = (
    "Care must be long-term in a hospital or rest home because of a disability "
    "and must not be means assessed under Part 6 of the Residential Care and "
    "Disability Support Services Act 2018. Enter both partners in one benefit "
    "unit to calculate the outside partner's payment. They can be in different "
    "households. Also "
    "leave that partner's supported_living_payment to the model: an amount "
    "entered for them counts as a benefit of their own."
)


class supported_living_payment_in_residential_care(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Beneficiary personally in long-term residential care (Sch 4 Pt 3 cl 5)"
    documentation = (
        "Whether a partnered Supported Living Payment beneficiary is "
        "personally in long-term residential care so Schedule 4 Part 3 "
        "clause 5 halves both the weekly partnered rate and the income "
        "test reduction. Period-specific. " + CARE_CONDITIONS
    )
    reference = SCH4_PT3


class supported_living_payment_partner_in_residential_care(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner in long-term residential care (Sch 4 Pt 3 cl 6)"
    documentation = (
        "Whether a partnered Supported Living Payment beneficiary's partner "
        "is in long-term residential care. Under Schedule 4 Part 3 clause 6 "
        "the community partner receives the single rate, while under clause 5 "
        "the linked partner in residential care receives half the partnered "
        "rate and half abatement. Period-specific. " + CARE_CONDITIONS
    )
    reference = SCH4_PT3


class supported_living_payment_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for supported_living_payment"
    unit = NZD


class supported_living_payment_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether supported_living_payment has a partial per-person override"


class supported_living_payment_has_dependent_child(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Has dependent child for Supported Living Payment"
    documentation = (
        "Explicit flag indicating the beneficiary has one or more dependent "
        "children for Schedule 4 Part 3 rates and section 40(1)(c) caring "
        "minimum age, in addition to any under-18 child in the benefit unit "
        "after exclusions. accommodation_supplement_dependent_children can add "
        "children outside the unit, and "
        "accommodation_supplement_excluded_children can leave children out. "
        "Either partner's is_sole_parent is a fallback only when no dependent "
        "children or exclusions are recorded."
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
        "linked partner in the benefit unit. The model can disregard up to $20 "
        "or all earnings of a blind person only when it knows personal earnings. A single "
        "adult with $450 weekly income receives $271.60 if all $450 is entered "
        "as earnings and $257.60 if earnings are omitted."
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
        "partners' modelled Jobseeker Support, Sole Parent Support, SLP, Youth "
        "Payment, Young Parent Payment or NZ Super awards are detected "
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
        "Replaces the person's entire weekly income before the blind subsidy. "
        "Include their own SLP share, earnings before tax, investment income, "
        "Disability Allowance, Accommodation Supplement and other extra help. "
        "Exclude the partner's income. With $1,300 of annual Disability Allowance, "
        "$360.72 + $9,000 / 52 + $1,300 / 52 is about $558.80. Using the "
        "unrounded sum gives $1,200.84 a year in subsidy. At -1 the model adds "
        "only SLP, earnings, investment income and Accommodation Supplement, "
        "giving $2,250 in this example."
    )
    reference = SCH4_PT3
    unit = NZD


def _direct_slp_positive(person, period) -> np.ndarray:
    """Return True for people with a positive direct supported_living_payment override."""
    if _has_recorded_explicit_input(
        person, "supported_living_payment_has_partial_override", period
    ):
        mask = np.asarray(
            entity_values(
                person, "supported_living_payment_has_partial_override", period
            ),
            dtype=bool,
        )
        vals = calculation_amount(
            entity_values(person, "supported_living_payment_partial_override", period)
        )
        with np.errstate(invalid="ignore"):
            return mask & np.isfinite(vals) & (vals > 0.0)
    if _has_recorded_explicit_input(person, "supported_living_payment", period):
        vals = calculation_amount(
            entity_values(person, "supported_living_payment", period)
        )
        with np.errstate(invalid="ignore"):
            return np.isfinite(vals) & (vals > 0.0)
    return np.zeros(person.count, dtype=bool)


def _apply_partial_slp_override(
    person, period, computed: np.ndarray, name: str = "supported_living_payment"
) -> np.ndarray:
    """Apply relocated per-person SLP payment or tax overrides."""
    if not _has_recorded_explicit_input(person, f"{name}_has_partial_override", period):
        return computed
    mask = np.asarray(
        entity_values(person, f"{name}_has_partial_override", period),
        dtype=bool,
    )
    if not np.any(mask):
        return computed
    override = calculation_amount(
        entity_values(person, f"{name}_partial_override", period)
    )
    return np.where(mask, override, computed)


def _slp_grant_context(person, period, parameters):
    """Return the grant, the link between partners and the child status.

    This reads no other benefit, because Jobseeker Support reads the grant.
    """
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
    youth = youth_payment_grant_mask(person, period, parameters)
    has_partner = partnered_with_youth_grant(person, period, youth)
    partnered = has_partner & ~sole_parent

    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    child_role = person.has_role(BenefitUnit.CHILD)

    def partner_sum(values):
        return unit.sum(values, role=BenefitUnit.ADULT) - values

    # As for the Accommodation Supplement, a supplied benefit unit links
    # partners who live apart, such as one in care and one at home.
    with_partner = has_partner & (partner_value(person, has_partner.astype(int)) > 0)

    fin_indep = financially_independent(person, period)
    # Schedule 4 Part 3 clause 8 excludes a child for whom Orphan's Benefit or
    # Unsupported Child's Benefit "is being paid", so the amount decides and
    # not the grant. wff_care_payment_child also covers foster children with
    # section 363 payments, excluded by the Schedule 2 definition of dependent
    # child.
    excluded_care_child = np.asarray(care_payment_children(person, period), dtype=bool)
    with np.errstate(invalid="ignore"):
        dependent = child_role & (age < DEPENDENT_CHILD_AGE_LIMIT) & ~fin_indep
    # A count entered for children who aren't in the unit, as for the
    # Accommodation Supplement. Partners report the same children.
    entered = np.asarray(
        entity_values(person, "accommodation_supplement_dependent_children", period),
        dtype=np.int64,
    )
    total = np.maximum(
        unit.sum(dependent, role=BenefitUnit.CHILD),
        np.maximum(entered, np.where(with_partner, partner_sum(entered), 0)),
    )
    marked = unit.sum(dependent & excluded_care_child, role=BenefitUnit.CHILD)
    reported = np.asarray(
        entity_values(person, "accommodation_supplement_excluded_children", period),
        dtype=np.int64,
    )
    # Both reports can describe the same children as the individual flags.
    excluded = np.maximum(
        marked, np.maximum(reported, np.where(with_partner, partner_sum(reported), 0))
    )
    sole_parent_hint = sole_parent | (with_partner & (partner_sum(sole_parent) > 0))
    own_child_flag = np.asarray(
        entity_values(person, "supported_living_payment_has_dependent_child", period),
        dtype=bool,
    )
    has_child = (
        (adult & (total > excluded))
        | (sole_parent_hint & (total == 0) & (excluded == 0))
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
    return {
        "age": age,
        "youth_grant": youth,
        "eligible_grant": eligible_grant,
        "direct_slp": _direct_slp_positive(person, period),
        "is_caring": is_caring,
        "is_restricted_or_blind": is_restricted_or_blind,
        "partnered": partnered,
        "with_partner": with_partner,
        "has_child": has_child,
        "partner_sum": partner_sum,
    }


def _slp_partner_and_child_context(person, period, parameters):
    """Add the partner's benefits to the grant context."""
    ctx = _slp_grant_context(person, period, parameters)
    age = ctx["age"]
    with_partner = ctx["with_partner"]
    partner_sum = ctx["partner_sum"]
    msd = parameters(period).gov.msd
    super_age = float(msd.superannuation.payment_rates.eligibility.age_threshold)
    sps_min_age = float(msd.sole_parent_support.payment_rates.eligibility.minimum_age)
    direct_js = (
        np.asarray(entity_values(person, "jobseeker_support", period), dtype=np.float64)
        > 0.0
        if has_explicit_input(person, "jobseeker_support", period)
        else np.zeros(person.count, dtype=bool)
    )
    # Full-time work can end a Jobseeker Support grant.
    js_receiving = (
        np.asarray(
            entity_values(person, "receiving_jobseeker_support", period), dtype=bool
        )
        & (age >= 16.0)
        & ~np.asarray(
            entity_values(person, "jobseeker_support_ended_by_full_time_work", period),
            dtype=bool,
        )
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
    direct_super = (
        np.asarray(entity_values(person, "nz_superannuation", period), dtype=np.float64)
        > 0.0
        if has_explicit_input(person, "nz_superannuation", period)
        else np.zeros(person.count, dtype=bool)
    )
    super_receiving = (
        (
            np.asarray(entity_values(person, "receiving_nz_super", period), dtype=bool)
            & (age >= super_age)
        )
        | direct_super
        | np.asarray(
            entity_values(person, "receiving_veterans_pension", period), dtype=bool
        )
    )

    # A carer's partner can have a Youth Payment or Young Parent Payment: section
    # 169 doesn't make a person paid under section 40 a specified beneficiary.
    linked_partner_main = with_partner & (
        partner_sum(
            (
                ctx["eligible_grant"]
                | ctx["direct_slp"]
                | js_receiving
                | sps_receiving
                | ctx["youth_grant"]
            ).astype(int)
        )
        > 0
    )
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
    return ctx | {
        "partner_on_main": partner_on_main,
        "partner_on_super": partner_on_super,
    }


def slp_eligible_grant_mask(person, period, parameters) -> np.ndarray:
    """Return True for people holding an age-qualified SLP grant or positive direct SLP."""
    from datetime import date

    direct_slp = _direct_slp_positive(person, period)
    if period.start.date < date(2026, 4, 1):
        return direct_slp
    ctx = _slp_grant_context(person, period, parameters)
    return ctx["eligible_grant"] | direct_slp


def _slp_schedule_rate_details(person, period, parameters):
    """Return schedule rate, couple-split flag, residential-care flags, and context."""
    p = parameters(period).gov.msd.supported_living_payment.payment_rates
    ctx = _slp_partner_and_child_context(person, period, parameters)
    partnered = ctx["partnered"]
    with_partner = ctx["with_partner"]
    partner_sum = ctx["partner_sum"]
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
    single_reg17_rate = np.where(
        has_child,
        float(r.sole_parent),
        float(r.single_18_plus),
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

    in_care_self_flag = np.asarray(
        _period_only_values(
            person, "supported_living_payment_in_residential_care", period, False
        ),
        dtype=bool,
    )
    partner_in_care_flag = np.asarray(
        _period_only_values(
            person,
            "supported_living_payment_partner_in_residential_care",
            period,
            False,
        ),
        dtype=bool,
    )
    # Schedule 4 Part 3 clause 5 halves the rate and abatement of the partnered
    # beneficiary personally in qualifying long-term residential care; clause 6
    # pays the community partner the single rate.
    # Either partner's inputs can say that a person is in care.
    own_care = in_care_self_flag | (
        with_partner & (partner_sum(partner_in_care_flag.astype(int)) > 0)
    )
    self_in_care = partnered & own_care
    partner_is_in_care = (
        partnered
        & ~self_in_care
        & (
            partner_in_care_flag
            | (with_partner & (partner_sum(in_care_self_flag.astype(int)) > 0))
        )
    )

    uses_cl1g_couple_split = (
        partnered
        & ~partner_on_main
        & ~partner_on_super
        & is_rb
        & ~self_in_care
        & ~partner_is_in_care
    )
    partnered_rate = np.where(
        partner_on_main,
        partner_both_main_rate,
        np.where(
            partner_on_super,
            partner_super_rate,
            np.where(is_rb, rb_partner_no_ben_rate, caring_partner_no_ben_rate),
        ),
    )
    schedule_rate = np.where(
        partner_is_in_care,
        single_reg17_rate,
        np.where(partnered, partnered_rate, single_rate),
    )
    divisor = float(p.residential_care_halving_divisor)
    gross_weekly = np.where(self_in_care, partnered_rate / divisor, schedule_rate)
    # Section 38(3) creates a separate payment for the linked partner.
    # Section 201(2) precludes it alongside their own benefit.
    care_claimant = (
        self_in_care & ctx["eligible_grant"] & ~partner_on_main & ~partner_on_super
    )
    ctx["community_partner"] = (
        with_partner
        & ~own_care
        & ~ctx["eligible_grant"]
        & (partner_sum(care_claimant) > 0)
    )
    return (
        ctx,
        schedule_rate,
        gross_weekly,
        partner_both_main_rate,
        single_reg17_rate,
        uses_cl1g_couple_split,
        self_in_care,
        partner_is_in_care,
        divisor,
    )


def slp_regulation_17_weekly_rate(person, period, parameters):
    """Return each person's un-abated weekly SLP rate for Accommodation Supplement Reg 17."""
    (
        ctx,
        _sched,
        gross_weekly,
        _both_main,
        single_reg17_rate,
        uses_cl1g,
        self_in_care,
        partner_is_in_care,
        _div,
    ) = _slp_schedule_rate_details(person, period, parameters)
    eligible = ctx["eligible_grant"] | ctx["direct_slp"] | ctx["community_partner"]
    partnered = ctx["partnered"]
    with_partner = ctx["with_partner"]
    partner_sum = ctx["partner_sum"]
    # Regulation 17(2)(a) substitutes the adult single rate (age 18+ for SLP)
    # for single beneficiaries without children, including 16- and 17-year-olds.
    reg17_gross = np.where(
        (~partnered | partner_is_in_care) & ~self_in_care,
        single_reg17_rate,
        gross_weekly,
    )
    split_active = eligible & uses_cl1g
    own_rate = np.where(
        eligible, np.where(split_active, reg17_gross * 0.5, reg17_gross), 0.0
    )
    partner_share = np.where(
        with_partner & ~eligible,
        partner_sum(np.where(split_active & with_partner, reg17_gross * 0.5, 0.0)),
        0.0,
    )
    return own_rate + partner_share


def _whole_dollars_of_the_year(weekly):
    """Drop the part-dollar once, from the year's income.

    Regulation 205 and Schedule 6 of the Social Security Regulations 2018
    assess income for this payment over 52 weeks. Rounding to the cent first
    stops an annual amount divided by 52 from losing a dollar, also when the
    model stores the weekly amount in 32 bits.
    """
    return np.floor(np.round(weekly * WEEKS_IN_YEAR, 2)) / WEEKS_IN_YEAR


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
                np.where(np.isfinite(emp), np.fmax(0.0, emp), np.nan)
                + np.where(np.isfinite(se), np.fmax(0.0, se), np.nan)
            ) / WEEKS_IN_YEAR
    return np.where(is_sent, derived, raw)


class supported_living_payment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Supported Living Payment"
    documentation = (
        "52 times the net weekly Supported Living Payment paid under sections "
        "34-42 and Schedule 4 Part 3 of the Social Security Act 2018. The "
        "model takes the grant, residence and medical eligibility as inputs. "
        "Rates start on 1 April 2026 (SL 2026/36). Earlier, a flagged person "
        "gets zero unless a payment is supplied. Without a positive payment "
        "family_scheme_income raises an error. So does taxable_income unless "
        "the person supplies taxable income directly. "
        "Income is assessed over 52 weeks (regulation 205 and Schedule 6 of "
        "the Social Security Regulations 2018), so the income tests count "
        "whole dollars of the year's income after any earnings disregard. "
        "Regulation 191 splits clause 1(g) equally. In care, clause 5 halves "
        "the applicable partnered rate and its deduction. Section 442(3)(a) "
        "prevents sharing these care payments. We read section 38(3) to pay "
        "the outside partner even without a grant, unless they have their own "
        "benefit (section 201(2)). Requiring a separate grant would pay them "
        "nothing. Clause 6 specifies 1(b) or (c) even under 18, where section "
        "38(3) alone could suggest 1(a). Without a grant we use Income Test 1 "
        "on the couple's income before disregards. "
        "For partnered carers MSD's manual adds two income-tested 1(d) "
        "shares and caps them at 1(h), $360.72 or $392.94. At $848 weekly "
        "income that pays $275.84. The printed 1(h) Income Test 1 gives $0. "
        "MSD gives no couple rate for carers and its examples pay the client "
        "the full amount, allowed by regulation 191(3)(a). Splitting it would "
        "change whose income it is while preserving the couple's total. A "
        "claimant marked is_sole_parent who also has a linked partner keeps "
        "the single rate, less Income Test 1 on the couple's income. The model "
        "does not apply the lower rate for long-term hospital patients in "
        "Schedule 4 Part 12."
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

        (
            ctx,
            _schedule_rate,
            gross_weekly,
            partner_both_main_rate,
            single_reg17_rate,
            uses_cl1g_couple_split,
            self_in_care,
            partner_is_in_care,
            divisor,
        ) = _slp_schedule_rate_details(person, period, parameters)
        eligible_grant = ctx["eligible_grant"]
        if not np.any(eligible_grant):
            return _apply_partial_slp_override(
                person, period, np.zeros(person.count, dtype=np.float64)
            )

        partnered = ctx["partnered"]
        with_partner = ctx["with_partner"]
        is_caring = ctx["is_caring"]
        is_rb = ctx["is_restricted_or_blind"]
        partner_on_main = ctx["partner_on_main"]
        partner_on_super = ctx["partner_on_super"]
        partner_sum = ctx["partner_sum"]

        # Unlinked partnered beneficiary requires explicit combined weekly income.
        unlinked_partner = eligible_grant & partnered & ~with_partner & inc_sent
        if np.any(unlinked_partner):
            raise ValueError(
                "Partnered Supported Living Payment without a linked partner "
                "requires an explicit supported_living_payment_weekly_assessable_income."
            )

        # Derive combined weekly assessable income where sentinel -1. Check
        # finiteness before flooring finite losses so -inf does not pass as 0.
        emp = calculation_amount(entity_values(person, "employment_income", period))
        se = calculation_amount(entity_values(person, "self_employment_income", period))
        inv = calculation_amount(entity_values(person, "investment_income", period))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            own_weekly = (
                np.where(np.isfinite(emp), np.fmax(0.0, emp), np.nan)
                + np.where(np.isfinite(se), np.fmax(0.0, se), np.nan)
                + np.where(np.isfinite(inv), np.fmax(0.0, inv), np.nan)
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

        # Clause 5 halves the reduction under the applicable couple test.
        uses_test_2 = (
            partnered & (partner_on_main | partner_on_super) & ~partner_is_in_care
        )
        is_caring_cl1h = (
            partnered
            & is_caring
            & ~partner_on_main
            & ~partner_on_super
            & ~self_in_care
            & ~partner_is_in_care
        )
        with np.errstate(invalid="ignore"):
            finite_inc = np.where(np.isfinite(net_test_income), net_test_income, 0.0)
            finite_inc = _whole_dollars_of_the_year(finite_inc)
            red_1 = np.asarray(p.income_test_1.calc(finite_inc), dtype=np.float64)
            red_2 = np.asarray(p.income_test_2.calc(finite_inc), dtype=np.float64)
            full_reduction = np.where(
                np.isfinite(net_test_income),
                np.where(uses_test_2, red_2, red_1),
                np.nan,
            )

        reduction_weekly = np.where(
            self_in_care, full_reduction / divisor, full_reduction
        )

        # MSD's carer manual sums two Test 2 shares up to the 1(h) rate
        # ($360.72 or $392.94). At $848 this pays the carer $275.84 under
        # reg 191(3)(a), whereas the printed 1(h) Test 1 would pay $0.
        with np.errstate(invalid="ignore"):
            standard_net = np.fmax(0.0, gross_weekly - reduction_weekly)
            carer_hypothetical_sum = 2.0 * np.fmax(0.0, partner_both_main_rate - red_2)
            carer_net = np.where(
                np.isfinite(net_test_income),
                np.minimum(gross_weekly, carer_hypothetical_sum),
                np.nan,
            )
            net_weekly_raw = np.where(is_caring_cl1h, carer_net, standard_net)
            net_weekly = np.where(
                eligible_grant & np.isfinite(net_weekly_raw),
                net_weekly_raw,
                0.0,
            )

        # Clause 1(g) couple payment apportions 50% to the claimant (reg 191)
        # whether or not the partner row is linked, and 50% to a linked partner.
        own_split = eligible_grant & uses_cl1g_couple_split
        partner_share = np.where(
            with_partner & ~eligible_grant,
            partner_sum(np.where(own_split & with_partner, net_weekly * 0.5, 0.0)),
            0.0,
        )
        own_weekly_paid = np.where(own_split, net_weekly * 0.5, net_weekly)
        # Clause 6 uses P's joint income before any personal disregard.
        community = ctx["community_partner"]
        if np.any(community):
            joint = partner_sum(
                np.where(self_in_care & np.isfinite(total_weekly), total_weekly, 0.0)
            )
            reduction = p.income_test_1.calc(_whole_dollars_of_the_year(joint))
            valid = partner_sum((~np.isfinite(total_weekly)).astype(int)) == 0
            partner_share += np.where(
                community & valid, np.maximum(0.0, single_reg17_rate - reduction), 0.0
            )
        computed = (own_weekly_paid + partner_share) * WEEKS_IN_YEAR
        return _apply_partial_slp_override(person, period, computed)

    formula_2026_04_01._supports_partial_override_relocation = True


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
        "sources (including SLP, personal earnings, investment income, and "
        "supplementary assistance) does not exceed the statutory maximum "
        "($581.89 partnered, $657.21 single from 1 April 2026). The model treats "
        "this as tax free. Income Tax Act 2007 section CW 33(1)(a) exempts "
        "monetary benefits except payments of a main benefit. We read Part 3 "
        "clause 3's 'additional allowance' as outside the main benefit. Earlier "
        "periods return 0."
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
        slp_weekly = (
            calculation_amount(
                entity_values(person, "supported_living_payment", period)
            )
            / WEEKS_IN_YEAR
        )
        with np.errstate(invalid="ignore"):
            eligible = (
                ctx["is_restricted_or_blind"]
                & (ctx["eligible_grant"] | ctx["direct_slp"])
                & blind
                & np.isfinite(slp_weekly)
                & (slp_weekly > 0.0)
                & np.isfinite(earnings)
                & (earnings > 0.0)
            )
        if not np.any(eligible):
            return np.zeros(person.count, dtype=np.float64)

        inv = calculation_amount(entity_values(person, "investment_income", period))
        tbs_vars = person.simulation.tax_benefit_system.variables
        supp_weekly = np.zeros(person.count, dtype=np.float64)
        if "accommodation_supplement" in tbs_vars:
            as_amt = calculation_amount(
                entity_values(person, "accommodation_supplement", period)
            )
            with np.errstate(invalid="ignore"):
                supp_weekly = supp_weekly + np.where(
                    np.isfinite(as_amt), np.fmax(0.0, as_amt) / WEEKS_IN_YEAR, 0.0
                )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            inv_weekly = np.where(
                np.isfinite(inv), np.fmax(0.0, inv) / WEEKS_IN_YEAR, np.nan
            )
            other_weekly = np.where(
                other_sent,
                slp_weekly + earnings + inv_weekly + supp_weekly,
                raw_other,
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

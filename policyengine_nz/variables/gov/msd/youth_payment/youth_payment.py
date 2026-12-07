"""Youth Payment and Young Parent Payment (Social Security Act 2018, ss 49-62, Sch 4 Pt 6)."""

from decimal import Decimal

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SCH4_PT6 = SSA + "DLM6784692.html"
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


class receiving_youth_payment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving Youth Payment (SSA 2018 s 49)"
    documentation = (
        "Whether MSD granted the person Youth Payment under section 49 of the "
        "Social Security Act 2018 (aged 16-17, study ready, without dependent "
        "children). Period-specific."
    )
    reference = SSA + "DLM6783198.html"


class receiving_young_parent_payment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving Young Parent Payment (SSA 2018 s 56)"
    documentation = (
        "Whether MSD granted the person Young Parent Payment under section 56 "
        "of the Social Security Act 2018 (aged 16-19, parent or step-parent "
        "of a dependent child). Period-specific."
    )
    reference = SSA + "DLM6783207.html"


class youth_payment_living_with_or_supported_by_parent(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "Living with or financially supported by parent or guardian (Sch 4 Pt 6 item 2)"
    )
    documentation = (
        "Whether a single 16-17 year old Young Parent Payment recipient is "
        "living with or financially supported by a parent or guardian, "
        "selecting the item 2 rate ($300.86/wk) instead of item 3 ($521.52/wk). "
        "Period-specific."
    )
    reference = SCH4_PT6


class youth_payment_has_dependent_child(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Has dependent child for Schedule 4 Part 6 rates"
    documentation = (
        "Explicit flag indicating the young person has a dependent child for "
        "Schedule 4 Part 6 (excluding children covered by Orphan's Benefit or "
        "Unsupported Child's Benefit under clause 6), in addition to any "
        "qualifying linked child in an explicit benefit unit. Period-specific."
    )
    reference = SCH4_PT6


class youth_payment_weekly_income_excluding_child_support(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Weekly assessable income excluding child support for YP/YPP (Sch 4 Pt 6)"
    documentation = (
        "Weekly income excluding information-share child support payments "
        "(combined with a partner's income if partnered) for Schedule 4 Part "
        "6 clauses 11-12. Sentinel -1 divides annual employment, "
        "self-employment, and investment income (plus linked partner's income "
        "when partnered) by 52. Required for an unlinked partnered recipient. "
        "Period-specific."
    )
    reference = SCH4_PT6
    unit = NZD


class youth_payment_weekly_child_support_payments(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly information-share child support payments for YP/YPP (cls 11A-12B)"
    documentation = (
        "Weekly information-share child support payments (combined with a "
        "partner's child support if partnered) assessed under Schedule 4 Part "
        "6 clauses 11A-11B (single) or 12A-12B (partnered). Period-specific."
    )
    reference = SCH4_PT6
    unit = NZD


class young_parent_payment_childcare_disregard_allowed(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "MSD-allowed weekly childcare earnings disregard for YPP (Sch 4 Pt 6 cl 13)"
    documentation = (
        "Weekly amount of personal earnings used for childcare disregarded by "
        "MSD under Schedule 4 Part 6 clause 13 (capped at $20/wk). Applies to "
        "Young Parent Payment only. Period-specific."
    )
    reference = SCH4_PT6
    unit = NZD


def _exact_own_annual_decimals(person, period) -> list[Decimal | None]:
    """Compute each person's derived non-child-support annual income in exact Decimal."""
    sources = [
        calculation_amount(entity_values(person, "employment_income", period)),
        calculation_amount(entity_values(person, "self_employment_income", period)),
        calculation_amount(entity_values(person, "investment_income", period)),
    ]
    zero = Decimal("0")
    out: list[Decimal | None] = []
    for i in range(person.count):
        total = zero
        finite = True
        for arr in sources:
            v = float(arr[i])
            if not np.isfinite(v):
                finite = False
                break
            if v > 0.0:
                total += Decimal(str(v))
        out.append(total if finite else None)
    return out


def _yp_ypp_payment(person, period, parameters, want_ypp: bool) -> np.ndarray:
    """Compute annualised (52x weekly) Youth Payment or Young Parent Payment."""
    p = parameters(period).gov.msd.youth_payment.payment_rates
    yp_flag = np.asarray(
        _period_only_values(person, "receiving_youth_payment", period, False),
        dtype=bool,
    )
    ypp_flag = np.asarray(
        _period_only_values(person, "receiving_young_parent_payment", period, False),
        dtype=bool,
    )
    flag = ypp_flag if want_ypp else (yp_flag & ~ypp_flag)
    if not np.any(flag):
        return np.zeros(person.count, dtype=np.float64)

    raw_inc = calculation_amount(
        _period_only_values(
            person, "youth_payment_weekly_income_excluding_child_support", period, -1.0
        )
    )
    with np.errstate(invalid="ignore"):
        inc_sent = raw_inc == -1.0
        if np.any(flag & ~inc_sent & (raw_inc < 0.0)):
            raise ValueError(
                "youth_payment_weekly_income_excluding_child_support must be "
                "non-negative or -1 to derive from annual income."
            )

    cs_weekly = calculation_amount(
        _period_only_values(
            person, "youth_payment_weekly_child_support_payments", period, 0.0
        )
    )
    with np.errstate(invalid="ignore"):
        if np.any(flag & (cs_weekly < 0.0)):
            raise ValueError(
                "youth_payment_weekly_child_support_payments must be non-negative."
            )

    disregard_in = calculation_amount(
        _period_only_values(
            person, "young_parent_payment_childcare_disregard_allowed", period, 0.0
        )
    )
    with np.errstate(invalid="ignore"):
        if np.any(flag & (disregard_in < 0.0)):
            raise ValueError(
                "young_parent_payment_childcare_disregard_allowed must be non-negative."
            )

    age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
    partnered = np.asarray(entity_values(person, "has_partner", period), dtype=bool)
    living_with_parent = np.asarray(
        _period_only_values(
            person, "youth_payment_living_with_or_supported_by_parent", period, False
        ),
        dtype=bool,
    )
    explicit_child_flag = np.asarray(
        _period_only_values(person, "youth_payment_has_dependent_child", period, False),
        dtype=bool,
    )

    explicit_bu = np.asarray(
        entity_values(person, "benefit_unit_is_explicit", ETERNITY), dtype=bool
    )
    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    child_role = person.has_role(BenefitUnit.CHILD)
    bu_ids = unit.members_entity_id
    bu_adult_count = unit.sum(adult.astype(int), role=BenefitUnit.ADULT)

    with_partner = (
        explicit_bu
        & adult
        & (bu_adult_count == 2)
        & (unit.sum(partnered.astype(int), role=BenefitUnit.ADULT) >= 1)
    )

    # Schedule 4 Part 6 clause 6: dependent child excludes children covered by
    # Orphan's Benefit or Unsupported Child's Benefit.
    tbs_vars = person.simulation.tax_benefit_system.variables
    fin_indep = np.asarray(
        entity_values(person, "is_financially_independent", period), dtype=bool
    )
    excl_care = np.asarray(
        entity_values(person, "wff_care_payment_child", period), dtype=bool
    ).copy()
    for excl_var in (
        "receiving_orphans_benefit",
        "receiving_unsupported_childs_benefit",
    ):
        if excl_var in tbs_vars:
            excl_care |= np.asarray(entity_values(person, excl_var, period), dtype=bool)
    with np.errstate(invalid="ignore"):
        dep_child_part6 = (
            child_role
            & np.isfinite(age)
            & (age >= 0.0)
            & (age < DEPENDENT_CHILD_AGE_LIMIT)
            & ~fin_indep
            & ~excl_care
        )
        dep_child_any = (
            child_role
            & np.isfinite(age)
            & (age >= 0.0)
            & (age < DEPENDENT_CHILD_AGE_LIMIT)
            & ~fin_indep
        )
    linked_child_part6 = (
        explicit_bu
        & adult
        & (unit.sum(dep_child_part6.astype(int), role=BenefitUnit.CHILD) > 0)
    )
    linked_child_any = (
        explicit_bu
        & adult
        & (unit.sum(dep_child_any.astype(int), role=BenefitUnit.CHILD) > 0)
    )
    has_child_part6 = explicit_child_flag | linked_child_part6
    has_child_s49 = explicit_child_flag | linked_child_any

    min_age = float(p.eligibility.youth_minimum_age)
    yp_max_age = float(p.eligibility.youth_maximum_age)
    ypp_max_age = float(p.eligibility.young_parent_maximum_age)
    with np.errstate(invalid="ignore"):
        if want_ypp:
            # Young Parent Payment (s 56): aged 16-19 with a dependent child
            # (or explicit grant for parent/step-parent of a dependent child).
            eligible = flag & np.isfinite(age) & (age >= min_age) & (age <= ypp_max_age)
        else:
            # Youth Payment (s 49): aged 16-17 with no dependent children.
            eligible = (
                flag
                & np.isfinite(age)
                & (age >= min_age)
                & (age <= yp_max_age)
                & ~has_child_s49
            )
    if not np.any(eligible):
        return np.zeros(person.count, dtype=np.float64)

    unlinked_partner = eligible & partnered & ~with_partner & inc_sent
    if np.any(unlinked_partner):
        raise ValueError(
            "Partnered Youth Payment or Young Parent Payment without a linked "
            "partner requires an explicit "
            "youth_payment_weekly_income_excluding_child_support."
        )

    own_decimals = _exact_own_annual_decimals(person, period)
    r = p.rates
    it = p.income_test
    zero = Decimal("0")
    weeks = Decimal(str(int(WEEKS_IN_YEAR)))
    s_thr = Decimal(str(float(it.single_abatement_threshold)))
    s_cut = Decimal(str(float(it.single_income_cutout)))
    s_rate = Decimal(str(float(it.single_abatement_rate)))
    p_thr = Decimal(str(float(it.partnered_abatement_threshold)))
    p_cut = Decimal(str(float(it.partnered_income_cutout)))
    p_rate = Decimal(str(float(it.partnered_abatement_rate)))
    max_disregard = Decimal(str(float(it.childcare_disregard_maximum)))

    bu_adults: dict[int, list[int]] = {}
    if np.any(eligible & with_partner):
        for j in np.flatnonzero(adult):
            bu_adults.setdefault(int(bu_ids[j]), []).append(int(j))

    weekly_out = np.zeros(person.count, dtype=np.float64)
    for i in np.flatnonzero(eligible):
        # Applicable Schedule 4 Part 6 weekly rate (items 1-5).
        # For YPP with explicit grant but no linked child, treat as having a
        # Part 6 child unless the only linked child was excluded by cl 6.
        only_excluded_child = (
            linked_child_any[i]
            and not linked_child_part6[i]
            and not explicit_child_flag[i]
        )
        rated_with_child = has_child_part6[i] or (want_ypp and not only_excluded_child)
        if partnered[i]:
            base_rate = Decimal(
                str(
                    float(
                        r.partnered_with_child
                        if rated_with_child
                        else r.partnered_no_children
                    )
                )
            )
        elif rated_with_child:
            if min_age <= float(age[i]) <= yp_max_age and living_with_parent[i]:
                base_rate = Decimal(str(float(r.single_supported_with_child)))
            else:
                base_rate = Decimal(str(float(r.single_other_with_child)))
        else:
            base_rate = Decimal(str(float(r.single_no_children)))

        # Non-child-support weekly income (exact Decimal).
        if inc_sent[i]:
            if with_partner[i]:
                ann_total = zero
                finite = True
                for j in bu_adults.get(int(bu_ids[i]), ()):
                    v = own_decimals[j]
                    if v is None:
                        finite = False
                        break
                    ann_total += v
                if not finite:
                    continue
                wk_non_cs = ann_total / weeks
            else:
                v = own_decimals[i]
                if v is None:
                    continue
                wk_non_cs = v / weeks
        else:
            raw_v = float(raw_inc[i])
            if not np.isfinite(raw_v):
                continue
            wk_non_cs = Decimal(str(raw_v))

        # Child support weekly payments (combined with linked partner if partnered).
        if with_partner[i]:
            cs_total = zero
            cs_finite = True
            for j in bu_adults.get(int(bu_ids[i]), ()):
                cv = float(cs_weekly[j])
                if not np.isfinite(cv):
                    cs_finite = False
                    break
                cs_total += Decimal(str(cv))
            if not cs_finite:
                continue
            wk_cs = cs_total
        else:
            cv = float(cs_weekly[i])
            if not np.isfinite(cv):
                continue
            wk_cs = Decimal(str(cv))

        # Clause 13 childcare earnings disregard (YPP only).
        if want_ypp:
            dv = float(disregard_in[i])
            if not np.isfinite(dv):
                continue
            disregard = min(max_disregard, max(zero, Decimal(str(dv))))
        else:
            disregard = zero

        counted_non_cs = max(zero, wk_non_cs - disregard)

        # Subpart 4 income test (cls 11-11B single, cls 12-12B partnered).
        if partnered[i]:
            if counted_non_cs > p_cut:
                continue
            non_cs_excess = max(zero, counted_non_cs - p_thr)
            unused_thr = max(zero, p_thr - counted_non_cs)
            relevant_cs = max(zero, wk_cs - unused_thr)
            cs_excess = max(zero, relevant_cs - p_thr)
            reduction = p_rate * (non_cs_excess + cs_excess)
        else:
            if counted_non_cs > s_cut:
                continue
            non_cs_excess = max(zero, counted_non_cs - s_thr)
            unused_thr = max(zero, s_thr - counted_non_cs)
            cs_excess = max(zero, wk_cs - unused_thr)
            reduction = s_rate * (non_cs_excess + cs_excess)

        weekly_out[i] = float(max(zero, base_rate - reduction))

    return weekly_out * WEEKS_IN_YEAR


class youth_payment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Youth Payment"
    documentation = (
        "52 times the net weekly Youth Payment payable under section 49 and "
        "Schedule 4 Part 6 of the Social Security Act 2018 (effective from "
        "1 April 2026 under SL 2026/36), including Subpart 4 income and "
        "child-support abatement. Earlier periods return 0."
    )
    reference = (SSA + "DLM6783198.html", SCH4_PT6)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        return _yp_ypp_payment(person, period, parameters, want_ypp=False)


class young_parent_payment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Young Parent Payment"
    documentation = (
        "52 times the net weekly Young Parent Payment payable under section "
        "56 and Schedule 4 Part 6 of the Social Security Act 2018 (effective "
        "from 1 April 2026 under SL 2026/36), including Subpart 4 income and "
        "child-support abatement and the clause 13 $20/wk childcare earnings "
        "disregard. Earlier periods return 0."
    )
    reference = (SSA + "DLM6783207.html", SCH4_PT6)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        return _yp_ypp_payment(person, period, parameters, want_ypp=True)

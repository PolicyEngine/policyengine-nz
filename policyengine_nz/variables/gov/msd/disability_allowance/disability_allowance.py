"""Disability Allowance and Child Disability Allowance (Social Security Act 2018, ss 78-88)."""

from decimal import Decimal

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    entered_amounts,
    has_explicit_input,
)
from policyengine_nz.variables.gov.msd.jobseeker.jobseeker_support import _full_time
from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
    AMOUNTS as YOUTH_PAYMENTS,
    independent_from_16,
    partnered_with_youth_grant,
    youth_payment_grant_mask,
)
from policyengine_nz.working_for_families import entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SCH4_PT9 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118455/"
)
SCH5_PT3 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6784895/"
)
DEPENDENT_CHILD_AGE_LIMIT = 18.0
FINANCIAL_INDEPENDENCE_MINIMUM_AGE = 16.0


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


class disability_allowance_eligible_disability(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Has qualifying ongoing disability for Disability Allowance (s 85)"
    documentation = (
        "Whether the person meets the medical, residency, and continuing-"
        "disability duration criteria for Disability Allowance under section "
        "85 of the Social Security Act 2018 (and Social Security Regulations "
        "2018 regs 50-51). Period-specific."
    )
    reference = SSA + "DLM6783280.html"


class disability_allowance_dependent_18_year_old(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Dependent 18-year-old continuing in education for Disability Allowance"
    documentation = (
        "Whether a financially dependent 18-year-old in the benefit unit's "
        "child role continues to qualify as a dependent child for Disability "
        "Allowance while continuing in education (Schedule 2 / MSD guidance). "
        "Period-specific."
    )
    reference = (
        "https://map.workandincome.govt.nz/map/income-support/extra-help/"
        "disability-allowance/changes-and-reviews-disability-allowance/"
        "child-turns-18.html"
    )


class disability_allowance_weekly_expenses(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly ongoing additional disability expenses (s 85(2)(d))"
    documentation = (
        "Weekly ongoing additional costs arising directly from the person's "
        "disability before Schedule 3 clause 19 health/disability insurance "
        "reductions and other assistance. Period-specific."
    )
    reference = SSA + "DLM6783280.html"
    unit = NZD


class disability_allowance_weekly_insurance_reduction(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = (
        "Weekly insurance reimbursement reduction for disability expenses (Sch 3 cl 19)"
    )
    documentation = (
        "Weekly reduction MSD considers appropriate under Schedule 3 clause "
        "19(2). This can be less than the insurance payment. Period-specific."
    )
    reference = SSA + "DLM6784845.html"
    unit = NZD


class disability_allowance_weekly_other_assistance(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly other assistance for disability expenses (s 85(2)(d))"
    documentation = (
        "Weekly assistance received from other agencies or sources towards "
        "ongoing disability expenses under section 85(2)(d). Period-specific."
    )
    reference = SSA + "DLM6783280.html"
    unit = NZD


class disability_allowance_section_87_weekly_reduction(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly section 87 reduction for overlapping disability entitlement"
    documentation = (
        "Discretionary weekly reduction under section 87 where the person "
        "receives an entitlement under the Accident Compensation Act 2001, a "
        "disablement pension or an entitlement under Part 3 or 4 of the "
        "Veterans' Support Act 2014, or an analogous overseas payment for the "
        "same disability. Period-specific."
    )
    reference = SSA + "DLM6783283.html"
    unit = NZD


class disability_allowance_expenses_excluded_s86(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Disability expenses excluded under section 86"
    documentation = (
        "Whether the claimed costs are excluded under section 86: contracted "
        "residential care, or residential care costs of a person whose care or "
        "accommodation has funding under the Healthy Futures (Pae Ora) Act 2022 "
        "or, from 4 September 2026, the Disability Support Services Act 2026. "
        "Period-specific."
    )
    reference = SSA + "DLM6783282.html"


class disability_allowance_receiving_main_benefit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "Receiving an unmodelled SSA main benefit (Disability Allowance s 85(2)(c)(i))"
    )
    documentation = (
        "Jobseeker Support, Sole Parent Support, Supported Living Payment, Youth "
        "Payment and Young Parent Payment above $0 waive the income test by "
        "themselves under section 85(2)(c)(i). Use this flag for an emergency "
        "benefit. A recipient aged 16 or over is financially independent under "
        "Schedule 2, so they are not a dependent child even in the unit's child "
        "role. For the two youth payments that takes a payment that covers more "
        "than half of the days on which they are 16 or 17. Period-specific."
    )
    reference = SSA + "DLM6783280.html"


class disability_allowance_dependent_children(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1
    label = "Dependent children count override for Disability Allowance income limit"
    documentation = (
        "Schedule 5 Part 3 count. By default (-1), count every dependent "
        "child in the unit's child role, including qualifying 18-year-olds, "
        "with at least one for a sole parent. Count children receiving an "
        "orphan's or unsupported child's benefit despite MSD's general guidance "
        "to exclude them. Schedule 2 limits that exclusion to specific parts "
        "of Schedule 4. Exclude children with section 363 payments under the "
        "Oranga Tamariki Act 1989 by keeping them out of the child role or "
        "entering the count here. Period-specific."
    )
    reference = SCH5_PT3


class disability_allowance_not_principal_caregiver(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Another person is the dependent child's principal caregiver"
    documentation = (
        "Set for a single person with a dependent child whose principal "
        "caregiver is someone else. Link a child's own claim to the principal "
        "caregiver instead. Period-specific."
    )
    reference = SCH5_PT3


class disability_allowance_weekly_assessable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Weekly assessable income override for Disability Allowance (Sch 5 Pt 3)"
    documentation = (
        "Full weekly income before tax, including a spouse or partner's income. "
        "The default (-1) sums annual employment, self-employment and investment "
        "income and NZ Superannuation (plus a veteran's pension once modelled), "
        "counting each negative amount as zero, then divides by 52. Main benefits "
        "waive the test and are excluded from income (Schedule 3 Part 2 cl 8). "
        "Enter the full total for an unlinked partner or unmodelled pension "
        "unless exempt, and to include weekly accident compensation, paid parental "
        "leave, a student allowance, child support, rent or boarders, or overseas "
        "pensions. Partners do not share entries. Enter the total for each "
        "claiming adult and on the parent for a linked child. Period-specific."
    )
    reference = (SSA + "DLM6783280.html", SCH5_PT3)
    unit = NZD


def _receives_adult_main_benefit(person, period) -> np.ndarray:
    """Combine the flag with the main benefits above $0 that aren't youth payments."""
    receiving = np.asarray(
        _period_only_values(
            person, "disability_allowance_receiving_main_benefit", period, False
        ),
        dtype=bool,
    ).copy()
    for var_name in (
        "jobseeker_support",
        "sole_parent_support",
        "supported_living_payment",
    ):
        vals = calculation_amount(entity_values(person, var_name, period))
        with np.errstate(invalid="ignore"):
            receiving |= np.isfinite(vals) & (vals > 0.0)
    return receiving


def _receives_main_benefit(person, period) -> np.ndarray:
    """Whether each person receives any main benefit in the year."""
    receiving = _receives_adult_main_benefit(person, period)
    for name in YOUTH_PAYMENTS:
        receiving = receiving | (entity_values(person, name, period) > 0)
    return receiving


def _validate_nonneg_weekly(raw: np.ndarray, name: str) -> None:
    with np.errstate(invalid="ignore"):
        if np.any(raw < 0.0):
            raise ValueError(f"{name} must be non-negative.")


def _child_masks(person, period):
    """Identify linked-role dependants and possible dependants in any role."""
    age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
    child_role = person.has_role(BenefitUnit.CHILD)
    # As marked, or by a youth payment, as for the other benefits.
    fin_indep = np.asarray(independent_from_16(person, period), dtype=bool)
    # Schedule 2 "financially independent": receiving a main benefit, or in full
    # employment, by the hours that Jobseeker Support reads.
    msd = person.simulation.tax_benefit_system.parameters(period).gov.msd
    full_time = _full_time(person, period, msd)
    with np.errstate(invalid="ignore"):
        fin_indep = fin_indep | (
            (_receives_adult_main_benefit(person, period) | full_time)
            & (age >= FINANCIAL_INDEPENDENCE_MINIMUM_AGE)
        )
    dep_18 = np.asarray(
        _period_only_values(
            person, "disability_allowance_dependent_18_year_old", period, False
        ),
        dtype=bool,
    )
    with np.errstate(invalid="ignore"):
        age_ok = np.isfinite(age) & (
            ((age >= 0.0) & (age < DEPENDENT_CHILD_AGE_LIMIT))
            | (
                dep_18
                & (age >= DEPENDENT_CHILD_AGE_LIMIT)
                & (age < DEPENDENT_CHILD_AGE_LIMIT + 1.0)
            )
        )
    in_child_role = child_role & age_ok & ~fin_indep
    needs_parent = age_ok & ~fin_indep
    return in_child_role, needs_parent


def _partnered(person, period):
    """Whether each person has a partner. In a couple with a youth grant it is
    enough that one of them says so, as for the other benefits."""
    parameters = person.simulation.tax_benefit_system.parameters
    youth = youth_payment_grant_mask(person, period, parameters)
    return np.asarray(partnered_with_youth_grant(person, period, youth), dtype=bool)


def _family_roles(person, period, partnered, explicit_bu, adult, bu_adult_count):
    """Keep spouse income links separate from residence and caregiving."""
    unit = person.benefit_unit
    with_partner = (
        explicit_bu
        & adult
        & (bu_adult_count == 2)
        & (unit.sum(partnered.astype(int), role=BenefitUnit.ADULT) == 2)
    )
    household = person.household.members_entity_id
    partner_household = unit.sum(household, role=BenefitUnit.ADULT) - household
    together = with_partner & (partner_household == household)
    sole = (
        np.asarray(entity_values(person, "is_sole_parent", period), dtype=bool)
        & ~together
    )
    has_sole = unit.sum(sole.astype(int), role=BenefitUnit.ADULT) > 0
    parent = adult & (sole | ~has_sole)
    return with_partner, together, sole, parent


def _weekly_income_limit_f64(person, period, parameters) -> np.ndarray:
    """Compute exact float64 Schedule 5 Part 3 weekly income limits."""
    lim = parameters(period).gov.msd.disability_allowance.payment_rates.income_limits
    age = np.asarray(entity_values(person, "age", period), dtype=np.float64)

    partnered = _partnered(person, period)

    raw_children = np.asarray(
        _period_only_values(
            person, "disability_allowance_dependent_children", period, -1
        ),
        dtype=np.int64,
    )
    if np.any(raw_children < -1):
        raise ValueError(
            "disability_allowance_dependent_children must be non-negative or -1."
        )
    explicit_bu = np.asarray(
        entity_values(person, "benefit_unit_is_explicit", ETERNITY), dtype=bool
    )
    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    dep_child, _ = _child_masks(person, period)
    bu_adult_count = unit.sum(adult.astype(int), role=BenefitUnit.ADULT)
    _, _, sole_parent, parent = _family_roles(
        person, period, partnered, explicit_bu, adult, bu_adult_count
    )
    linked_children = np.where(
        explicit_bu & adult, unit.sum(dep_child, role=BenefitUnit.CHILD), 0
    )
    derived_children = np.where(
        sole_parent, np.maximum(linked_children, 1), linked_children
    )
    n_children = np.where(raw_children == -1, derived_children, raw_children)

    min_young = float(lim.young_single_minimum_age)
    max_young = float(lim.young_single_maximum_age)
    with np.errstate(invalid="ignore"):
        young_single = (
            ~partnered
            & ~sole_parent
            & (n_children == 0)
            & (age >= min_young)
            & (age <= max_young)
        )
    single_limit = np.where(
        sole_parent | (n_children > 0),
        np.where(
            n_children <= 1,
            float(lim.sole_parent_one_child),
            float(lim.sole_parent_two_or_more_children),
        ),
        np.where(
            young_single,
            float(lim.single_16_or_17_without_children),
            float(lim.single_other_without_children),
        ),
    )
    other_caregiver = np.asarray(
        _period_only_values(
            person, "disability_allowance_not_principal_caregiver", period, False
        ),
        dtype=bool,
    )
    no_limit = other_caregiver & ~partnered & ~sole_parent & (n_children > 0)
    own_limit = np.where(partnered & ~sole_parent, float(lim.partnered), single_limit)
    own_limit = np.where(no_limit, 0.0, own_limit)
    linked_child = explicit_bu & dep_child & (bu_adult_count > 0)
    parent_limit = unit.max(np.where(parent, own_limit, 0.0), role=BenefitUnit.ADULT)
    return np.where(linked_child, parent_limit, own_limit)


def _exact_unmet_weekly_costs(
    expenses: np.ndarray, insurance: np.ndarray, other_assist: np.ndarray
) -> np.ndarray:
    """Compute exact Decimal unmet weekly costs so fully covered claims equal 0."""
    zero = Decimal("0")
    out = np.empty(len(expenses), dtype=np.float64)
    for i in range(len(expenses)):
        e = float(expenses[i])
        ins = float(insurance[i])
        oth = float(other_assist[i])
        if not (np.isfinite(e) and np.isfinite(ins) and np.isfinite(oth)):
            out[i] = np.nan
            continue
        after_ins = max(zero, Decimal(str(e)) - Decimal(str(ins)))
        unmet = max(zero, after_ins - Decimal(str(oth)))
        out[i] = float(unmet)
    return out


def _exact_own_annual_decimals(person, period) -> list[Decimal | None]:
    """Compute each person's derived annual income in exact Decimal (None if non-finite)."""
    tbs_vars = person.simulation.tax_benefit_system.variables
    sources = [
        calculation_amount(entity_values(person, "employment_income", period)),
        calculation_amount(entity_values(person, "self_employment_income", period)),
        calculation_amount(entity_values(person, "investment_income", period)),
        calculation_amount(entity_values(person, "nz_superannuation", period)),
    ]
    if "veterans_pension" in tbs_vars:
        sources.append(
            calculation_amount(entity_values(person, "veterans_pension", period))
        )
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


def _strictly_below_limit(
    inc_sent: np.ndarray,
    raw_inc: np.ndarray,
    derived_annual: list[Decimal | None],
    limit: np.ndarray,
) -> np.ndarray:
    """Exact statutory strict `<` comparison against Schedule 5 Part 3 weekly limits."""
    weeks = Decimal(str(int(WEEKS_IN_YEAR)))
    out = np.zeros(len(limit), dtype=bool)
    for i in range(len(limit)):
        lim_val = float(limit[i])
        if not np.isfinite(lim_val):
            continue
        lim_dec = Decimal(str(lim_val))
        if inc_sent[i]:
            ann_dec = derived_annual[i]
            if ann_dec is not None:
                out[i] = ann_dec < lim_dec * weeks
        else:
            wk_val = float(raw_inc[i])
            if np.isfinite(wk_val):
                out[i] = Decimal(str(wk_val)) < lim_dec
    return out


class disability_allowance_weekly_income_limit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Weekly income limit for Disability Allowance (Sch 5 Pt 3)"
    documentation = (
        "Weekly income threshold under Schedule 5 Part 3 clauses 10-14 of the "
        "Social Security Act 2018 (strict `<` test under s 85(2)(c)(ii)). "
        "Assume a single person with dependent children is their principal "
        "caregiver and thus a sole parent. If disability_allowance_not_principal_caregiver "
        "applies, no item fits. The other reading is item 11, $870. "
        "Zero means no applicable limit, so only a main benefit qualifies. "
        "For a married sole parent living apart, use the specific item 13 or "
        "14 instead of item 12, which is $323.60 or $271.52 higher. Living "
        "with the linked partner keeps item 12. Without households, everyone "
        "counts as living together. A linked spouse's income still "
        "counts under s 85(2)(c)(ii). If MSD regards the person as single under "
        "s 8(2), omit has_partner and exclude the spouse's income. Linked "
        "children inherit the parent or guardian's limit. Before 1 April 2026 "
        "the limit is zero."
    )
    reference = SCH5_PT3
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        return _weekly_income_limit_f64(person, period, parameters)


class disability_allowance_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for disability_allowance"
    unit = NZD


class disability_allowance_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether disability_allowance has a partial per-person override"


class disability_allowance(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Disability Allowance"
    documentation = (
        "52 times the weekly Disability Allowance payable under sections "
        "84-88, Schedule 3 clause 19, Schedule 4 Part 9 clause 2, and "
        "Schedule 5 Part 3 of the Social Security Act 2018 (effective from "
        "1 April 2026 under SL 2026/36). Link dependent children to a parent "
        "or guardian in benefit_units. Following MSD and the family limits, "
        "s 85(1B) claims use the parent's income. Using the child's often nil income "
        "could pay up to $82.85 weekly per child even above the family limit. "
        "A sole parent living apart supplies the child's limit, waiver and "
        "entered total. Otherwise all adults count. Derived annual income "
        "always includes all adults in the unit. Each child has a separate cap. "
        "We read MSD's dependent partner waiver as covering a linked partner "
        "in the same household without their own NZ Super or veteran's pension. "
        "A broader reading would cover every linked partner. For a partner with "
        "a veteran's pension, also set "
        "jobseeker_partner_has_super_or_veterans_pension on the Jobseeker "
        "recipient. Enter special "
        "cases under regulations 50 and 51 through "
        "disability_allowance_eligible_disability. The model omits partial "
        "years and the section 89 special disability allowance. "
        "Non-taxable under Income Tax Act 2007 section CW 33. Earlier periods "
        "return 0."
    )
    reference = (SSA + "DLM6783280.html", SCH4_PT9, SCH5_PT3)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        # An entered amount stands, and only the others are worked out.
        entered, amounts = entered_amounts(person, "disability_allowance", period)
        p = parameters(period).gov.msd.disability_allowance.payment_rates
        expenses = calculation_amount(
            _period_only_values(
                person, "disability_allowance_weekly_expenses", period, 0.0
            )
        )
        insurance = calculation_amount(
            _period_only_values(
                person, "disability_allowance_weekly_insurance_reduction", period, 0.0
            )
        )
        other_assist = calculation_amount(
            _period_only_values(
                person, "disability_allowance_weekly_other_assistance", period, 0.0
            )
        )
        s87_red = calculation_amount(
            _period_only_values(
                person, "disability_allowance_section_87_weekly_reduction", period, 0.0
            )
        )
        # Nobody checks the costs of a person whose allowance is entered.
        expenses, insurance, other_assist, s87_red = (
            np.where(entered, 0.0, cost)
            for cost in (expenses, insurance, other_assist, s87_red)
        )
        _validate_nonneg_weekly(expenses, "disability_allowance_weekly_expenses")
        _validate_nonneg_weekly(
            insurance, "disability_allowance_weekly_insurance_reduction"
        )
        _validate_nonneg_weekly(
            other_assist, "disability_allowance_weekly_other_assistance"
        )
        _validate_nonneg_weekly(
            s87_red, "disability_allowance_section_87_weekly_reduction"
        )

        raw_inc = calculation_amount(
            _period_only_values(
                person, "disability_allowance_weekly_assessable_income", period, -1.0
            )
        )
        with np.errstate(invalid="ignore"):
            inc_sent = raw_inc == -1.0
            if np.any(~inc_sent & (raw_inc < 0.0)):
                raise ValueError(
                    "disability_allowance_weekly_assessable_income must be "
                    "non-negative or -1 to derive from annual income."
                )

        eligible_med = np.asarray(
            _period_only_values(
                person, "disability_allowance_eligible_disability", period, False
            ),
            dtype=bool,
        )
        excluded_s86 = np.asarray(
            _period_only_values(
                person, "disability_allowance_expenses_excluded_s86", period, False
            ),
            dtype=bool,
        )
        unmet = _exact_unmet_weekly_costs(expenses, insurance, other_assist)
        with np.errstate(invalid="ignore"):
            finite_costs = np.isfinite(unmet) & np.isfinite(s87_red)
            active = eligible_med & ~excluded_s86 & finite_costs & (unmet > 0.0)
        active &= ~entered
        if not np.any(active):
            return amounts

        on_main = _receives_main_benefit(person, period)
        partnered = _partnered(person, period)
        explicit_bu = np.asarray(
            entity_values(person, "benefit_unit_is_explicit", ETERNITY), dtype=bool
        )
        unit = person.benefit_unit
        adult = person.has_role(BenefitUnit.ADULT)
        dep_child, needs_parent = _child_masks(person, period)
        bu_adult_count = unit.sum(adult.astype(int), role=BenefitUnit.ADULT)
        linked_child = explicit_bu & dep_child & (bu_adult_count > 0)

        with_partner, together, _, parent = _family_roles(
            person, period, partnered, explicit_bu, adult, bu_adult_count
        )
        parent_entry = parent & ~inc_sent
        bu_adult_has_ov = unit.sum(parent_entry.astype(int), role=BenefitUnit.ADULT) > 0
        bu_adult_ov_val = unit.max(
            np.where(parent_entry, raw_inc, 0.0), role=BenefitUnit.ADULT
        )
        inherit_parent_ov = linked_child & inc_sent & bu_adult_has_ov
        eff_inc_sent = np.where(inherit_parent_ov, False, inc_sent)
        eff_raw_inc = np.where(inherit_parent_ov, bu_adult_ov_val, raw_inc)

        def partner_sum(values):
            return unit.sum(values, role=BenefitUnit.ADULT) - values

        has_vp = np.asarray(
            _period_only_values(person, "receiving_veterans_pension", period, False),
            dtype=bool,
        )
        has_super = entity_values(person, "nz_superannuation", period) > 0
        partner_on_main = (
            together & ~has_super & ~has_vp & (partner_sum(on_main.astype(int)) > 0)
        )
        bu_adult_on_main = (
            unit.sum((parent & on_main).astype(int), role=BenefitUnit.ADULT) > 0
        )
        income_test_exempt = on_main | np.where(
            linked_child, bu_adult_on_main, partner_on_main
        )

        tested = active & ~income_test_exempt
        if np.any(tested & needs_parent & ~partnered & ~linked_child & inc_sent):
            raise ValueError(
                "List the child in children of a benefit_units entry with their "
                "parent or guardian, set is_financially_independent for an independent "
                "16- or 17-year-old, or enter disability_allowance_weekly_assessable_income "
                "for a child who is nobody's dependent (e.g. section 363 payments)."
            )
        if np.any(tested & linked_child & ~inc_sent):
            raise ValueError(
                "Enter the parents' total disability_allowance_weekly_assessable_income "
                "on the parent instead of the linked child."
            )

        unlinked_partnered_adult = partnered & ~with_partner
        bu_adult_unlinked_partnered = (
            unit.sum(
                np.where(adult, unlinked_partnered_adult.astype(int), 0),
                role=BenefitUnit.ADULT,
            )
            > 0
        )
        unlinked_needs_inc = (
            active
            & ~income_test_exempt
            & eff_inc_sent
            & np.where(
                linked_child, bu_adult_unlinked_partnered, unlinked_partnered_adult
            )
        )
        if np.any(unlinked_needs_inc):
            raise ValueError(
                "Partnered Disability Allowance without a linked partner or main "
                "benefit requires an explicit disability_allowance_weekly_assessable_income."
            )

        tbs_vars = person.simulation.tax_benefit_system.variables

        vp_unmodelled = "veterans_pension" not in tbs_vars
        if vp_unmodelled:
            partner_has_vp = with_partner & (partner_sum(has_vp.astype(int)) > 0)
            bu_adult_has_vp = (
                unit.sum(np.where(adult, has_vp.astype(int), 0), role=BenefitUnit.ADULT)
                > 0
            )
            vp_needs_inc = (
                active
                & ~income_test_exempt
                & eff_inc_sent
                & np.where(linked_child, bu_adult_has_vp, has_vp | partner_has_vp)
            )
            if np.any(vp_needs_inc):
                raise ValueError(
                    "Disability Allowance for a Veteran's Pension recipient without "
                    "a main benefit requires an explicit "
                    "disability_allowance_weekly_assessable_income."
                )

        # Derive combined annual income in exact Decimal to preserve cents
        # across multi-source income sums and partner/parent aggregation.
        own_decimals = _exact_own_annual_decimals(person, period)
        bu_ids = unit.members_entity_id
        zero = Decimal("0")
        derived_annual: list[Decimal | None] = []
        for i in range(person.count):
            if linked_child[i] or with_partner[i]:
                total = zero
                finite = True
                for j in range(person.count):
                    if adult[j] and bu_ids[j] == bu_ids[i]:
                        val = own_decimals[j]
                        if val is None:
                            finite = False
                            break
                        total += val
                derived_annual.append(total if finite else None)
            else:
                derived_annual.append(own_decimals[i])

        limit = _weekly_income_limit_f64(person, period, parameters)
        below_limit = _strictly_below_limit(
            eff_inc_sent, eff_raw_inc, derived_annual, limit
        )
        income_ok = income_test_exempt | below_limit
        with np.errstate(invalid="ignore"):
            max_rate = float(p.rates.disability_allowance_maximum_weekly)
            before_s87 = np.minimum(unmet, max_rate)
            weekly = np.where(
                active & income_ok,
                np.fmax(0.0, before_s87 - s87_red),
                0.0,
            )
        return np.where(entered, amounts, weekly * WEEKS_IN_YEAR)

    formula_2026_04_01._supports_partial_override_relocation = True


class receiving_child_disability_allowance(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving Child Disability Allowance (SSA 2018 ss 78-83)"
    documentation = (
        "Whether the caregiver receives Child Disability Allowance for one "
        "qualifying seriously disabled dependent child under sections 78-83 "
        "of the Social Security Act 2018. For caregivers with multiple "
        "qualifying children, set child_disability_allowance_qualifying_children. "
        "Period-specific."
    )
    reference = SSA + "DLM6783267.html"


class child_disability_allowance_qualifying_children(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Number of qualifying children for Child Disability Allowance"
    documentation = (
        "Count of dependent children with serious disabilities for whom the "
        "caregiver qualifies for Child Disability Allowance (sections 78-83, "
        "net of section 83 exclusions). Overrides receiving_child_disability_allowance "
        "when positive. The section 83 flag only applies to the single child "
        "of receiving_child_disability_allowance. For two children with one "
        "excluded, enter 1 and omit the flag. Period-specific."
    )
    reference = (SSA + "DLM6783267.html", SCH4_PT9)


class child_disability_allowance_excluded_s83(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Child Disability Allowance excluded under section 83"
    documentation = (
        "Whether Child Disability Allowance is excluded under section 83 "
        "(e.g. child receives another non-exempt SSA benefit, non-children's "
        "Veteran's Support pension, or ACC weekly compensation). "
        "Use only for the single child of receiving_child_disability_allowance. "
        "The qualifying count already excludes these children. For two children "
        "with one excluded, enter 1 and omit the flag. Period-specific."
    )
    reference = SSA + "DLM6783276.html"


class child_disability_allowance_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for child_disability_allowance"
    unit = NZD


class child_disability_allowance_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether child_disability_allowance has a partial per-person override"


class child_disability_allowance(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Child Disability Allowance"
    documentation = (
        "52 times the weekly Child Disability Allowance ($62.43/wk per "
        "qualifying child from 1 April 2026 under SL 2026/36) payable under "
        "sections 78-83 and Schedule 4 Part 9 clause 1 of the Social Security "
        "Act 2018. Non-income-tested and non-taxable under Income Tax Act "
        "2007 section CW 33. Only full 52-week years are modelled. Earlier "
        "periods return 0."
    )
    reference = (SSA + "DLM6783267.html", SCH4_PT9)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        name = "child_disability_allowance"
        entered, amounts = entered_amounts(person, name, period)
        p = parameters(period).gov.msd.disability_allowance.payment_rates
        raw_count = np.asarray(
            _period_only_values(
                person, "child_disability_allowance_qualifying_children", period, 0
            ),
            dtype=np.int64,
        )
        if np.any((raw_count < 0) & ~entered):
            raise ValueError(
                "child_disability_allowance_qualifying_children must be non-negative."
            )
        flag = np.asarray(
            _period_only_values(
                person, "receiving_child_disability_allowance", period, False
            ),
            dtype=bool,
        )
        excluded = np.asarray(
            _period_only_values(
                person, "child_disability_allowance_excluded_s83", period, False
            ),
            dtype=bool,
        )
        if np.any((raw_count > 0) & excluded & ~entered):
            raise ValueError(
                "child_disability_allowance_qualifying_children already excludes "
                "ineligible children. Omit child_disability_allowance_excluded_s83."
            )
        n_qualifying = np.where(
            excluded, 0, np.where(raw_count > 0, raw_count, flag.astype(np.int64))
        )
        rate = float(p.rates.child_disability_allowance_weekly)
        payment = n_qualifying.astype(np.float64) * rate * WEEKS_IN_YEAR
        return np.where(entered, amounts, payment)

    formula_2026_04_01._supports_partial_override_relocation = True

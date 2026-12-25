"""Youth Payment and Young Parent Payment (Social Security Act 2018, ss 49, 54, 56 and 61, Sch 4 Pt 6)."""

from decimal import ROUND_FLOOR, Decimal

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import care_payment_children, entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SECTION_49 = SSA + "DLM6783203.html"
SECTION_54 = SSA + "DLM6783215.html"
SECTION_56 = SSA + "DLM6783219.html"
SECTION_61 = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/"
SCH4_PT6 = SSA + "DLM6784867.html"
DEPENDENT_CHILD_AGE_LIMIT = 18.0

GRANT_NOTES = (
    "The grant stands for MSD's decision. The model doesn't test whether the "
    "person is study ready, residence, the parental support gap, whether the "
    "person has been in a relationship, or a grant on the ground of hardship. "
    "A partner rules out both payments if they receive Jobseeker Support, an "
    "emergency benefit, a Supported Living Payment for their own health, or "
    "NZ Superannuation or a veteran's pension at some couple rates (sections "
    "49, 56 and 169). Nobody can have two main benefits (section 18). Don't "
    "enter such grants together. The model has no rate before 1 April 2026: "
    "a grant for an earlier period pays $0 and changes no other result. "
)
PAYMENT_NOTES = (
    "The amount is the basic weekly rate after the income test, times "
    "youth_payment_weeks_payable. The rates start on 1 April 2026 (SL "
    "2026/36). The extra $10 a week for education, for budgeting and (Young "
    "Parent Payment only) for parenting education are left out (sections 55 "
    "and 62): up to $1,040 a year with a Youth Payment and $1,560 with a Young "
    "Parent Payment.\n\n"
    "Income test: nothing is payable when weekly income without child support "
    "is over $334.70, or a couple's over $384.70. Otherwise each whole dollar "
    "of income over $284.70, child support included, takes off $1 for a single "
    "person and 50 cents from each recipient in a couple. The $284.70 comes "
    "off a couple's income once, as in MSD's examples. Clause 12A can also be "
    "read to take it off child support a second time, which would pay each "
    "recipient up to $142.35 a week more. Part-dollars over $284.70 are "
    "dropped, as MSD does. Counting them would take off less than $1 a week "
    "more. Two adults linked in one benefit unit are a couple when either one "
    "has has_partner.\n\n"
    "Limits: the rate goes by the situation on 31 March for the whole year. "
    "The year's income is spread over 52 weeks unless a weekly income is "
    "entered. The payment and its tax count as income for the tax credits. A "
    "payment for part of the year stops the In-Work Tax Credit for the whole "
    "year unless in_work_tax_credit_first_day or in_work_tax_credit_last_day "
    "is given, the independent earner tax credit unless "
    "independent_earner_tax_credit_credit_period_months is given, and the "
    "Minimum Family Tax Credit in every case. It brings the Winter Energy "
    "Payment for the whole winter (1 May to 1 October). If it covered none of "
    "the winter, set winter_energy_payment_qualifying_benefit_status to "
    "NOT_PAYABLE. Student loan repayments and the Accommodation Supplement "
    "don't read this payment. For the supplement, set "
    "accommodation_supplement_beneficiary_status and "
    "accommodation_supplement_assessed_weekly_base_rate.\n\n"
    "For a period before 1 April 2026, enter the payment itself. From 1 April "
    "2022 an entered amount is taxed and counts for other help as a "
    "calculated one does. An amount entered for one person sets the payment "
    "of everybody else in the run to $0, so enter it for everybody."
)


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
        "Whether MSD granted the person a Youth Payment under section 49 of "
        "the Social Security Act 2018 (aged 16 or 17, study ready, without "
        "dependent children). " + GRANT_NOTES + "The payment is $0 for a person "
        "with a dependent child: one that youth_payment_has_dependent_child "
        "reports, or a linked child under 18 for whom no care payment is made: "
        "neither wff_care_payment_child nor an amount of orphans_benefit or "
        "unsupported_childs_benefit, which the model pays only with a carer of "
        "18 or over in the benefit unit. "
        "For a linked child with such an amount, this grant decides. Section 49 read with Schedule 2 counts "
        "such a child, so MSD wouldn't grant their carer a Youth Payment, while "
        "MSD's page on dependent children for the Young Parent Payment leaves "
        "the child out. Leave this input false if MSD didn't grant the payment. "
        "Period-specific."
    )
    reference = SECTION_49


class receiving_young_parent_payment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving Young Parent Payment (SSA 2018 s 56)"
    documentation = (
        "Whether MSD granted the person a Young Parent Payment under section 56 "
        "of the Social Security Act 2018 (aged 16 to 19, study ready, parent or "
        "step-parent of a dependent child). " + GRANT_NOTES + "If both grants "
        "are given, the model pays only this one. Period-specific."
    )
    reference = SECTION_56


class youth_payment_weeks_payable(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Weeks of the tax year for which the YP or YPP is payable"
    documentation = (
        "Weeks of the tax year, from 0 to 52, for which the granted Youth "
        "Payment or Young Parent Payment is payable, before the income test. "
        "One day is a seventh of a week. -1 means that no weeks are given. The "
        "payment is then for 52 weeks, and a person above the highest age (17 "
        "for the Youth Payment, 19 for the Young Parent Payment) raises an "
        "error, because the model can't know whether their payment stopped on "
        "the birthday or went on. Sections 54 and 61 carry a payment on after "
        "the 18th or 20th birthday. One that began less than 6 months before "
        "the birthday goes on until 6 months after it began. For a person who "
        "is continuing in a course, it goes on until the course ends, or until "
        "the following 31 March for school or a course that ends in December. "
        "The later date counts. A pupil who turns 18 in June and stays at "
        "school has 52 weeks. When weeks are given, the highest age isn't "
        "tested. Period-specific."
    )
    reference = (SECTION_54, SECTION_61)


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
        "The rate goes by the age on 31 March for the whole year, so a "
        "recipient who turns 18 in the year gets the item 3 rate throughout. "
        "That is $220.66 too much for each week before the birthday, at most "
        "$11,474.32. Period-specific."
    )
    reference = SCH4_PT6


class youth_payment_has_dependent_child(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Has dependent child for Schedule 4 Part 6 rates"
    documentation = (
        "Whether the young person has a dependent child of their own for "
        "Schedule 4 Part 6 (excluding children covered by Orphan's Benefit or "
        "Unsupported Child's Benefit under clause 6), in addition to any "
        "qualifying linked child in an explicit benefit unit. A partner's flag "
        "changes nothing for this person. A linked child is taken as the "
        "recipient's own, because the model can't tell whose child it is. If "
        "the child depends only on the partner, we read clause 4 ($316.97) as "
        "the Young Parent Payment's rate, because section 56(2) treats the "
        "child as the young person's only for having the payment. The model "
        "then pays clause 5 ($334.70), $17.73 a week more. MSD's rate table "
        "prints $334.70 for every couple. The Youth Payment is $0 beside such "
        "a linked child. Period-specific."
    )
    reference = (SCH4_PT6, SECTION_56)


class youth_payment_weekly_income_excluding_child_support(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Weekly assessable income excluding child support for YP/YPP (Sch 4 Pt 6)"
    documentation = (
        "Weekly income before tax, excluding information share child support "
        "payments, for Schedule 4 Part 6 clauses 11 and 12. For a person with a "
        "partner it is always the couple's total, so if both have a grant, "
        "enter the same total on both. -1 divides the year's employment, "
        "self-employment and investment income and paid_parental_leave "
        "(Schedule 3 clause 6(e)), plus a linked partner's, by 52. If the payment is for fewer weeks, enter the weekly income of "
        "those weeks here. Required for a recipient whose partner isn't "
        "linked. Period-specific."
    )
    reference = SCH4_PT6
    unit = NZD


class youth_payment_weekly_child_support_payments(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly information share child support payments for YP/YPP (cls 11A-12B)"
    documentation = (
        "Weekly information share child support payments, assessed under "
        "Schedule 4 Part 6 clauses 11A and 11B (single) or 12A and 12B "
        "(couple). The model adds up the entries of two linked partners, so "
        "each enters what they receive themselves, and a joint amount goes on "
        "one of them. A person whose partner isn't linked enters the couple's "
        "total. Period-specific."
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
        "Weekly personal earnings of the young person that go on childcare and "
        "that MSD leaves out under Schedule 4 Part 6 clause 13, up to $20. "
        "Applies to the Young Parent Payment only. When the model works out "
        "the weekly income, it leaves out no more than the person's own "
        "employment and self-employment income a week: interest and a "
        "partner's pay don't count. When "
        "youth_payment_weekly_income_excluding_child_support is entered, the "
        "model doesn't know the earnings and takes this amount as entered, so "
        "it must be earnings of the young person. Period-specific."
    )
    reference = SCH4_PT6
    unit = NZD


def _exact_annual_decimals(person, names, period) -> list[Decimal | None]:
    """Add up each person's named annual incomes above 0 in exact Decimal."""
    sources = [calculation_amount(entity_values(person, n, period)) for n in names]
    out: list[Decimal | None] = []
    for i in range(person.count):
        total = Decimal("0")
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
    """Compute the year's Youth Payment or Young Parent Payment."""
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

    min_age = float(p.eligibility.youth_minimum_age)
    yp_max_age = float(p.eligibility.youth_maximum_age)
    max_age = float(p.eligibility.young_parent_maximum_age) if want_ypp else yp_max_age
    age = np.asarray(entity_values(person, "age", period), dtype=np.float64)

    # Sections 54 and 61 can carry a payment on after the 18th or 20th birthday.
    weeks_in = calculation_amount(
        _period_only_values(person, "youth_payment_weeks_payable", period, -1.0)
    )
    with np.errstate(invalid="ignore"):
        weeks_given = weeks_in != -1.0
        weeks_valid = (weeks_in >= 0.0) & (weeks_in <= WEEKS_IN_YEAR)
        above_max_age = np.isfinite(age) & (age > max_age)
    if np.any(flag & weeks_given & ~weeks_valid):
        raise ValueError(
            "youth_payment_weeks_payable must be from 0 to 52, or -1 when no "
            "weeks are given."
        )
    if np.any(flag & above_max_age & ~weeks_given):
        payment = "young_parent_payment" if want_ypp else "youth_payment"
        raise ValueError(
            f"{payment} for a person older than {max_age:.0f} requires "
            "youth_payment_weeks_payable: the weeks of the tax year for which "
            "the payment was payable."
        )
    # Weeks entered for a person without the grant change nothing.
    weeks_payable = np.where(flag & weeks_given, weeks_in, float(WEEKS_IN_YEAR))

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
    partnered = partnered | with_partner

    # Schedule 4 Part 6 clause 6 leaves out a child for whom an Orphan's Benefit
    # or Unsupported Child's Benefit is being paid, and Schedule 2 a child with a
    # section 363 payment.
    fin_indep = np.asarray(
        entity_values(person, "is_financially_independent", period), dtype=bool
    )
    excl_care = np.asarray(care_payment_children(person, period), dtype=bool)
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

    with np.errstate(invalid="ignore"):
        eligible = flag & np.isfinite(age) & (age >= min_age)
    if not want_ypp:
        # Section 49(c): a Youth Payment recipient has no dependent children.
        eligible &= ~has_child_part6
    if not np.any(eligible):
        return np.zeros(person.count, dtype=np.float64)

    unlinked_partner = eligible & partnered & ~with_partner & inc_sent
    if np.any(unlinked_partner):
        raise ValueError(
            "Partnered Youth Payment or Young Parent Payment without a linked "
            "partner requires an explicit "
            "youth_payment_weekly_income_excluding_child_support."
        )

    earnings = ("employment_income", "self_employment_income")
    sources = (*earnings, "investment_income")
    # Schedule 3 clause 6(e) counts parental leave payments. They are read only
    # if they are given, because their formula refuses a period from 1 April.
    if any(
        _has_recorded_explicit_input(person, name, period)
        for name in ("paid_parental_leave_eligible", "paid_parental_leave")
    ):
        sources += ("paid_parental_leave",)
    own_decimals = _exact_annual_decimals(person, sources, period)
    own_earnings = _exact_annual_decimals(person, earnings, period)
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
            if inc_sent[i]:
                # Finite here: a non-finite income has already ended this turn.
                disregard = min(disregard, own_earnings[i] / weeks)
        else:
            disregard = zero

        counted_non_cs = max(zero, wk_non_cs - disregard)

        # Subpart 4 income test. The cut-off compares exact amounts. The
        # threshold comes off once (cls 11 and 11A, 12 and 12A), and only whole
        # dollars over it count, as in MSD's examples.
        threshold, cutout, rate = (
            (p_thr, p_cut, p_rate) if partnered[i] else (s_thr, s_cut, s_rate)
        )
        if counted_non_cs > cutout:
            continue
        excess = max(zero, counted_non_cs + wk_cs - threshold)
        reduction = rate * excess.to_integral_value(rounding=ROUND_FLOOR)

        weekly_out[i] = float(max(zero, base_rate - reduction))

    return weekly_out * weeks_payable


class youth_payment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Youth Payment"
    documentation = (
        "Youth Payment for the tax year under section 49 and Schedule 4 Part 6 "
        "of the Social Security Act 2018, net of tax, for a person that "
        "receiving_youth_payment marks as a recipient.\n\n" + PAYMENT_NOTES
    )
    reference = (SECTION_49, SECTION_54, SCH4_PT6)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        return _yp_ypp_payment(person, period, parameters, want_ypp=False)


class young_parent_payment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Young Parent Payment"
    documentation = (
        "Young Parent Payment for the tax year under section 56 and Schedule 4 "
        "Part 6 of the Social Security Act 2018, net of tax, for a person that "
        "receiving_young_parent_payment marks as a recipient. Up to $20 a week "
        "of the person's own earnings spent on childcare can be left out of "
        "their income (clause 13).\n\n" + PAYMENT_NOTES
    )
    reference = (SECTION_56, SECTION_61, SCH4_PT6)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        return _yp_ypp_payment(person, period, parameters, want_ypp=True)

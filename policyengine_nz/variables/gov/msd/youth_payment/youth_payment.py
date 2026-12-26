"""Youth Payment and Young Parent Payment (Social Security Act 2018, ss 49, 54, 56 and 61, Sch 4 Pt 6)."""

from datetime import date
from decimal import ROUND_FLOOR, Decimal

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    entered_amounts,
    has_explicit_input,
)
from policyengine_nz.working_for_families import (
    EIGHTEEN_YEARS,
    SIXTEEN_YEARS,
    add_months,
    birth_dates,
    care_payment_children,
    entity_values,
    tax_year,
)

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SECTION_49 = SSA + "DLM6783203.html"
SECTION_54 = SSA + "DLM6783215.html"
SECTION_56 = SSA + "DLM6783219.html"
SECTION_61 = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/"
SCH4_PT6 = SSA + "DLM6784867.html"
DEPENDENT_CHILD_AGE_LIMIT = 18.0
INDEPENDENCE_AGE = 16
FIRST_RATES = date(2026, 4, 1)
AMOUNTS = ("youth_payment", "young_parent_payment")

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
    "recipient up to $142.50 a week more. Part-dollars over $284.70 are "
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
    "NOT_PAYABLE. The Accommodation Supplement goes by 1 January and treats "
    "the person as a beneficiary then. If the payment wasn't payable then, set "
    "accommodation_supplement_beneficiary_status to NON_BENEFICIARY. A "
    "partner's Jobseeker Support or Supported Living Payment counts this grant "
    "as a main benefit for the whole year, whatever its amount, unless its "
    "weeks are 0.\n\n"
    "A teenager's own payment ends their parent's help for the whole year if it "
    "is above $0 and covers more than half of the days on which they are 16 or "
    "17. Otherwise it changes nothing for the parent. Take a single parent on "
    "Supported Living Payment with a teenager who is 17 all year. If the "
    "teenager's payment is for 26 weeks, the model pays the parent $30,261.92, "
    "and counting by weeks gives $26,170.56. If it is for 27 weeks, the model "
    "pays $22,079.20, and counting by weeks gives $26,013.20. With such a "
    "payment, a person who turns 18 in the year is no child for the days "
    "before the birthday either. "
    "The weeks of a Youth Payment then all count as weeks at 16 or 17, and "
    "those of a Young Parent Payment as weeks after the birthday first. For the "
    "tax credits, wff_child_last_day gives the exact days. For Supported Living "
    "Payment, enter the exact amount in "
    "supported_living_payment_partial_override and set "
    "supported_living_payment_has_partial_override. "
    "jobseeker_dependent_child_status, "
    "winter_energy_payment_dependent_child_status and "
    "accommodation_supplement_dependent_children only choose which rate holds "
    "for the whole year. Supported Living Payment reads the last one too.\n\n"
    "A teenager with has_partner is not single, so Schedule 2 counts them as no "
    "child. The benefits still count one whose own payment is $0 or covers no "
    "more than half of those days. Working for Families and the rates rebate "
    "don't.\n\n"
    "For a period before 1 April 2026, enter the payment itself. From 1 April "
    "2022 an entered amount is taxed and counts for other help as a "
    "calculated one does, but the Accommodation Supplement then also needs "
    "accommodation_supplement_assessed_weekly_base_rate. An amount entered for "
    "one person replaces only their own payment."
)


def _period_only_values(person, name: str, period, default):
    """Read an input only if explicitly supplied for `period` (no auto carry-over)."""
    if not has_explicit_input(person, name, period):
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
        "are given, the model pays only this one. Enter a young parent and "
        "their child as their own benefit unit and family, apart from the "
        "grandparent's. Otherwise the model counts the baby as the "
        "grandparent's child, which Schedule 2 rules out ('dependent child' "
        "(a)(iii)). Period-specific."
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
        "One day is a seventh of a week. 52 stands for the whole year. -1 means that no weeks are given. The "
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


def _entered_payment(person, period) -> np.ndarray:
    """Return True for people with an entered positive amount of either payment."""
    held = np.zeros(person.count, dtype=bool)
    for name in AMOUNTS:
        entered, amounts = entered_amounts(person, name, period)
        with np.errstate(invalid="ignore"):
            held |= entered & np.isfinite(amounts) & (amounts > 0.0)
    return held


def _grants(person, period) -> tuple[np.ndarray, np.ndarray]:
    """Return who has a Youth Payment and who has a Young Parent Payment grant.

    With both grants, only the Young Parent Payment counts.
    """
    yp, ypp = (
        np.asarray(_period_only_values(person, name, period, False), dtype=bool)
        for name in ("receiving_youth_payment", "receiving_young_parent_payment")
    )
    return yp & ~ypp, ypp


def _explicit_couple(person, period, partnered):
    """Two adult partners in an explicit unit, with either reporting the link."""
    adult = person.has_role(BenefitUnit.ADULT)
    unit = person.benefit_unit
    return (
        entity_values(person, "benefit_unit_is_explicit", ETERNITY)
        & adult
        & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
        & unit.any(partnered, role=BenefitUnit.ADULT)
    )


def partnered_with_youth_grant(person, period, youth):
    """Extend the other benefits' own partner flag only for a youth couple."""
    partnered = entity_values(person, "has_partner", period)
    if not np.any(youth):
        return partnered
    return partnered | (
        _explicit_couple(person, period, partnered)
        & person.benefit_unit.any(youth, role=BenefitUnit.ADULT)
    )


def _own_context(person, period) -> dict:
    """Return a person's own age and statuses, without anybody linked to them.

    Only an adult can have a linked partner or child, so for a member in the
    child role this is everything.
    """
    nobody = np.zeros(person.count, dtype=bool)
    return {
        "age": np.asarray(entity_values(person, "age", period), dtype=np.float64),
        "adult": person.has_role(BenefitUnit.ADULT),
        "partnered": np.asarray(
            entity_values(person, "has_partner", period), dtype=bool
        ),
        "with_partner": nobody,
        "has_child": np.asarray(
            _period_only_values(
                person, "youth_payment_has_dependent_child", period, False
            ),
            dtype=bool,
        ),
        "only_excluded_child": nobody,
    }


def _family_context(person, period) -> dict:
    """Add the linked partner and the dependent children to the own context.

    This reads no other main benefit, because Jobseeker Support and Supported
    Living Payment read the grants.
    """
    own = _own_context(person, period)
    age, adult = own["age"], own["adult"]
    explicit_bu = np.asarray(
        entity_values(person, "benefit_unit_is_explicit", ETERNITY), dtype=bool
    )
    unit = person.benefit_unit
    with_partner = _explicit_couple(person, period, own["partnered"])
    # Schedule 4 Part 6 clause 6 leaves out a child for whom an Orphan's Benefit
    # or Unsupported Child's Benefit is being paid, and Schedule 2 a child with a
    # section 363 payment.
    excl_care = np.asarray(care_payment_children(person, period), dtype=bool)
    with np.errstate(invalid="ignore"):
        dep_child_any = (
            person.has_role(BenefitUnit.CHILD)
            & np.isfinite(age)
            & (age >= 0.0)
            & (age < DEPENDENT_CHILD_AGE_LIMIT)
            & ~independent_from_16(person, period)
        )

    def linked(children):
        count = unit.sum(children.astype(int), role=BenefitUnit.CHILD)
        return explicit_bu & adult & (count > 0)

    linked_child_part6 = linked(dep_child_any & ~excl_care)
    return {
        **own,
        "partnered": own["partnered"] | with_partner,
        "with_partner": with_partner,
        "has_child": own["has_child"] | linked_child_part6,
        "only_excluded_child": linked(dep_child_any)
        & ~linked_child_part6
        & ~own["has_child"],
    }


def _checked_weeks(person, period, p, flag, want_ypp):
    """Weeks on an age-eligible grant, before the child and income tests."""
    if not np.any(flag):
        return np.zeros(person.count, dtype=np.float64)
    max_age = float(
        p.eligibility.young_parent_maximum_age
        if want_ypp
        else p.eligibility.youth_maximum_age
    )
    age = entity_values(person, "age", period)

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
    with np.errstate(invalid="ignore"):
        eligible = (
            flag & np.isfinite(age) & (age >= float(p.eligibility.youth_minimum_age))
        )
    return np.where(eligible, np.where(weeks_given, weeks_in, WEEKS_IN_YEAR), 0.0)


def _maximum_weekly_rate(person, period, p, ctx, partnered, want_ypp) -> np.ndarray:
    """Return the Schedule 4 Part 6 weekly rate (clauses 1 to 5) before income."""
    r = p.rates
    # A Young Parent Payment grant without a linked child still stands for a
    # child, unless clause 6 leaves out the only linked one.
    with_child = ctx["has_child"] | (want_ypp & ~ctx["only_excluded_child"])
    living_with_parent = np.asarray(
        _period_only_values(
            person, "youth_payment_living_with_or_supported_by_parent", period, False
        ),
        dtype=bool,
    )
    with np.errstate(invalid="ignore"):
        supported = (
            living_with_parent
            & (ctx["age"] >= float(p.eligibility.youth_minimum_age))
            & (ctx["age"] <= float(p.eligibility.youth_maximum_age))
        )
    return np.where(
        partnered,
        np.where(
            with_child, float(r.partnered_with_child), float(r.partnered_no_children)
        ),
        np.where(
            with_child,
            np.where(
                supported,
                float(r.single_supported_with_child),
                float(r.single_other_with_child),
            ),
            float(r.single_no_children),
        ),
    )


def _year_days(period):
    """Return the year's first day and the day after its last one.

    A period from 1 January stands for the tax year, and any other for itself.
    """
    first = period.start.date
    if (first.month, first.day) == (1, 1):
        return tax_year(period)
    return (
        np.datetime64(first, "D"),
        np.datetime64(period.stop.date, "D") + np.timedelta64(1, "D"),
    )


def _covers_most_days_at_16_or_17(person, period, want_ypp: bool) -> np.ndarray:
    """Whether the weeks are more than half of the year's days at 16 or 17.

    The model knows how many weeks were payable, and not which. A Youth Payment
    always starts before the 18th birthday. A Young Parent Payment can start
    after it, so its weeks are taken to fall after the birthday first.
    """
    first, end = _year_days(period)
    birth = birth_dates(
        entity_values(person, "child_birth_date", period),
        entity_values(person, "age", period),
        first,
    )
    sixteenth, eighteenth = (
        np.clip(add_months(birth, months), first, end)
        for months in (SIXTEEN_YEARS, EIGHTEEN_YEARS)
    )
    weeks = _period_only_values(person, "youth_payment_weeks_payable", period, -1.0)
    with np.errstate(invalid="ignore"):
        # Core stores the weeks in 32 bits, so 16 days can come back as a little
        # more than 16.
        days = 7 * weeks.astype(np.float64)
        whole = np.round(days)
        days = np.where(np.abs(days - whole) <= 7 * np.spacing(weeks), whole, days)
        # No weeks given, or all 52, stand for the whole year.
        whole_year = (weeks == -1.0) | (weeks >= WEEKS_IN_YEAR)
    days = np.where(whole_year, (end - first).astype(int), days)
    if want_ypp:
        days = days - (end - eighteenth).astype(int)
    return 2 * days > (eighteenth - sixteenth).astype(int)


def _paid_for_most_days(person, period, payments) -> np.ndarray:
    """Whether an amount of the two payments makes a person of 16 or 17 independent.

    For a whole year, it has to be above $0 and to cover more than half of the
    days on which they are 16 or 17. Somebody who turned 18 in the year was no
    child before the birthday either.
    """
    of_age = entity_values(person, "age", period) >= INDEPENDENCE_AGE
    independent = np.zeros(person.count, dtype=bool)
    for want_ypp, amounts in zip((False, True), payments):
        with np.errstate(invalid="ignore"):
            paid = of_age & (amounts > 0)
        if np.any(paid):
            independent |= paid & _covers_most_days_at_16_or_17(
                person, period, want_ypp
            )
    return independent


def financially_independent(person, period):
    """Whether a member of a family is independent for Working for Families.

    That is as entered, or by their own youth payment. Working for Families
    itself counts the days before the 16th birthday.
    """
    payments = [entity_values(person, name, period) for name in AMOUNTS]
    return entity_values(
        person, "is_financially_independent", period
    ) | _paid_for_most_days(person, period, payments)


def independent_from_16(person, period, who=None):
    """Whether a child is independent under Schedule 2 "child" (a), at 16 or 17.

    That is as entered, or by their own youth payment. The callers leave out
    everybody of 18 or more themselves.

    This can't read youth_payment or young_parent_payment, because their
    formulas ask whether the recipient's own linked children are independent.
    So it works out the payments of the people in ``who``, by default the
    child-role members. Nobody in ``who`` may have a linked partner or child.
    An entered amount replaces the calculated one, but not the checks.
    """
    if who is None:
        who = person.has_role(BenefitUnit.CHILD)
    parameters = person.simulation.tax_benefit_system.parameters
    payments = []
    for want_ypp, name in zip((False, True), AMOUNTS):
        computed = np.zeros(person.count, dtype=np.float64)
        if period.start.date >= FIRST_RATES:
            computed = _yp_ypp_payment(
                person, period, parameters, want_ypp, who, _own_context
            )
        entered, amounts = entered_amounts(person, name, period)
        payments.append(np.where(entered, amounts, computed))
    marked = entity_values(person, "is_financially_independent", period)
    of_age = entity_values(person, "age", period) >= INDEPENDENCE_AGE
    return (marked & of_age) | _paid_for_most_days(person, period, payments)


def youth_payment_grant_mask(person, period, parameters) -> np.ndarray:
    """Main benefit for the year, before the income test, for a partner's rate."""
    held = _entered_payment(person, period)
    if period.start.date < FIRST_RATES:
        return held
    yp, ypp = _grants(person, period)
    if np.any(yp | ypp):
        p = parameters(period).gov.msd.youth_payment.payment_rates
        held |= _checked_weeks(person, period, p, ypp, True) > 0
        yp = (_checked_weeks(person, period, p, yp, False) > 0) & ~_period_only_values(
            person, "youth_payment_has_dependent_child", period, False
        )
        if np.any(yp & person.has_role(BenefitUnit.ADULT)):
            # Section 49(c) also rules out a grant for an adult with a linked child.
            yp &= ~_family_context(person, period)["has_child"]
        held |= yp
    return held


def youth_payment_regulation_17_weekly_rate(person, period, parameters, partnered):
    """Return the weekly rate before income for the Accommodation Supplement.

    ``partnered`` is the supplement's own answer, which treats a community
    spouse as single. People without either payment get 0. For a single person
    without children, regulation 17(2)(a) asks for the rate at age 25. Nobody
    of that age can have a Youth Payment, so it is the Jobseeker Support rate.
    """
    msd = parameters(period).gov.msd
    p = msd.youth_payment.payment_rates
    ctx = _family_context(person, period)
    rate = np.zeros(person.count, dtype=np.float64)
    for name, want_ypp in (("youth_payment", False), ("young_parent_payment", True)):
        with np.errstate(invalid="ignore"):
            paid = np.asarray(entity_values(person, name, period)) > 0.0
        own = _maximum_weekly_rate(person, period, p, ctx, partnered, want_ypp)
        childless = ~partnered & (own == float(p.rates.single_no_children))
        at_25 = float(msd.jobseeker.payment_rates.rates.single_25_plus)
        rate = np.where(paid, np.where(childless, at_25, own), rate)
    return rate


def _exact_annual_decimals(sources) -> list[Decimal | None]:
    """Add up each person's annual incomes above 0 in exact Decimal."""
    out: list[Decimal | None] = []
    for amounts in zip(*sources):
        if np.all(np.isfinite(amounts)):
            out.append(
                sum((Decimal(str(float(v))) for v in amounts if v > 0), Decimal(0))
            )
        else:
            out.append(None)
    return out


def _parental_leave(person, period, who) -> np.ndarray:
    """Return the parental leave payments of the people in ``who``.

    The formula of paid_parental_leave refuses a period from 1 April, so it is
    read only when it has to work out an amount for somebody in ``who``.
    """
    entered, amounts = entered_amounts(person, "paid_parental_leave", period)
    eligible = _period_only_values(
        person, "paid_parental_leave_eligible", period, False
    )
    if np.any(who & eligible & ~entered):
        return calculation_amount(entity_values(person, "paid_parental_leave", period))
    return amounts


def _yp_ypp_payment(
    person, period, parameters, want_ypp: bool, who, context
) -> np.ndarray:
    """Compute the year's Youth Payment or Young Parent Payment of the people in ``who``.

    ``context`` is _family_context, or _own_context when nobody in ``who`` has a
    linked partner or child.
    """
    p = parameters(period).gov.msd.youth_payment.payment_rates
    flag = _grants(person, period)[int(want_ypp)] & who
    if not np.any(flag):
        return np.zeros(person.count, dtype=np.float64)

    weeks_payable = _checked_weeks(person, period, p, flag, want_ypp)
    ctx = context(person, period)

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

    partnered = ctx["partnered"]
    with_partner = ctx["with_partner"]
    adult = ctx["adult"]
    bu_ids = person.benefit_unit.members_entity_id
    eligible = weeks_payable > 0
    if not want_ypp:
        eligible &= ~ctx["has_child"]
    if not np.any(eligible):
        return np.zeros(person.count, dtype=np.float64)

    unlinked_partner = eligible & partnered & ~with_partner & inc_sent
    if np.any(unlinked_partner):
        raise ValueError(
            "Partnered Youth Payment or Young Parent Payment without a linked "
            "partner: enter youth_payment_weekly_income_excluding_child_support, "
            "the couple's total weekly income before tax, or 0 if they have none."
        )

    earnings, business, investments = (
        calculation_amount(entity_values(person, name, period))
        for name in ("employment_income", "self_employment_income", "investment_income")
    )
    # Schedule 3 clause 6(e) counts parental leave payments.
    derived = eligible & inc_sent
    couple = with_partner & person.benefit_unit.any(derived, role=BenefitUnit.ADULT)
    leave = _parental_leave(person, period, derived | couple)
    own_earnings = _exact_annual_decimals((earnings, business))
    own_decimals = _exact_annual_decimals((earnings, business, investments, leave))
    rates = _maximum_weekly_rate(person, period, p, ctx, partnered, want_ypp)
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
        base_rate = Decimal(str(float(rates[i])))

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


def _annual_payment(person, period, parameters, want_ypp: bool) -> np.ndarray:
    """Compute the payment of everybody who has no entered amount."""
    entered, amounts = entered_amounts(person, AMOUNTS[int(want_ypp)], period)
    computed = _yp_ypp_payment(
        person, period, parameters, want_ypp, ~entered, _family_context
    )
    return np.where(entered, amounts, computed)


class youth_payment_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for youth_payment"
    unit = NZD


class youth_payment_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether youth_payment has a partial per-person override"


class young_parent_payment_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for young_parent_payment"
    unit = NZD


class young_parent_payment_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether young_parent_payment has a partial per-person override"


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
        return _annual_payment(person, period, parameters, want_ypp=False)

    formula_2026_04_01._supports_partial_override_relocation = True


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
        return _annual_payment(person, period, parameters, want_ypp=True)

    formula_2026_04_01._supports_partial_override_relocation = True

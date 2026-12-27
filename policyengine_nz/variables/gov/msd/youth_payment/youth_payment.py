"""Youth Payment and Young Parent Payment (Social Security Act 2018, ss 49, 54, 56 and 61, Sch 4 Pt 6)."""

from datetime import date
from types import SimpleNamespace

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
    iso_dates,
    tax_year,
)

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SECTION_49 = SSA + "DLM6783203.html"
SECTION_54 = SSA + "DLM6783215.html"
SECTION_56 = SSA + "DLM6783219.html"
SECTION_61 = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/"
SCH4_PT6 = SSA + "DLM6784867.html"
INDEPENDENCE_AGE = 16
ADULT_AGE = 18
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
    "and 62).\n\n"
    "Income test: nothing is payable when weekly income without child support "
    "is over $334.70, or a couple's over $384.70. Otherwise each whole dollar "
    "of income over $284.70, child support included, takes off $1 for a single "
    "person and 50 cents from each recipient in a couple. The $284.70 comes "
    "off a couple's income once, as in MSD's examples. Clause 12A can also be "
    "read to take it off child support a second time, which would pay each "
    "recipient up to $142.50 a week more. Part-dollars over $284.70 are "
    "dropped, as MSD does. Two adults linked in one benefit unit are a couple "
    "when either one has has_partner.\n\n"
    "Limits: the rate goes by the situation on 31 March for the whole year. "
    "The year's income is spread over 52 weeks unless a weekly income is "
    "entered. A payment for part of the year stops the In-Work Tax Credit for "
    "the whole year unless in_work_tax_credit_first_day or "
    "in_work_tax_credit_last_day is given, the independent earner tax credit "
    "unless independent_earner_tax_credit_credit_period_months is given, and "
    "the Minimum Family Tax Credit in every case. It brings the Winter Energy "
    "Payment for the whole winter, unless "
    "winter_energy_payment_qualifying_benefit_status is NOT_PAYABLE. The "
    "Accommodation Supplement goes by 1 January and treats the person as a "
    "beneficiary then, unless accommodation_supplement_beneficiary_status is "
    "NON_BENEFICIARY. A partner's Jobseeker Support or Supported Living "
    "Payment counts this grant as a main benefit for the whole year, whatever "
    "its amount, unless its weeks are 0.\n\n"
    "A teenager's own payment ends their parent's help for the whole year if it "
    "is above $0 and covers more than half of the days on which they are 16 or "
    "17. Otherwise it changes nothing for the parent. 52 weeks cover the whole "
    "year. Of fewer weeks, those of a Young Parent Payment are taken to fall "
    "after an 18th birthday first. A single parent on Supported Living Payment "
    "has $30,261.92 beside a teenager of 17 with 26 weeks, where counting by "
    "weeks gives $26,170.56, and $22,079.20 beside one with 27 weeks, where it "
    "gives $26,013.20. wff_child_last_day gives the tax credits the last day. "
    "supported_living_payment_partial_override with "
    "supported_living_payment_has_partial_override takes an exact amount. "
    "jobseeker_dependent_child_status, "
    "winter_energy_payment_dependent_child_status and "
    "accommodation_supplement_dependent_children only choose which rate holds "
    "for the whole year.\n\n"
    "A teenager with has_partner is not single, so Schedule 2 counts them as no "
    "child. The benefits still count one whose own payment is $0 or covers no "
    "more than half of those days. Working for Families and the rates rebate "
    "don't.\n\n"
    "An amount entered for one person replaces only their own payment, and the "
    "inputs of their grant still have to be right. For a period before 1 April "
    "2026, enter the payment itself. From 1 April 2022 an entered amount is "
    "taxed and counts for other help as a calculated one does, but the "
    "Accommodation Supplement then also needs "
    "accommodation_supplement_assessed_weekly_base_rate."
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
        "For a linked child with such an amount, this grant decides. Section 49 "
        "read with Schedule 2 counts such a child, so leave this input false if "
        "MSD didn't grant the payment. Period-specific."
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
        "(Schedule 3 clause 6(e)), plus a linked partner's, by 52. If the "
        "payment is for fewer weeks, enter the weekly income of those weeks "
        "here. Required for a recipient whose partner isn't linked, also when "
        "the payment itself is entered. Period-specific."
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


def _age(person, period):
    """Return the age at the end of the year, from the birth date if one is given."""
    birth = iso_dates(
        entity_values(person, "child_birth_date", period), "child_birth_date"
    ).astype("datetime64[M]")
    # A year ends with a month, so its last month brings the birthday of anybody
    # who was born in it.
    last = (_year_days(period)[1] - 1).astype("datetime64[M]")
    age = entity_values(person, "age", period)
    return np.where(np.isnat(birth), age, (last - birth).astype(int) // 12)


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
    return partnered | (
        _explicit_couple(person, period, partnered)
        & person.benefit_unit.any(youth, role=BenefitUnit.ADULT)
    )


def _with_child(person, period, young_parent, paid, linked=True):
    """Whether the rate of each person in ``paid`` is one with a dependent child.

    A Young Parent Payment stands for a child, unless clause 6 leaves out the
    only linked ones: those with an Orphan's Benefit, Unsupported Child's
    Benefit or other care payment. These are read only for a linked child.
    """
    counted = _period_only_values(
        person, "youth_payment_has_dependent_child", period, False
    )
    if not linked:
        return counted | young_parent
    unit = person.benefit_unit
    parent = person.has_role(BenefitUnit.ADULT) & entity_values(
        person, "benefit_unit_is_explicit", ETERNITY
    )
    age = _age(person, period)
    child = (age >= 0) & (age < ADULT_AGE) & ~independent_from_16(person, period)
    has_child = parent & unit.any(child, role=BenefitUnit.CHILD)
    if np.any(paid & has_child):
        child &= ~care_payment_children(person, period)
        counted = counted | (parent & unit.any(child, role=BenefitUnit.CHILD))
    return counted | (young_parent & ~has_child)


def _grants(person, period, parameters, linked=True):
    """Return the year's grants with their inputs, or None if nobody has one.

    Every result that depends on a grant comes through here, so a wrong or a
    missing input raises for all of them, also when the payment is entered.
    ``weeks`` is above 0 for the people whose grant can pay.
    """

    def given(name, default):
        return _period_only_values(person, name, period, default)

    # With both grants, only the Young Parent Payment counts.
    young_parent = given("receiving_young_parent_payment", False)
    granted = young_parent | given("receiving_youth_payment", False)
    if period.start.date < FIRST_RATES or not np.any(granted):
        return None
    limits = parameters(period).gov.msd.youth_payment.payment_rates.eligibility
    age = _age(person, period)
    oldest = np.where(
        young_parent, limits.young_parent_maximum_age, limits.youth_maximum_age
    )
    weeks = calculation_amount(given("youth_payment_weeks_payable", -1.0))
    if np.any(granted & (weeks != -1) & ~((weeks >= 0) & (weeks <= WEEKS_IN_YEAR))):
        raise ValueError(
            "youth_payment_weeks_payable must be from 0 to 52, or -1 when no "
            "weeks are given."
        )
    # Sections 54 and 61 can carry a payment on after the 18th or 20th birthday.
    too_old = granted & (weeks == -1) & (age > oldest)
    if np.any(too_old):
        i = np.flatnonzero(too_old)[0]
        raise ValueError(
            f"{AMOUNTS[int(young_parent[i])]} for a person older than "
            f"{oldest[i]:.0f} requires youth_payment_weeks_payable: the weeks of "
            "the tax year for which the payment was payable."
        )
    weeks = np.where(weeks == -1, WEEKS_IN_YEAR, weeks)
    weeks = np.where(granted & (age >= limits.youth_minimum_age), weeks, 0)

    has_partner = entity_values(person, "has_partner", period)
    couple = _explicit_couple(person, period, has_partner)
    income = given("youth_payment_weekly_income_excluding_child_support", -1.0)
    if np.any(granted & (income != -1) & (income < 0)):
        raise ValueError(
            "youth_payment_weekly_income_excluding_child_support must be "
            "non-negative or -1 to derive from annual income."
        )
    if np.any((weeks > 0) & has_partner & ~couple & (income == -1)):
        raise ValueError(
            "Partnered Youth Payment or Young Parent Payment without a linked "
            "partner: enter youth_payment_weekly_income_excluding_child_support, "
            "the couple's total weekly income before tax, or 0 if they have none."
        )
    support = given("youth_payment_weekly_child_support_payments", 0.0)
    counted = granted | (
        couple & person.benefit_unit.any(granted, role=BenefitUnit.ADULT)
    )
    if np.any(counted & (support < 0)):
        raise ValueError(
            "youth_payment_weekly_child_support_payments must be non-negative."
        )
    childcare = given("young_parent_payment_childcare_disregard_allowed", 0.0)
    if np.any(granted & (childcare < 0)):
        raise ValueError(
            "young_parent_payment_childcare_disregard_allowed must be non-negative."
        )
    with_child = _with_child(person, period, young_parent, weeks > 0, linked)
    return SimpleNamespace(
        young_parent=young_parent,
        # Section 49(c): no Youth Payment with a dependent child.
        weeks=np.where(young_parent | ~with_child, weeks, 0),
        couple=couple,
        partnered=has_partner | couple,
        with_child=with_child,
        income=income,
        support=support,
        childcare=np.where(young_parent, childcare, 0),
    )


def _weekly_rates(person, period, p, partnered, with_child):
    """Return the Schedule 4 Part 6 weekly rates (clauses 1 to 5) before income."""
    rates = p.rates
    age = _age(person, period)
    supported = (
        _period_only_values(
            person, "youth_payment_living_with_or_supported_by_parent", period, False
        )
        & (age >= p.eligibility.youth_minimum_age)
        & (age <= p.eligibility.youth_maximum_age)
    )
    return np.select(
        [partnered & with_child, partnered, with_child & supported, with_child],
        [
            rates.partnered_with_child,
            rates.partnered_no_children,
            rates.single_supported_with_child,
            rates.single_other_with_child,
        ],
        rates.single_no_children,
    )


def _cents(amounts):
    """Return whole cents, exact in 64 bits, or NaN for an amount that isn't finite."""
    amounts = np.asarray(amounts, dtype=np.float64)
    return np.round(np.where(np.isfinite(amounts), amounts, np.nan) * 100)


def _parental_leave(person, period, who):
    """Return the year's parental leave payments (Schedule 3 clause 6(e)).

    The formula of paid_parental_leave refuses a period from 1 April, so it runs
    only when somebody in ``who`` is on leave.
    """
    on_leave = _period_only_values(
        person, "paid_parental_leave_eligible", period, False
    )
    if np.any(who & on_leave) or has_explicit_input(
        person, "paid_parental_leave", period
    ):
        return entity_values(person, "paid_parental_leave", period)
    return np.zeros(person.count)


def _after_income(person, period, parameters, grants):
    """Return the year's payment of each grant after Subpart 4's income test."""
    p = parameters(period).gov.msd.youth_payment.payment_rates
    test = p.income_test
    derived = (grants.weeks > 0) & (grants.income == -1)

    def together(values):
        """Add the linked partner's."""
        total = person.benefit_unit.sum(values, role=BenefitUnit.ADULT)
        return np.where(grants.couple, total, values)

    def yearly(name):
        return np.maximum(_cents(entity_values(person, name, period)), 0)

    def limit(name):
        single, couple = test[f"single_{name}"], test[f"partnered_{name}"]
        return np.where(grants.partnered, couple, single)

    # Everything is in whole cents a year, 52 times a weekly amount.
    earnings = yearly("employment_income") + yearly("self_employment_income")
    leave = _parental_leave(person, period, together(derived) > 0)
    own = earnings + yearly("investment_income") + _cents(leave)
    income = np.where(derived, together(own), 52 * _cents(grants.income))
    childcare = np.minimum(
        _cents(grants.childcare), _cents(test.childcare_disregard_maximum)
    )
    childcare = np.where(derived, np.minimum(52 * childcare, earnings), 52 * childcare)
    income = np.maximum(income - childcare, 0)
    # The threshold comes off once (clauses 11 and 11A, 12 and 12A), and only
    # whole dollars over it count, as in MSD's examples.
    support = together(_cents(grants.support))
    over = income + 52 * (support - _cents(limit("abatement_threshold")))
    dollars = np.maximum(over // 5_200, 0)
    rates = _weekly_rates(person, period, p, grants.partnered, grants.with_child)
    weekly = rates - limit("abatement_rate") * dollars
    paid = (income <= 52 * _cents(limit("income_cutout"))) & (weekly > 0)
    return np.where(paid, weekly, 0) * grants.weeks


def _payments(person, period, parameters, linked=True):
    """Return everybody's Youth Payment and Young Parent Payment for the year.

    An entered amount replaces the calculated one.
    """
    calculated = np.zeros(person.count)
    young_parent = np.zeros(person.count, dtype=bool)
    grants = _grants(person, period, parameters, linked)
    if grants is not None:
        calculated = _after_income(person, period, parameters, grants)
        young_parent = grants.young_parent
    payments = []
    for name, own in zip(AMOUNTS, (~young_parent, young_parent)):
        entered, amounts = entered_amounts(person, name, period)
        payments.append(np.where(entered, amounts, np.where(own, calculated, 0)))
    return payments


def financially_independent(person, period, payments=None):
    """Whether each person is independent at 16 or 17, as entered or by a payment.

    Their own payment has to be above $0 and to cover more than half of the
    year's days on which they are 16 or 17, and then they were no child on the
    other days either. The model knows how many weeks were payable, and not
    which. A Youth Payment always starts before the 18th birthday. A Young Parent
    Payment can start after it, so its weeks are taken to fall after it first.

    Working for Families itself counts the days before the 16th birthday, and the
    benefits leave out everybody of 18 or more.
    """
    if payments is None:
        payments = [entity_values(person, name, period) for name in AMOUNTS]
    marked = entity_values(person, "is_financially_independent", period)
    youth, young_parent = (amounts > 0 for amounts in payments)
    if not np.any(marked | youth | young_parent):
        return marked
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
    whole_year = (weeks == -1) | (weeks >= WEEKS_IN_YEAR)
    # Core stores the weeks in 32 bits, so 16 days can come back as a little more.
    days = np.round(7 * weeks.astype(np.float64), 3)
    days_after = np.where(young_parent & ~youth, (end - eighteenth).astype(int), 0)
    most_days = 2 * (days - days_after) > (eighteenth - sixteenth).astype(int)
    paid = (youth | young_parent) & (whole_year | most_days)
    return (marked | paid) & (_age(person, period) >= INDEPENDENCE_AGE)


def independent_from_16(person, period):
    """Schedule 2 "child" (a) for the benefits.

    The formulas of the two payments ask this about linked children, so it works
    out the payments itself, without the recipients' own linked children. A
    member in the child role has none.
    """
    parameters = person.simulation.tax_benefit_system.parameters
    return financially_independent(
        person, period, _payments(person, period, parameters, linked=False)
    )


def has_young_parent_payment(person, period) -> np.ndarray:
    """Whether each person has a Young Parent Payment, as granted or as entered.

    Section 56 grants one only to somebody with a dependent child, so this
    answers that question without working out the payment. As for the payment, a
    grant counts from 1 April 2026.
    """
    entered, amounts = entered_amounts(person, "young_parent_payment", period)
    granted = _period_only_values(
        person, "receiving_young_parent_payment", period, False
    )
    weeks = _period_only_values(person, "youth_payment_weeks_payable", period, -1.0)
    counts = granted & (weeks != 0) & (period.start.date >= FIRST_RATES)
    return counts | (entered & (amounts > 0))


def youth_payment_grant_mask(person, period, parameters) -> np.ndarray:
    """Main benefit for the year, before the income test, for a partner's rate."""
    held = np.zeros(person.count, dtype=bool)
    for name in AMOUNTS:
        entered, amounts = entered_amounts(person, name, period)
        held |= entered & (amounts > 0)
    grants = _grants(person, period, parameters)
    return held if grants is None else held | (grants.weeks > 0)


def youth_payment_regulation_17_weekly_rate(person, period, parameters, partnered):
    """Return the weekly rate before income for the Accommodation Supplement.

    ``partnered`` is the supplement's own answer, which treats a community
    spouse as single. People without either payment get 0. For a single person
    without children, regulation 17(2)(a) asks for the rate at age 25. Nobody
    of that age can have a Youth Payment, so it is the Jobseeker Support rate.
    """
    msd = parameters(period).gov.msd
    youth, young_parent = (entity_values(person, name, period) > 0 for name in AMOUNTS)
    paid = youth | young_parent
    with_child = _with_child(person, period, young_parent, paid)
    rates = _weekly_rates(
        person, period, msd.youth_payment.payment_rates, partnered, with_child
    )
    at_25 = msd.jobseeker.payment_rates.rates.single_25_plus
    return np.where(paid, np.where(partnered | with_child, rates, at_25), 0)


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
        return _payments(person, period, parameters)[0]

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
        return _payments(person, period, parameters)[1]

    formula_2026_04_01._supports_partial_override_relocation = True

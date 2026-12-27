"""Paid Parental Leave (Parental Leave and Employment Protection Act 1987, Part 7A).

Each parent who is paid is a person with their own claim: their own pay, their
own weeks and their own payment. Period N is the tax year from 1 April N - 1 to
31 March N, so 2027 is April 2026 to March 2027.
"""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
    entered_amounts,
    partly_entered_amounts,
    partner_value,
)
from policyengine_nz.working_for_families import entity_values

ACT = "https://www.legislation.govt.nz/act/public/1987/129/en/latest/"
SECTION_2AD = f"{ACT}#DLM120428"
SECTION_2BA = f"{ACT}#DLM6810651"
SECTION_71CAA = f"{ACT}#DLM6810670"
SECTION_71CBA = f"{ACT}#DLM6810672"
SECTION_71D = f"{ACT}#DLM121550"
SECTION_71E = f"{ACT}#DLM121559"
SECTION_71EA = f"{ACT}#DLM121565"
SECTION_71J = f"{ACT}#DLM121593"
SECTION_71M = f"{ACT}#DLM121714"
SECTION_71N = f"{ACT}#DLM121724"

# An input at this value has not been given.
NOT_GIVEN = -1.0
# The weeks from 1 April to 30 June.
WEEKS_BEFORE_JULY = 13
# Core stores inputs in 32 bits, so two parts of 26 weeks can add up to a
# little more.
WEEKS_TOLERANCE = 0.000001


class paid_parental_leave_eligible(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Eligible for Paid Parental Leave"
    documentation = (
        "Whether the person can be paid parental leave in this tax year. The "
        "caller decides. It stands for the test of section 2BA(4) (employed, "
        "or self-employed, for an average of at least 10 hours a week in any "
        "26 of the 52 weeks before the due date or the first day as primary "
        "carer), primary care of the child, stopping work or taking leave for "
        "the weeks that are paid, and an application. For a partner who takes "
        "over weeks under section 71E it stands for the same, in their own "
        "right. The model checks none of this. Nor does it check that the "
        "weeks are one continuous period, that a transfer happens once, or "
        "that only one parent is paid at a time. It holds for its own year "
        "only."
    )
    reference = [SECTION_2BA, SECTION_71D, SECTION_71E]


class paid_parental_leave_ordinary_weekly_pay(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = NOT_GIVEN
    unit = NZD
    label = "Ordinary weekly pay before parental leave"
    documentation = (
        "Gross ordinary weekly pay just before the leave, from all the jobs "
        "that count (section 71M(1)(b)(i)). It is not a figure for the tax "
        "year. Leave it at -1 if it is not given. The model takes the greater "
        "of this and paid_parental_leave_average_weekly_earnings, so give "
        "both if they differ: with only one, it takes that one. Give it only "
        "for a person who passes the 10-hour test as an employee."
    )
    reference = SECTION_71M


class paid_parental_leave_average_weekly_earnings(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = NOT_GIVEN
    unit = NZD
    label = "Employee's average weekly income for Paid Parental Leave"
    documentation = (
        "An employee's average weekly income under section 71CAA: gross "
        "earnings from all jobs in the 26 best-paid weeks of the 52 weeks "
        "before the due date or the first day as primary carer, divided by "
        "26. It is not a figure for the tax year. Leave it at -1 if it is not "
        "given. The model takes the greater of this and "
        "paid_parental_leave_ordinary_weekly_pay, so give both if they "
        "differ: with only one, it takes that one. Give it only for a person "
        "who passes the 10-hour test as an employee."
    )
    reference = SECTION_71CAA


class paid_parental_leave_self_employed_average_weekly_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = NOT_GIVEN
    unit = NZD
    label = "Self-employed person's average weekly income for Paid Parental Leave"
    documentation = (
        "A self-employed person's average weekly income under section 71CBA: "
        "one fifty-second of net income from self-employment in the last 12 "
        "months, or one twenty-sixth of that in the last 6 months, as the "
        "person elects. Section 71CBA(4) divides by fewer weeks for some time "
        "off work. It is not a figure for the tax year. Enter 0 for a loss. "
        "Leave it at -1 if it is not given. A figure here, 0 included, says "
        "that the person passes the 10-hour test as a self-employed person, "
        "so the payment for this work is at least the minimum of section "
        "71N(4)."
    )
    reference = SECTION_71CBA


class paid_parental_leave_weeks_taken(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = NOT_GIVEN
    label = "Weeks of Paid Parental Leave in the tax year"
    documentation = (
        "The weeks of this person's own paid leave that fall in this tax "
        "year. An eligible person needs it. Split a claim that runs over 31 "
        "March between the two years. If part of the leave goes to a partner, "
        "enter for each parent only the weeks that they take themselves. More "
        "than 26 weeks counts as 26, and the cut comes off the weeks from 1 "
        "July. A part of a week pays its share, which is the model's choice."
    )
    reference = [SECTION_71J, SECTION_71EA]


class paid_parental_leave_weeks_before_july(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weeks of Paid Parental Leave from 1 April to 30 June"
    documentation = (
        "How many of paid_parental_leave_weeks_taken fall from 1 April to 30 "
        "June, the first three months of the tax year: 13 at most. They have "
        "the rates set the July before. The default is 0."
    )
    reference = SECTION_71N


def _check_period(period):
    if (period.start.month, period.start.day) != (1, 1):
        raise ValueError(
            "Paid Parental Leave periods are years that start on 1 January, "
            "each the tax year ending that March: 2027 is 1 April 2026 to 31 "
            f"March 2027. Got {period}"
        )


def _input(person, name, period):
    """Read an input given for this period, or its default. Nothing carries over."""
    if has_explicit_input(person, name, period):
        return entity_values(person, name, period)
    variable = person.simulation.tax_benefit_system.get_variable(name)
    return np.full(person.count, variable.default_value)


def _checked(name, values, who, optional=False):
    """Return the amounts of the people in `who`, and which of them are given."""
    amounts = where(who, calculation_amount(values), 0)
    given = who & (amounts != NOT_GIVEN) if optional else who
    with np.errstate(invalid="ignore"):
        wrong = given & ~(np.isfinite(amounts) & (amounts >= 0))
    if wrong.any():
        loss = " Enter 0 for a loss." if "self_employed" in name else ""
        raise ValueError(
            f"{name} must be a finite number, 0 or more, for an eligible person.{loss}"
        )
    return where(given, amounts, 0), given


def _weekly_rate(person, period, rates, who, needs_none=False):
    """Return the section 71M rate of the people in `who`, at the given rates.

    The pay of the people in `needs_none` may be missing or wrong. It then
    counts as not given, and without any pay their rate is 0.
    """

    def pay(name):
        amounts = calculation_amount(_input(person, name, period))
        with np.errstate(invalid="ignore"):
            wrong = needs_none & ~(np.isfinite(amounts) & (amounts >= 0))
        amounts = where(wrong, NOT_GIVEN, amounts)
        return _checked(name, amounts, who, optional=True)

    ordinary, has_ordinary = pay("paid_parental_leave_ordinary_weekly_pay")
    average, has_average = pay("paid_parental_leave_average_weekly_earnings")
    net, self_employed = pay("paid_parental_leave_self_employed_average_weekly_income")
    given = has_ordinary | has_average | self_employed | needs_none
    if (who & ~given).any():
        raise ValueError(
            "An eligible person needs at least one of "
            "paid_parental_leave_ordinary_weekly_pay, "
            "paid_parental_leave_average_weekly_earnings and "
            "paid_parental_leave_self_employed_average_weekly_income"
        )
    as_employee = max_(ordinary, average)
    as_self_employed = where(
        self_employed, max_(net, rates.self_employed_minimum_weekly_rate), 0
    )
    return where(
        who, min_(as_employee + as_self_employed, rates.maximum_weekly_rate), 0
    )


class paid_parental_leave_weekly_rate_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for paid_parental_leave_weekly_rate"
    unit = NZD


class paid_parental_leave_weekly_rate_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether paid_parental_leave_weekly_rate has a partial per-person override"


class paid_parental_leave_weekly_rate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    unit = NZD
    label = "Weekly rate of Paid Parental Leave from 1 July"
    documentation = (
        "The gross weekly rate under section 71M for the weeks of the tax "
        "year from 1 July. An employee has the greater of ordinary weekly pay "
        "and average weekly income. A self-employed person has average weekly "
        "income, or the minimum if that is more. A person who qualifies as "
        "both has the two amounts added. The maximum applies once, to the "
        "result. We raise the self-employed amount to the minimum before we "
        "add, because section 2AD(2) treats the two kinds of work separately. "
        "The other reading adds the two incomes first: $300 of pay and a "
        "business loss would then give $300 a week and not $539.50 (2026-27). "
        "A rate that you enter for one person stands for that person, and the "
        "model works out everybody else's. The first period with an "
        "amount is 2024 (April 2023 to March 2024). Earlier periods give 0 "
        "because the model has no rates for them. From 1 July 2027 the model "
        "keeps the last published rates until new ones are added."
    )
    reference = [SECTION_71M, SECTION_2AD, SECTION_71N]

    def formula_2023_04_01(person, period, parameters):
        name = "paid_parental_leave_weekly_rate"
        entered, amounts = partly_entered_amounts(person, name, period)
        eligible = _input(person, "paid_parental_leave_eligible", period) & ~entered
        if entered.any() and not eligible.any():
            return amounts
        _check_period(period)
        rates = parameters(period).gov.ird.paid_parental_leave.rates
        # Somebody whose leave is entered needs no rate.
        whole, _ = entered_amounts(person, "paid_parental_leave", period)
        rate = _weekly_rate(person, period, rates, eligible, whole)
        return where(entered, amounts, rate)

    formula_2023_04_01._supports_partial_override_relocation = True


class paid_parental_leave_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for paid_parental_leave"
    unit = NZD


class paid_parental_leave_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether paid_parental_leave has a partial per-person override"


class paid_parental_leave(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    unit = NZD
    label = "Paid Parental Leave"
    documentation = (
        "Gross parental leave payments in the tax year under Part 7A of the "
        "Parental Leave and Employment Protection Act 1987. Weeks from 1 "
        "April to 30 June have the weekly rate in force on 30 June, and the "
        "other weeks have paid_parental_leave_weekly_rate. So each week has "
        "the rate in force in that week, because section 71N adjusts the rate "
        "each 1 July. The other reading keeps the rate of the first day for "
        "all the weeks. "
        "The amount is before tax. In the rest of the model only the income "
        "test of the Youth Payment and Young Parent Payment reads it. "
        "Income tax, family scheme income, Working for Families (Best Start "
        "and hours of work too), student loan repayments and other payments "
        "leave it out, and change only if one of those two payments does. In 2026-27, somebody with "
        "$28,600 of wages and $21,087.30 of paid leave has income_tax of "
        "$3,913.00. The law taxes both, $7,603.28, which is $3,690.28 more. "
        "Only ordinary parental leave payments are modelled. Preterm baby "
        "payments, for up to 13 more weeks (section 71DA), are not: at "
        "$811.05 a week that is up to $10,543.65. A person has one claim a "
        "tax year, and so does a couple. Payments for two different children "
        "in one tax year are not modelled. "
        "When the caller gives a benefit unit with two adults, their weeks "
        "together cannot be more than 26. The model checks that when it works "
        "out the payment of at least one of them. The weeks of a partner with an "
        "entered payment above $0 count too, if the caller gives them. Two "
        "entered payments stand without this check. Without a given unit the model does "
        "not know who the partner is and checks nothing. "
        "The first period with an amount is 2024 (April 2023 to March 2024). "
        "Earlier periods give 0 because the model has no rates for them, not "
        "because there was no scheme. From 1 July 2027 the model keeps the "
        "last published rates until new ones are added."
    )
    reference = [SECTION_71M, SECTION_71J, SECTION_71N]

    def formula_2023_04_01(person, period, parameters):
        name = "paid_parental_leave"
        entered, amounts = partly_entered_amounts(person, name, period)
        eligible = _input(person, "paid_parental_leave_eligible", period) & ~entered
        if entered.any() and not eligible.any():
            return amounts
        _check_period(period)

        def weeks(name, optional=False):
            return _checked(name, _input(person, name, period), eligible, optional)

        taken, given = weeks("paid_parental_leave_weeks_taken", optional=True)
        if (eligible & ~given).any():
            raise ValueError(
                "An eligible person needs paid_parental_leave_weeks_taken, the "
                "weeks of their leave that fall in this tax year"
            )
        before_july, _ = weeks("paid_parental_leave_weeks_before_july")
        if ((before_july > WEEKS_BEFORE_JULY) | (before_july > taken)).any():
            raise ValueError(
                "paid_parental_leave_weeks_before_july cannot be more than "
                f"{WEEKS_BEFORE_JULY}, the weeks from 1 April to 30 June, or "
                "more than paid_parental_leave_weeks_taken"
            )

        rates = parameters(period).gov.ird.paid_parental_leave.rates
        taken = min_(taken, rates.entitlement_weeks)
        unit_given = entity_values(person, "benefit_unit_is_explicit", ETERNITY)
        # An entered payment uses up the couple's weeks as well, if they are given.
        name = "paid_parental_leave_weeks_taken"
        own = calculation_amount(_input(person, name, period))
        with np.errstate(invalid="ignore"):
            known = entered & (amounts > 0) & (own > 0) & np.isfinite(own)
        used = where(known, min_(own, rates.entitlement_weeks), taken)
        together = used + partner_value(person, used)
        over = together > rates.entitlement_weeks + WEEKS_TOLERANCE
        if (unit_given & eligible & over).any():
            raise ValueError(
                "paid_parental_leave_weeks_taken is more than "
                f"{rates.entitlement_weeks:g} weeks for two partners together. "
                "Weeks transferred to a partner come off the first parent's weeks"
            )

        # A cut to the maximum comes off the weeks from 1 July first.
        before_july = min_(before_july, taken)
        name = "paid_parental_leave_weekly_rate"
        rate, _ = _checked(name, entity_values(person, name, period), eligible)
        payment = (taken - before_july) * rate
        if (before_july > 0).any():
            june = parameters(f"{period.start.year - 1}-06-30")
            payment += before_july * _weekly_rate(
                person, period, june.gov.ird.paid_parental_leave.rates, before_july > 0
            )
        return where(entered, amounts, payment)

    formula_2023_04_01._supports_partial_override_relocation = True

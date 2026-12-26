"""Rates rebate for homeowners with a low income (Rates Rebate Act 1973)."""

from datetime import date

from policyengine_core.periods import Instant, Period
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.ird.income_tax.taxable_income import (
    missing_slp_payment,
)
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    entered_amounts,
    has_explicit_input,
)
from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
    FIRST_RATES,
)
from policyengine_nz.working_for_families import (
    EIGHTEEN_YEARS,
    SIXTEEN_YEARS,
    add_cents,
    add_months,
    birth_dates,
    caregivers,
    entity_values,
    iso_dates,
    positive,
    tax_year,
    whole_cents,
)

RRA = "https://www.legislation.govt.nz/act/public/1973/5/en/latest/"

# Each of these inputs holds for the rating year it is given for and no other.
RATING_YEAR_INPUTS = (
    "rates_payable_before_rebate",
    "rates_rebate_household_income_override",
    "rates_rebate_dependants",
    "rates_rebate_is_residential_ratepayer",
    "rates_rebate_supergold_card_status",
)
TAXABLE_INCOMES = ("employment_income", "self_employment_income", "investment_income")
# Each benefit's flag, with the payment and the income tax that MSD pays on it.
BENEFITS = {
    "receiving_nz_super": ("nz_superannuation",),
    "receiving_jobseeker_support": ("jobseeker_support", "jobseeker_support_tax"),
    "receiving_sole_parent_support": (
        "sole_parent_support",
        "sole_parent_support_tax",
    ),
    "receiving_supported_living_payment": (
        "supported_living_payment",
        "supported_living_payment_tax",
    ),
}
# These grants hold for the year they are given for and no other. Before
# FIRST_RATES they pay nothing, so only an entered amount counts.
YOUTH_BENEFITS = {
    "receiving_youth_payment": ("youth_payment", "youth_payment_tax"),
    "receiving_young_parent_payment": (
        "young_parent_payment",
        "young_parent_payment_tax",
    ),
}
# The Supported Living Payment flag counts from this day. For an earlier year
# only an entered amount counts.
SUPPORTED_LIVING_PAYMENT_START = date(2026, 4, 1)
# Section 2 leaves the Family Tax Credit out of income, and no other credit.
FAMILY_CREDITS = ("in_work_tax_credit", "minimum_family_tax_credit", "best_start")


def _is_bare_year(period) -> bool:
    """Whether a period is one year that starts on 1 January."""
    return (
        period.unit == YEAR
        and period.size == 1
        and (period.start.month, period.start.day) == (1, 1)
    )


def _check_periods(person, period):
    """Raise unless the rebate and its inputs are for years such as 2027."""
    rule = (
        "must be for a year that starts on 1 January, such as 2027 for the "
        "rating year from 1 July 2026 to 30 June 2027"
    )
    if not _is_bare_year(period):
        raise ValueError(f"rates_rebate {rule}; got {period}.")
    for name in RATING_YEAR_INPUTS:
        holder = person.get_holder(name)
        for given in holder.get_input_periods(person.simulation.branch_name):
            if not _is_bare_year(given):
                raise ValueError(f"{name} {rule}; got {given}.")


def _given_for_year(person, name, period):
    """Return an input's values for this period alone, or its default."""
    if has_explicit_input(person, name, period):
        return entity_values(person, name, period)
    return person.get_holder(name).default_array()


def _amount_was_entered(person, name, year) -> bool:
    """Whether an amount was entered for the whole run or, by its mark, for some."""
    variables = person.simulation.tax_benefit_system.variables
    return any(
        given in variables and has_explicit_input(person, given, year)
        for given in (name, f"{name}_has_partial_override")
    )


def _grant_applies(person, flag, year):
    """Only youth grants need rates and an input for this exact year."""
    if flag not in person.simulation.tax_benefit_system.variables:
        return False
    return flag not in YOUTH_BENEFITS or (
        year.start.date >= FIRST_RATES and has_explicit_input(person, flag, year)
    )


def _income_was_entered(person, year) -> bool:
    """Whether the run has an income input that counts for the tax year.

    Core carries an earlier year's wages or benefit flag forward. It doesn't
    carry taxable income or a payment, which have formulas of their own.
    """
    simulation = person.simulation
    variables = simulation.tax_benefit_system.variables
    payments = [name for names in BENEFITS.values() for name in names]
    if any(_amount_was_entered(person, n, year) for n in ("taxable_income", *payments)):
        return True
    return any(
        given.start <= year.start
        for name in (*TAXABLE_INCOMES, *BENEFITS)
        if name in variables
        for given in person.get_holder(name).get_input_periods(simulation.branch_name)
    )


def _has_youth_income(person, year):
    """Whether each person has a youth grant or an entered youth payment."""
    held = np.zeros(person.count, dtype=bool)
    for flag, payments in YOUTH_BENEFITS.items():
        if _grant_applies(person, flag, year):
            held |= entity_values(person, flag, year)
        for name in payments:
            entered, amounts = entered_amounts(person, name, year)
            held |= entered & (amounts > 0)
    return held


def _received_cents(population, name, year):
    """Return an amount in whole cents, with 0 for a loss and NaN if not finite."""
    values = entity_values(population, name, year)
    return positive(whole_cents(np.where(np.isfinite(values), values, np.nan)))


def _own_income_cents(person, year, needed):
    """Return each person's own income of the tax year in whole cents.

    needed marks the people whose income a claim uses. The formulas of a
    benefit or of the Accommodation Supplement run only when one of them may
    receive it, or when its amount was entered.
    """
    variables = person.simulation.tax_benefit_system.variables

    # An entered taxable income stands for wages, business, investments and
    # benefits, and for nothing else.
    entered = np.zeros(person.count, dtype=bool)
    taxable = np.zeros(person.count, dtype=np.int64)
    if has_explicit_input(person, "taxable_income", year):
        entered[:] = True
        taxable = _received_cents(person, "taxable_income", year)
    elif has_explicit_input(person, "taxable_income_has_partial_override", year):
        entered = entity_values(person, "taxable_income_has_partial_override", year)
        taxable = _received_cents(person, "taxable_income_partial_override", year)

    derived = needed & ~entered
    if np.any(derived):
        if (
            "receiving_supported_living_payment" in variables
            and year.start.date < SUPPORTED_LIVING_PAYMENT_START
            and np.any(derived & missing_slp_payment(person, year))
        ):
            raise ValueError(
                f"The model has no Supported Living Payment rates for {year}. Enter "
                "supported_living_payment for each recipient, or "
                "rates_rebate_household_income_override."
            )
        names = list(TAXABLE_INCOMES)
        for flag, payments in (BENEFITS | YOUTH_BENEFITS).items():
            payments = [name for name in payments if name in variables]
            if not payments:
                continue
            flag_counts = _grant_applies(person, flag, year) and (
                flag != "receiving_supported_living_payment"
                or year.start.date >= SUPPORTED_LIVING_PAYMENT_START
            )
            # A partner's grant can pay the other partner, also when they live apart.
            if any(_amount_was_entered(person, name, year) for name in payments) or (
                flag_counts
                and np.any(
                    derived & person.benefit_unit.any(entity_values(person, flag, year))
                )
            ):
                names += payments
        parts = [_received_cents(person, name, year) for name in names]
        taxable = np.where(entered, taxable, add_cents(*parts))

    costs = entity_values(person, "accommodation_supplement_weekly_costs", year)
    if has_explicit_input(person, "accommodation_supplement", year) or np.any(
        needed & np.isfinite(costs) & (costs > 0)
    ):
        supplement = _received_cents(person, "accommodation_supplement", year)
        return add_cents(taxable, supplement)
    return taxable


def _credit_families(person, year):
    """Whether each person cares for a family whose child lives in their household."""
    family = person.simulation.populations["family"]
    families = family.members_entity_id
    households = person.household.members_entity_id
    child = entity_values(person, "wff_child_end_day", year) > entity_values(
        person, "wff_child_start_day", year
    )
    homes = set(zip(families[child], households[child]))
    lives_with_child = np.array(
        [home in homes for home in zip(families, households)], dtype=bool
    )
    return caregivers(family, year, Family.PARENT) & lives_with_child


def _beside_an_undated_newborn(person, period, year):
    """Whether somebody in each person's family lacks an age.

    Core reads a missing age as 0, and somebody of 0 brings a newborn's credits.
    Without a birth date, 0 fits only a person of 1 in the rating year.
    """
    birth = iso_dates(
        entity_values(person, "child_birth_date", year), "child_birth_date"
    )
    newborn = (
        (entity_values(person, "age", year) == 0)
        & (entity_values(person, "age", period) != 1)
        & np.isnat(birth)
    )
    return person.family.any(newborn)


def _check_ages(person, year, needed, credit_couple):
    """Raise when a missing age would remove a benefit or a family's credits."""
    child = person.has_role(BenefitUnit.CHILD)
    age_matters = person.benefit_unit.any(child, role=BenefitUnit.CHILD) | credit_couple
    for flag in BENEFITS | YOUTH_BENEFITS:
        if _grant_applies(person, flag, year):
            age_matters = age_matters | entity_values(person, flag, year)
    if np.any(needed & (entity_values(person, "age", year) == 0) & age_matters):
        raise ValueError(
            f"The rates rebate reads the income of {year}, so enter age for "
            f"{year} for the whole family, or give "
            "rates_rebate_household_income_override."
        )


def _derived_income_cents(person, period, claims):
    """Return the income of each claim's couple in the tax year before, in cents."""
    year = Period((YEAR, Instant((period.start.year - 1, 1, 1)), 1))
    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    households = person.household.members_entity_id
    partnered = entity_values(person, "has_partner", period)
    explicit_unit = entity_values(person, "benefit_unit_is_explicit", ETERNITY)

    def of_partner(values):
        return unit.sum(values, role=BenefitUnit.ADULT) - values

    linked = explicit_unit & adult & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
    if np.any(claims & partnered & ~linked):
        raise ValueError(
            "Partnered Rates Rebate without a linked partner requires an "
            "explicit rates_rebate_household_income_override."
        )
    # A partner who lives elsewhere doesn't count. One of the two may have
    # has_partner alone.
    couple = (
        linked
        & (of_partner(households) == households)
        & (unit.sum(partnered, role=BenefitUnit.ADULT) > 0)
    )
    rows = np.arange(person.count)
    partner = where(couple, of_partner(rows), rows).astype(int)
    needed = claims | claims[partner]

    youth_income = _has_youth_income(person, year)
    unknown = claims & ~(youth_income | youth_income[partner])
    if np.any(unknown) and not _income_was_entered(person, year):
        raise ValueError(
            f"The rates rebate for {period} reads the income of {year}, and none "
            f"was entered. Enter the income of {year}, or "
            "rates_rebate_household_income_override (0 if there was none)."
        )

    has_credits = _credit_families(person, year)
    _check_ages(person, year, needed, has_credits | has_credits[partner])
    undated = has_credits & _beside_an_undated_newborn(person, period, year)
    if np.any(needed & (undated | undated[partner])):
        raise ValueError(
            f"The rates rebate reads the credits of {year}, so enter age for {year} "
            "for the whole family, child_birth_date for a child born later, or "
            "rates_rebate_household_income_override."
        )

    own = _own_income_cents(person, year, needed)
    parts = [own, where(couple, own[partner], 0)]
    if np.any(needed & has_credits):
        family = person.simulation.populations["family"]
        families = family.members_entity_id
        credits = add_cents(
            *(_received_cents(family, name, year) for name in FAMILY_CREDITS)
        )
        own_credits = where(has_credits, credits[families], 0)
        # Two caregivers of one family receive its credits once.
        shared = has_credits & has_credits[partner] & (families == families[partner])
        parts += [own_credits, where(couple & ~shared, own_credits[partner], 0)]
    return add_cents(*parts)


def _resident_children(person, period):
    """Count the children on 1 July in each person's benefit unit and household."""
    year_start, _ = tax_year(period)
    july_1 = np.datetime64(date(period.start.year - 1, 7, 1), "D")
    birth = birth_dates(
        entity_values(person, "child_birth_date", period),
        entity_values(person, "age", period),
        year_start,
    )
    explicit_unit = entity_values(person, "benefit_unit_is_explicit", ETERNITY)
    # A child is independent at 16 and 17 only. Section 2(1) "dependant" (b)
    # counts a relative who receives a benefit, so a youth payment doesn't take
    # a teenager out of this count.
    independent = entity_values(person, "is_financially_independent", period) & (
        add_months(birth, SIXTEEN_YEARS) <= july_1
    )
    child = (
        explicit_unit
        & person.has_role(BenefitUnit.CHILD)
        & ~independent
        & ~entity_values(person, "has_partner", period)
        & (birth <= july_1)
        & (add_months(birth, EIGHTEEN_YEARS) > july_1)
    )
    units = person.benefit_unit.members_entity_id
    households = person.household.members_entity_id
    counts = {}
    for home in zip(units[child], households[child]):
        counts[home] = counts.get(home, 0) + 1
    in_home = np.array(
        [counts.get(home, 0) for home in zip(units, households)], dtype=np.int64
    )
    return where(explicit_unit & person.has_role(BenefitUnit.ADULT), in_home, 0)


def _has_supergold_card(person, period):
    """Whether each person holds a card, as entered or from a pension."""
    status = _given_for_year(person, "rates_rebate_supergold_card_status", period)
    options = status.possible_values
    pension = entity_values(person, "receiving_nz_super", period) | entity_values(
        person, "receiving_veterans_pension", period
    )
    return where(status == options.AUTOMATIC, pension, status == options.YES)


class rates_rebate_is_residential_ratepayer(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Ratepayer who applies for the rates rebate on their home"
    documentation = (
        "Set it for one person for each home: two would get two rebates. It "
        "stands for the rest of the test: the person is named on the rating "
        "record, lives there on 1 July, the property is a home and not mainly a "
        "business, and the application is made within the rating year. It holds "
        "for the rating year it is given for and no other."
    )
    reference = RRA


class rates_payable_before_rebate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Rates for the year before the rates rebate"
    documentation = (
        "The home's rates for the rating year (1 July to 30 June) from all "
        "councils, with water charges. Leave out penalties, and take off any "
        "discount offered for early payment, whether or not it was used (section "
        "2(1)). It holds for the rating year it is given for "
        "and no other. The model has no rule for somebody who moved during the "
        "year (section 3(1A)), a retirement village (section 7A) or a "
        "company-share flat (section 7)."
    )
    reference = RRA
    unit = NZD


class RatesRebateSuperGoldCardStatus(Enum):
    AUTOMATIC = "Automatic"
    YES = "Holds a SuperGold Card"
    NO = "Holds no SuperGold Card"


class rates_rebate_supergold_card_status(Variable):
    value_type = Enum
    possible_values = RatesRebateSuperGoldCardStatus
    default_value = RatesRebateSuperGoldCardStatus.AUTOMATIC
    entity = Person
    definition_period = YEAR
    label = "Whether the ratepayer holds a SuperGold Card"
    documentation = (
        "The higher income threshold is for a ratepayer who holds a SuperGold "
        "Card when they apply (section 3(1AA)). AUTOMATIC gives a card to "
        "somebody with receiving_nz_super or receiving_veterans_pension in the "
        "rating year, since Work and Income sends one with either pension. Age "
        "alone gives none: other people of 65 have to apply for the card, so set "
        "YES for somebody who has one. Somebody who gets the card after 1 July "
        "and then applies has it. A partner's card doesn't count. It holds for "
        "the rating year it is given for and no other."
    )
    reference = (
        RRA,
        "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/",
        "https://www.workandincome.govt.nz/eligibility/seniors/supergold-card.html",
    )


class rates_rebate_dependants(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1
    label = "Number of dependants for the rates rebate"
    documentation = (
        "Each dependant raises the income threshold by $500, which is worth $62 "
        "or $63 below the maximum. -1 counts only the children in the "
        "ratepayer's benefit unit and household who are born by 1 July and under "
        "18 on that day, without a partner. A child who is 16 or 17 on that day "
        "and marked is_financially_independent doesn't count. A "
        "child without child_birth_date is taken as born on 1 October of the "
        "year that age implies. Section 2(1) also counts a relative with a "
        "benefit other than NZ Superannuation who lives there. So a child with "
        "a Youth Payment or Young Parent Payment counts, unless that mark or "
        "has_partner is set. With one of the two, enter the whole number and "
        "count the child: with $1,360 of rates and an income of $33,710, one "
        "dependant gives $800, and none gives $738. Enter the whole number also "
        "when another relative with such a benefit lives there (add one for each), or "
        "when a child has payments under section 363 of the Oranga Tamariki Act "
        "1989 (leave the child out). wff_care_payment_child covers other "
        "payments too, so the model doesn't use it here. Give all birth dates in "
        "a run under ETERNITY: Core keeps one set of dates, and a later one "
        "replaces dates given under a year. The number holds for the rating year "
        "it is given for and no other."
    )
    reference = RRA


class rates_rebate_household_income_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Total income for the rates rebate"
    documentation = (
        "Income before tax, in the tax year before the rating year, of the "
        "ratepayer and of a partner or other owner who lives there. For period "
        "2027 that is the year from April 2025 to March 2026. -1 adds what the "
        "model holds for the ratepayer and a resident partner in that year: "
        "wages, business and investment income, each without losses; NZ "
        "Superannuation, Jobseeker Support, Sole Parent Support, Supported "
        "Living Payment, Youth Payment and Young Parent Payment before tax (the "
        "last three from the year to March 2027; for an earlier year enter their "
        "amounts); "
        "the Accommodation Supplement; and the In-Work Tax Credit, the Minimum "
        "Family Tax Credit and Best Start. An entered taxable_income replaces "
        "the wages, business, investments and benefits only. If some people in a "
        "run have an income input for that year or an earlier one, the others "
        "count as nil. If nobody has, the model raises an error. Enter the ages "
        "of the whole household for both years, and has_partner and living_alone "
        "for the year before too, since the benefits and the credits read them. "
        "Give child_birth_date for a child born after the year before. An amount "
        "of a benefit, supplement or credit entered for one person or family "
        "counts as 0 for the others in the run, so enter it for all of them "
        "(from the year to March 2027 Supported Living Payment, the Youth "
        "Payment, the Young Parent Payment and the tax on them are still worked "
        "out for the others). "
        "An entered total replaces everything and includes "
        "the Working for Families payments received, except the Family Tax "
        "Credit. Enter it for two owners who live there and aren't a couple, "
        "because the model doesn't know the rating record. With $20,000 each and "
        "rates of $2,560 they get $752, and without the total the model says "
        "$830. Enter it too when there is money that this income doesn't count: "
        "accident compensation, rent, trust and overseas income, private "
        "pensions, a Veteran's Pension, Paid Parental Leave, the extra payment for "
        "blind people who work, other benefits and supplements. "
        "Enter it, too, for somebody whose wages were earned before their Sole "
        "Parent Support or Supported Living Payment began: section 2(1) leaves "
        "those wages out, and the model counts them. The model leaves out the "
        "Orphan's Benefit and the Unsupported Child's Benefit, because section "
        "2(1) counts money for the ratepayer's use or advantage and the carer "
        "must use these for the child (Social Security Act 2018, sections 45(2) "
        "and 48(2)). It also leaves out FamilyBoost and the donation tax credit, "
        "which neither the Act nor the application form names. "
        "The total holds for the rating year it is given for and no other."
    )
    reference = (
        RRA,
        "https://www.waitomo.govt.nz/media/xtpcfm35/rates-rebates-application-form-2026-27.pdf",
    )
    unit = NZD


class rates_rebate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Rates rebate"
    documentation = (
        "Two-thirds of the rates above $160, less $1 for each whole $8 of income "
        "above the threshold, up to the year's maximum (section 3). Period 2027 "
        "is the rating year from 1 July 2026 to 30 June 2027, and it reads the "
        "income of period 2026. Ask for years such as 2027: a year that starts "
        "in another month raises an error. The model starts with 2025 (the "
        "rating year 2024-25), and earlier years give 0. The separate threshold "
        "for holders of a SuperGold Card starts with 2026. Years after 2027 keep "
        "the amounts of 2027 until a new order. Declare families, benefit_units "
        "and households. An invalid benefit input for the year before can stop "
        "the whole run when somebody in the run needs that payment worked out, "
        "also when the input belongs to another household."
    )
    reference = RRA
    unit = NZD

    def formula_2024_07_01(person, period, parameters):
        _check_periods(person, period)
        p = parameters(period).gov.dia.rates_rebate.rates_rebate

        rates = calculation_amount(
            _given_for_year(person, "rates_payable_before_rebate", period)
        )
        if np.any(rates < 0):
            raise ValueError("rates_payable_before_rebate must be non-negative.")
        total_income = _given_for_year(
            person, "rates_rebate_household_income_override", period
        )
        derive = total_income == -1
        if np.any(~derive & (total_income < 0)):
            raise ValueError(
                "rates_rebate_household_income_override must be non-negative or -1."
            )
        dependants = _given_for_year(person, "rates_rebate_dependants", period)
        if np.any(dependants < -1):
            raise ValueError("rates_rebate_dependants must be non-negative or -1.")

        claims = (
            _given_for_year(person, "rates_rebate_is_residential_ratepayer", period)
            & np.isfinite(rates)
            & (rates > p.base_excess_threshold)
        )
        if not np.any(claims):
            return np.zeros(person.count)

        income = whole_cents(total_income)
        if np.any(claims & derive):
            income = where(
                derive, _derived_income_cents(person, period, claims & derive), income
            )
        finite = np.isfinite(income.astype(float))

        thresholds = p.income_abatement_threshold
        threshold = where(
            _has_supergold_card(person, period),
            whole_cents(float(thresholds.supergold)),
            whole_cents(float(thresholds.standard)),
        ) + whole_cents(float(p.dependant_increment)) * where(
            dependants == -1, _resident_children(person, period), dependants
        )
        over = positive(where(finite, income, 0) - threshold)
        reduction = (over // whole_cents(float(p.income_reduction_divisor))).astype(
            float
        )

        before_income_test = (rates - p.base_excess_threshold) * (
            p.rates_rebate_proportion
        )
        rebate = np.clip(before_income_test - reduction, 0, p.maximum_rebate)
        return where(claims & finite, rebate, 0)

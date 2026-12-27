"""Orphan's Benefit and Unsupported Child's Benefit (SSA 2018, ss 43-48, Sch 4 Pts 4-5)."""

from decimal import Decimal, ROUND_FLOOR

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
    entered_amounts,
    partly_entered_amounts,
)
from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
    independent_from_16,
)
from policyengine_nz.working_for_families import (
    add_months,
    birth_dates,
    entity_values,
    tax_year,
)

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SCH4_PT4 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118449/"
)
SCH4_PT5 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118450/"
)


GRANT_SCOPE = (
    " Enter the grant each year. It covers the whole tax year through the week "
    "of the 18th birthday unless extended. Other start and stop dates are not "
    "modelled, nor are the up to 28 days for which MSD may go on paying after "
    "the child stops being entitled (section 329(b)). "
    "The grant represents MSD's decision on the parents' circumstances, "
    "residence and whether the principal caregiver is at least 18 and is not a "
    "parent. The model cannot identify the carer. It only checks for another "
    "adult aged 18 or over in a supplied benefit unit. Without units it makes "
    "no carer check."
)

BASIC_RATE_LIMITS = (
    " This is the basic rate after the child's income. Clauses 3 to 14 are "
    "omitted. At 14 or over, clothing ($44.34 weekly), holiday ($175.29) and "
    "birthday ($175.29) allowances total $2,656.26 a year. Using age on 31 March "
    "for the whole year can overstate payment by up to $108.68, $1,224.08 or "
    "$1,217.84 in the year of the 5th, 10th or 14th birthday respectively. "
    "Any positive amount excludes the child from the Family Tax Credit and "
    "Minimum Family Tax Credit for the whole year. At zero the child counts "
    "again. If the carer still receives the clothing allowance, set "
    "wff_care_payment_child for the tax credits, "
    "jobseeker_dependent_child_status for Jobseeker Support and "
    "accommodation_supplement_excluded_children for the Accommodation Supplement."
)


def _period_only_values(person, name: str, period, default):
    """Read an input only if explicitly supplied for `period` (no auto carry-over)."""
    if not has_explicit_input(person, name, period):
        return np.full(person.count, default)
    return entity_values(person, name, period)


class receiving_orphans_benefit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Qualifying child for Orphan's Benefit (SSA 2018 s 43)"
    documentation = (
        "Whether MSD granted Orphan's Benefit in respect of this dependent "
        "child under section 43 of the Social Security Act 2018 (no natural "
        "or adoptive parent able to care for the child due to death, "
        "disappearance, or long-term serious disablement, with an eligible "
        "caregiver aged 18+)."
    )
    documentation += GRANT_SCOPE
    reference = SSA + "DLM6783190.html"


class receiving_unsupported_childs_benefit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Qualifying child for Unsupported Child's Benefit (SSA 2018 s 46)"
    documentation = (
        "Whether MSD granted Unsupported Child's Benefit in respect of this "
        "dependent child under section 46 of the Social Security Act 2018 "
        "(family breakdown leaving no parent, including a step-parent, able to "
        "care for or support the child, with an eligible caregiver aged 18+). "
        "Mutually exclusive with Orphan's Benefit."
    )
    documentation += GRANT_SCOPE
    reference = SSA + "DLM6783194.html"


class orphans_unsupported_child_approved_18_year_old(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "MSD-approved 18-year-old extension for OB/UCB (continuing in education)"
    documentation = (
        "Whether MSD approved continuing Orphan's Benefit or Unsupported "
        "Child's Benefit for a financially dependent 18-year-old continuing "
        "in education through 31 December of the birthday year. For a January "
        "to March birthday enter both grant and approval next period as well."
    )
    reference = (
        "https://map.workandincome.govt.nz/map/income-support/main-benefits/"
        "orphans-benefit-and-unsupported-childs-benefit/"
        "changes-and-reviews-ob-and-ucb/child-turns-18-years-old-01.html"
    )


class orphans_unsupported_child_non_earned_annual_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Child's annual income other than personal earnings (Sch 4 Pts 4-5 cl 2)"
    documentation = (
        "Annual income of the child other than personal earnings used for the "
        "Schedule 4 Part 4 clause 2 / Part 5 clause 2 diminution ($1 reduction "
        "for each complete $1 above 50% of the annualised clause 1 rate). "
        "The default (-1) uses non-negative investment_income. Enter the full "
        "amount for the year if there is other income, such as trust income or "
        "weekly accident compensation."
    )
    reference = (SCH4_PT4, SCH4_PT5)
    unit = NZD


def _exact_complete_dollar_reduction(
    annual_rate: np.ndarray,
    child_income: np.ndarray,
    free_prop: float,
) -> np.ndarray:
    """Compute exact floor(max(0, income - free_prop * annual_rate)) without float drift."""
    prop_dec = Decimal(str(free_prop))
    out = np.empty(len(annual_rate), dtype=np.float64)
    for i in range(len(annual_rate)):
        inc = float(child_income[i])
        rate = float(annual_rate[i])
        if not np.isfinite(inc) or not np.isfinite(rate):
            out[i] = np.nan
            continue
        threshold = Decimal(str(rate)) * prop_dec
        excess = Decimal(str(inc)) - threshold
        if excess <= 0:
            out[i] = 0.0
        else:
            out[i] = float(excess.to_integral_value(rounding=ROUND_FLOOR))
    return out


def _resolved_grant_flags(person, period) -> tuple[np.ndarray, np.ndarray]:
    """Only this year's grants apply. Orphan's Benefit wins a tie."""
    ob = _period_only_values(person, "receiving_orphans_benefit", period, False)
    ucb = _period_only_values(
        person, "receiving_unsupported_childs_benefit", period, False
    )
    return ob, ucb & ~ob


def _ocb_annual_payment(person, period, parameters, *, orphan: bool) -> np.ndarray:
    """Apply the annual income test before prorating by payable weeks.

    An amount entered for a child stands, and only the others are worked out. An
    entered amount of the other benefit above $0 rules out a payment worked out
    here. If the caller enters both, both stand.
    """
    names = ("orphans_benefit", "unsupported_childs_benefit")
    name, other = names if orphan else reversed(names)
    entered, amounts = partly_entered_amounts(person, name, period)
    _, other_amounts = entered_amounts(person, other, period)
    ob, ucb = _resolved_grant_flags(person, period)
    flag_mask = (ob if orphan else ucb) & ~entered & ~(other_amounts > 0)
    if entered.any() and not flag_mask.any():
        return amounts
    fin_indep = independent_from_16(person, period)
    if not np.any(flag_mask):
        return amounts
    p = parameters(period).gov.msd.orphans_unsupported_child_benefit.payment_rates
    raw_inc = calculation_amount(
        _period_only_values(
            person,
            "orphans_unsupported_child_non_earned_annual_income",
            period,
            -1.0,
        )
    )
    with np.errstate(invalid="ignore"):
        inc_sent = raw_inc == -1.0
        if np.any(flag_mask & ~inc_sent & (raw_inc < 0.0)):
            raise ValueError(
                "orphans_unsupported_child_non_earned_annual_income must be "
                "non-negative or -1 to derive from investment_income."
            )

    age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
    approved_18 = np.asarray(
        _period_only_values(
            person, "orphans_unsupported_child_approved_18_year_old", period, False
        ),
        dtype=bool,
    )
    min_cg_age = float(p.eligibility.caregiver_minimum_age)

    # When explicit benefit_units are supplied, enforce s 44(a)/s 47(a)
    # caregiver minimum age (18+): the unit must contain at least one adult-role
    # member aged 18+. In standalone child-only tests without an explicit unit,
    # treat caregiver eligibility as already satisfied by the grant flag.
    explicit_bu = np.asarray(
        entity_values(person, "benefit_unit_is_explicit", ETERNITY), dtype=bool
    )
    unit = person.benefit_unit
    adult_role = person.has_role(BenefitUnit.ADULT)
    with np.errstate(invalid="ignore"):
        eligible_adult = (
            adult_role & ~(ob | ucb) & np.isfinite(age) & (age >= min_cg_age)
        )
    bu_has_eligible_adult = (
        unit.sum(eligible_adult.astype(int), role=BenefitUnit.ADULT) > 0
    )
    caregiver_ok = np.where(explicit_bu, bu_has_eligible_adult, True)

    with np.errstate(invalid="ignore"):
        child_ok = flag_mask & np.isfinite(age) & (age >= 0) & ~fin_indep & caregiver_ok
    if not np.any(child_ok):
        return amounts

    # Apply ss 103E-F throughout 2026-27, including before 4 September.
    # The week containing the last payable day counts, even on a Monday.
    start, end = tax_year(period)
    birth = birth_dates(entity_values(person, "child_birth_date", period), age, start)
    birthday = add_months(birth, 12 * p.eligibility.child_maximum_age)
    next_january = (birthday.astype("datetime64[Y]") + 1).astype("datetime64[D]")
    stop = np.where(approved_18, next_january, birthday + 1)
    weeks = np.busday_count(start, np.clip(stop, start, end), weekmask="Mon")
    weeks = np.minimum(weeks, WEEKS_IN_YEAR)

    r = p.rates
    b = p.age_bands
    with np.errstate(invalid="ignore"):
        weekly_rate = np.where(
            age >= float(b.band_14),
            float(r.age_14_or_over),
            np.where(
                age >= float(b.band_10),
                float(r.age_10_to_13),
                np.where(
                    age >= float(b.band_5),
                    float(r.age_5_to_9),
                    float(r.under_5),
                ),
            ),
        )
    annual_rate = np.round(weekly_rate * float(WEEKS_IN_YEAR), 2)

    inv = calculation_amount(entity_values(person, "investment_income", period))
    with np.errstate(invalid="ignore"):
        derived_inc = np.where(np.isfinite(inv), np.fmax(0.0, inv), np.nan)
        child_inc = np.where(inc_sent, derived_inc, raw_inc)

    reduction = _exact_complete_dollar_reduction(
        annual_rate, child_inc, float(p.child_income_free_proportion)
    )
    with np.errstate(invalid="ignore"):
        return np.where(
            child_ok & np.isfinite(reduction),
            np.fmax(0.0, annual_rate - reduction) * weeks / WEEKS_IN_YEAR,
            amounts,
        )


class orphans_benefit_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for orphans_benefit"
    unit = NZD


class orphans_benefit_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether orphans_benefit has a partial per-person override"


class orphans_benefit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Orphan's Benefit"
    documentation = (
        "Annualised Orphan's Benefit payable in respect of a qualifying "
        "dependent child under sections 43-45 and Schedule 4 Part 4 of the "
        "Social Security Act 2018 (effective from 1 April 2026 under SL "
        "2026/36), after Schedule 4 Part 4 clause 2 child-income diminution. "
        "Non-taxable under Income Tax Act 2007 section CW 33. Earlier "
        "periods return 0."
    )
    documentation += BASIC_RATE_LIMITS
    reference = (SSA + "DLM6783190.html", SCH4_PT4)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        return _ocb_annual_payment(person, period, parameters, orphan=True)

    formula_2026_04_01._supports_partial_override_relocation = True


class unsupported_childs_benefit_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for unsupported_childs_benefit"
    unit = NZD


class unsupported_childs_benefit_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether unsupported_childs_benefit has a partial per-person override"


class unsupported_childs_benefit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Unsupported Child's Benefit"
    documentation = (
        "Annualised Unsupported Child's Benefit payable in respect of a "
        "qualifying dependent child under sections 46-48 and Schedule 4 Part "
        "5 of the Social Security Act 2018 (effective from 1 April 2026 "
        "under SL 2026/36), after Schedule 4 Part 5 clause 2 child-income "
        "diminution. The model works out no payment for a child with an "
        "Orphan's Benefit. If the caller enters both amounts, both stand. Non-taxable "
        "under Income Tax Act 2007 section CW 33. Earlier periods return 0."
    )
    documentation += BASIC_RATE_LIMITS
    reference = (SSA + "DLM6783194.html", SCH4_PT5)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        return _ocb_annual_payment(person, period, parameters, orphan=False)

    formula_2026_04_01._supports_partial_override_relocation = True

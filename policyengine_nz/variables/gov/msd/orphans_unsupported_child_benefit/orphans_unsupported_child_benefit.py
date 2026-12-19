"""Orphan's Benefit and Unsupported Child's Benefit (SSA 2018, ss 43-46, Sch 4 Pts 4-5)."""

from decimal import Decimal, ROUND_FLOOR

from policyengine_core import periods
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SCH4_PT4 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118449/"
)
SCH4_PT5 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118450/"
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
    reference = SSA + "DLM6783194.html"


class receiving_orphans_benefit_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether receiving_orphans_benefit was explicitly supplied for this person"


class receiving_unsupported_childs_benefit_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "Whether receiving_unsupported_childs_benefit was explicitly supplied "
        "for this person"
    )


class orphans_unsupported_child_approved_18_year_old(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "MSD-approved 18-year-old extension for OB/UCB (continuing in education)"
    documentation = (
        "Whether MSD approved continuing Orphan's Benefit or Unsupported "
        "Child's Benefit for a financially dependent 18-year-old continuing "
        "in education (paid at the age 14+ rate). Period-specific."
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
        "Sentinel -1 uses max(0, investment_income). Period-specific."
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


def _person_explicit_mask(person, name: str, period) -> np.ndarray:
    """Return per-person mask of whether `name` was explicitly supplied at `period`."""
    if not _has_recorded_explicit_input(person, name, period):
        return np.zeros(person.count, dtype=bool)
    flag_var = f"{name}_is_explicit"
    if (
        flag_var in person.simulation.tax_benefit_system.variables
        and _has_recorded_explicit_input(person, flag_var, period)
    ):
        return np.asarray(entity_values(person, flag_var, period), dtype=bool)
    return np.ones(person.count, dtype=bool)


def _per_person_carried_bool(
    person, name: str, period
) -> tuple[np.ndarray, np.ndarray]:
    """Read a boolean grant flag with per-person carry-over across prior periods."""
    explicit_cur = _person_explicit_mask(person, name, period)
    if np.all(explicit_cur):
        return (
            np.asarray(entity_values(person, name, period), dtype=bool),
            explicit_cur,
        )
    values = np.zeros(person.count, dtype=bool)
    known = np.zeros(person.count, dtype=bool)
    if np.any(explicit_cur):
        cur_vals = np.asarray(entity_values(person, name, period), dtype=bool)
        values = np.where(explicit_cur, cur_vals, values)
        known |= explicit_cur

    holder = person.get_holder(name)
    storage = getattr(holder, "_memory_storage", None)
    raw_arrays = getattr(storage, "_arrays", None)
    if isinstance(raw_arrays, dict):
        prior_periods = []
        for raw_key in raw_arrays:
            key_str = (
                raw_key.split(":", 1)[1]
                if isinstance(raw_key, str) and ":" in raw_key
                else raw_key
            )
            try:
                cand = periods.period(key_str)
            except (ValueError, TypeError):
                continue
            if cand.start < period.start:
                prior_periods.append(cand)
        for cand in sorted(prior_periods, key=lambda p: p.start, reverse=True):
            if np.all(known):
                break
            cand_explicit = _person_explicit_mask(person, name, cand)
            take = cand_explicit & ~known
            if np.any(take):
                cand_vals = np.asarray(entity_values(person, name, cand), dtype=bool)
                values = np.where(take, cand_vals, values)
                known |= take
    if not np.any(known):
        values = np.asarray(entity_values(person, name, period), dtype=bool)
    return values, explicit_cur


def _resolved_grant_flags(person, period) -> tuple[np.ndarray, np.ndarray]:
    """Resolve mutually exclusive OB/UCB flags per person (explicit beats carry-over; OB wins ties)."""
    ob_flag, ob_explicit = _per_person_carried_bool(
        person, "receiving_orphans_benefit", period
    )
    ucb_flag, ucb_explicit = _per_person_carried_bool(
        person, "receiving_unsupported_childs_benefit", period
    )
    both = ob_flag & ucb_flag
    ucb_wins = both & ucb_explicit & ~ob_explicit
    return ob_flag & ~ucb_wins, ucb_flag & (~both | ucb_wins)


def _ocb_annual_payment(
    person, period, parameters, flag_mask: np.ndarray
) -> np.ndarray:
    """Compute annualised Orphan's or Unsupported Child's Benefit for qualifying children."""
    p = parameters(period).gov.msd.orphans_unsupported_child_benefit.payment_rates
    raw_inc = calculation_amount(
        _period_only_values(
            person,
            "orphans_unsupported_child_non_earned_annual_income",
            period,
            -1.0,
        )
    )
    if not np.any(flag_mask):
        return np.zeros(person.count, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        inc_sent = raw_inc == -1.0
        if np.any(flag_mask & ~inc_sent & (raw_inc < 0.0)):
            raise ValueError(
                "orphans_unsupported_child_non_earned_annual_income must be "
                "non-negative or -1 to derive from investment_income."
            )

    age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
    fin_indep = np.asarray(
        entity_values(person, "is_financially_independent", period), dtype=bool
    )
    approved_18 = np.asarray(
        _period_only_values(
            person, "orphans_unsupported_child_approved_18_year_old", period, False
        ),
        dtype=bool,
    )
    max_child_age = float(p.eligibility.child_maximum_age)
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
        eligible_adult = adult_role & np.isfinite(age) & (age >= min_cg_age)
    bu_has_eligible_adult = (
        unit.sum(eligible_adult.astype(int), role=BenefitUnit.ADULT) > 0
    )
    caregiver_ok = np.where(explicit_bu, bu_has_eligible_adult, True)

    with np.errstate(invalid="ignore"):
        age_ok = np.isfinite(age) & (
            ((age >= 0.0) & (age < max_child_age))
            | (approved_18 & (age >= max_child_age) & (age < max_child_age + 1.0))
        )
        child_ok = flag_mask & age_ok & ~fin_indep & caregiver_ok
    if not np.any(child_ok):
        return np.zeros(person.count, dtype=np.float64)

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
            np.fmax(0.0, annual_rate - reduction),
            0.0,
        )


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
    reference = (SSA + "DLM6783190.html", SCH4_PT4)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        ob_flag, _ = _resolved_grant_flags(person, period)
        return _ocb_annual_payment(person, period, parameters, ob_flag)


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
        "diminution. Mutually exclusive with Orphan's Benefit. Non-taxable "
        "under Income Tax Act 2007 section CW 33. Earlier periods return 0."
    )
    reference = (SSA + "DLM6783194.html", SCH4_PT5)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        _, ucb_flag = _resolved_grant_flags(person, period)
        return _ocb_annual_payment(person, period, parameters, ucb_flag)

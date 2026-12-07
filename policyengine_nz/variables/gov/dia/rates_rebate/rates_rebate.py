"""Rates Rebate scheme calculation (Rates Rebate Act 1973, ss 3-5)."""

from datetime import date
from decimal import Decimal, ROUND_FLOOR

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.periods import Instant, Period
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values, iso_dates

RRA = "https://www.legislation.govt.nz/act/public/1973/0005/latest/"
DEPENDENT_CHILD_AGE_LIMIT = 18.0


def _has_recorded_explicit_input(person, name: str, period) -> bool:
    """Check explicit input while recording a store_history dependency for branches."""
    store_history = getattr(person.simulation, "_store_history", None)
    if store_history is not None:
        store_history.record_store(name, period, next_sequence_number())
    return has_explicit_input(person, name, period)


def _rating_year_end(period) -> int:
    """Return the ending calendar year of the 1 July-30 June rating year."""
    return period.start.year + 1 if period.start.month >= 7 else period.start.year


def _rating_year_periods(period) -> tuple:
    """Return equivalent annual period keys for the same 1 July-30 June rating year."""
    end_year = _rating_year_end(period)
    bare = Period((YEAR, Instant((end_year, 1, 1)), 1))
    july = Period((YEAR, Instant((end_year - 1, 7, 1)), 1))
    if period == bare:
        return (bare, july)
    if period == july:
        return (july, bare)
    return (period,)


def _preceding_tax_year(period):
    """Return the preceding NZ tax year (ending 31 March before 1 July start)."""
    end_year = _rating_year_end(period)
    return Period((YEAR, Instant((end_year - 1, 1, 1)), 1))


def _rating_period_values(person, name: str, period, default):
    """Read an input from `period` or its equivalent rating-year alias (no carry-over)."""
    for candidate in _rating_year_periods(period):
        if _has_recorded_explicit_input(person, name, candidate):
            return entity_values(person, name, candidate)
    return np.full(person.count, default)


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


def _effective_rating_age(person, period) -> np.ndarray:
    """Read per-person age for `period`, falling back to prior year for omitted rows."""
    rating_periods = _rating_year_periods(period)
    age = np.zeros(person.count, dtype=np.float64)
    known = np.zeros(person.count, dtype=bool)
    for candidate in rating_periods:
        mask = _person_explicit_mask(person, "age", candidate)
        if np.any(mask & ~known):
            vals = np.asarray(entity_values(person, "age", candidate), dtype=np.float64)
            take = mask & ~known
            age = np.where(take, vals, age)
            known |= take
    if not np.all(known):
        # Fall back to preceding tax year (preserving Core's per-person carry-over
        # even when another person supplied a current-year age) and finally Core's
        # own evaluation for `period`.
        prev_period = _preceding_tax_year(period)
        prev_vals = np.asarray(
            entity_values(person, "age", prev_period), dtype=np.float64
        )
        cur_vals = np.asarray(entity_values(person, "age", period), dtype=np.float64)
        fallback = np.where(prev_vals > 0.0, prev_vals, cur_vals)
        age = np.where(known, age, fallback)
    return age


class age_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether age was explicitly supplied for this person in this period"


class rates_rebate_is_supergold_cardholder_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether rates_rebate_is_supergold_cardholder was explicitly supplied"


class rates_rebate_is_residential_ratepayer(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Residential property ratepayer eligible to apply for Rates Rebate"
    documentation = (
        "Whether the person is an eligible residential property ratepayer "
        "applying to their territorial authority under sections 3 and 5 of "
        "the Rates Rebate Act 1973."
    )
    reference = RRA + "DLM411145.html"


class rates_payable_before_rebate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Annual residential property rates payable before rebate (s 3)"
    documentation = (
        "Annual council rates payable by the residential ratepayer for the "
        "rating year (1 July to 30 June) before any Rates Rebate. "
        "Period-specific."
    )
    reference = RRA + "DLM411145.html"
    unit = NZD


class rates_rebate_is_supergold_cardholder(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Holds a SuperGold Card (Rates Rebate s 3(1AA)(a))"
    documentation = (
        "Whether the ratepayer is a SuperGold Card holder eligible for the "
        "higher SuperGold income abatement threshold ($45,000 from 1 July "
        "2025; $46,400 from 1 July 2026). Also inferred automatically if "
        "age >= 65 or receiving_nz_super or receiving_veterans_pension."
    )
    reference = RRA + "DLM411145.html"


class rates_rebate_dependants(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1
    label = "Number of dependants for Rates Rebate threshold (s 3(1)(a)(ii))"
    documentation = (
        "Count of dependants adding $500 each to the Rates Rebate income "
        "abatement threshold under section 3(1)(a)(ii). Sentinel -1 counts "
        "linked under-18 non-financially-independent children in the benefit "
        "unit."
    )
    reference = RRA + "DLM411145.html"


class rates_rebate_household_income_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Preceding-tax-year household income override for Rates Rebate (s 4)"
    documentation = (
        "Combined preceding-tax-year income of the ratepayer and any partner "
        "or joint homeowner ordinarily resident in the property under section "
        "4 of the Rates Rebate Act 1973. Sentinel -1 sums taxable_income of "
        "the ratepayer and any linked partner in the benefit unit. "
        "Period-specific."
    )
    reference = RRA + "DLM411157.html"
    unit = NZD


def _exact_floor_div_reduction(
    income: np.ndarray, threshold: np.ndarray, divisor: float
) -> np.ndarray:
    """Compute exact floor(max(0, income - threshold) / divisor) without float drift."""
    div_dec = Decimal(str(divisor))
    out = np.empty(len(income), dtype=np.float64)
    for i in range(len(income)):
        inc = float(income[i])
        thr = float(threshold[i])
        if not np.isfinite(inc) or not np.isfinite(thr):
            out[i] = np.nan
            continue
        excess = Decimal(str(inc)) - Decimal(str(thr))
        if excess <= 0:
            out[i] = 0.0
        else:
            out[i] = float((excess / div_dec).to_integral_value(rounding=ROUND_FLOOR))
    return out


class rates_rebate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Rates Rebate"
    documentation = (
        "Annual Rates Rebate under section 3 of the Rates Rebate Act 1973 "
        "(effective from 1 July 2024, covering bare rating years 2025, 2026, "
        "and 2027 including the SuperGold Card threshold introduced 1 July "
        "2025). Formula: min(max_rebate, max(0, max(0, rates - $160) * 2/3 - "
        "floor(max(0, household_income - adjusted_threshold) / 8))). "
        "Earlier periods return 0."
    )
    reference = RRA + "DLM411145.html"
    unit = NZD

    def formula_2024_07_01(person, period, parameters):
        p = parameters(period).gov.dia.rates_rebate.rates_rebate
        rating_periods = _rating_year_periods(period)
        prev_tax_year = _preceding_tax_year(period)
        july_1 = date(_rating_year_end(period) - 1, 7, 1)

        rates = calculation_amount(
            _rating_period_values(person, "rates_payable_before_rebate", period, 0.0)
        )
        with np.errstate(invalid="ignore"):
            if np.any(rates < 0.0):
                raise ValueError("rates_payable_before_rebate must be non-negative.")

        raw_inc = calculation_amount(
            _rating_period_values(
                person, "rates_rebate_household_income_override", period, -1.0
            )
        )
        with np.errstate(invalid="ignore"):
            inc_sent = raw_inc == -1.0
            if np.any(~inc_sent & (raw_inc < 0.0)):
                raise ValueError(
                    "rates_rebate_household_income_override must be non-negative or -1."
                )

        raw_deps = np.asarray(
            _rating_period_values(person, "rates_rebate_dependants", period, -1),
            dtype=np.int64,
        )
        if np.any(raw_deps < -1):
            raise ValueError("rates_rebate_dependants must be non-negative or -1.")

        is_ratepayer = np.asarray(
            _rating_period_values(
                person, "rates_rebate_is_residential_ratepayer", period, False
            ),
            dtype=bool,
        )
        if not np.any(is_ratepayer):
            # Fall back to Core's carried-over ratepayer flag when not set on
            # either rating-year alias (preserves multi-year carry-over).
            is_ratepayer = np.asarray(
                entity_values(person, "rates_rebate_is_residential_ratepayer", period),
                dtype=bool,
            )
        if not np.any(is_ratepayer):
            return np.zeros(person.count, dtype=np.float64)

        age = _effective_rating_age(person, period)

        # Respect explicit rates_rebate_is_supergold_cardholder=False; only
        # infer SuperGold Card status from age/NZS/VP when unspecified.
        sg_explicit = np.zeros(person.count, dtype=bool)
        sg_explicit_val = np.zeros(person.count, dtype=bool)
        for candidate in rating_periods:
            mask = _person_explicit_mask(
                person, "rates_rebate_is_supergold_cardholder", candidate
            )
            if np.any(mask & ~sg_explicit):
                vals = np.asarray(
                    entity_values(
                        person, "rates_rebate_is_supergold_cardholder", candidate
                    ),
                    dtype=bool,
                )
                take = mask & ~sg_explicit
                sg_explicit_val = np.where(take, vals, sg_explicit_val)
                sg_explicit |= take

        with np.errstate(invalid="ignore"):
            inferred_supergold = (
                (np.isfinite(age) & (age >= 65.0))
                | np.asarray(
                    entity_values(person, "receiving_nz_super", period), dtype=bool
                )
                | np.asarray(
                    entity_values(person, "receiving_veterans_pension", period),
                    dtype=bool,
                )
            )
        is_supergold = np.where(sg_explicit, sg_explicit_val, inferred_supergold)

        explicit_bu = np.asarray(
            entity_values(person, "benefit_unit_is_explicit", ETERNITY), dtype=bool
        )
        unit = person.benefit_unit
        adult = person.has_role(BenefitUnit.ADULT)
        child_role = person.has_role(BenefitUnit.CHILD)
        fin_indep = np.asarray(
            entity_values(person, "is_financially_independent", period), dtype=bool
        )
        bu_ids = unit.members_entity_id
        hh_ids = person.household.members_entity_id

        # Section 2 dependant test: child under 18 on 1 July (already born on or
        # before 1 July, not yet 18 on 1 July) and ordinarily resident in the
        # same household as the ratepayer.
        given_birth = _rating_period_values(person, "child_birth_date", period, "")
        if not any(bool(str(v).strip()) for v in given_birth):
            given_birth = entity_values(person, "child_birth_date", period)
        birth_parsed = iso_dates(given_birth, "child_birth_date")
        dep_child = np.zeros(person.count, dtype=bool)
        for j in range(person.count):
            if not (explicit_bu[j] and child_role[j]) or fin_indep[j]:
                continue
            raw_b = birth_parsed[j]
            if not np.isnat(raw_b):
                b = raw_b.item()
                if b > july_1:
                    continue
                age_on_july_1 = (july_1.year - b.year) - (
                    (july_1.month, july_1.day) < (b.month, b.day)
                )
                dep_child[j] = age_on_july_1 < int(DEPENDENT_CHILD_AGE_LIMIT)
            else:
                a = float(age[j])
                dep_child[j] = np.isfinite(a) and (0.0 <= a < DEPENDENT_CHILD_AGE_LIMIT)

        linked_deps = np.zeros(person.count, dtype=np.int64)
        if np.any(dep_child):
            for i in range(person.count):
                if explicit_bu[i] and adult[i]:
                    linked_deps[i] = int(
                        np.sum(
                            dep_child & (bu_ids == bu_ids[i]) & (hh_ids == hh_ids[i])
                        )
                    )
        n_deps = np.where(raw_deps == -1, linked_deps, raw_deps)

        base_thr = np.where(
            is_supergold,
            float(p.income_abatement_threshold.supergold),
            float(p.income_abatement_threshold.standard),
        )
        adj_thr = base_thr + float(p.dependant_increment) * np.maximum(
            0, n_deps
        ).astype(np.float64)

        base_excess = float(p.base_excess_threshold)
        max_rebate = float(p.maximum_rebate)
        with np.errstate(invalid="ignore"):
            active_claim = is_ratepayer & np.isfinite(rates) & (rates > base_excess)

        # Only evaluate preceding-tax-year taxable_income when at least one
        # active ratepayer relies on derived income (inc_sent is True).
        needs_derived = active_claim & inc_sent
        if np.any(needs_derived):
            partnered = np.asarray(
                entity_values(person, "has_partner", period), dtype=bool
            )

            def partner_sum(values):
                return unit.sum(values, role=BenefitUnit.ADULT) - values

            with_partner = (
                explicit_bu
                & adult
                & (unit.sum(adult.astype(int), role=BenefitUnit.ADULT) == 2)
                & (unit.sum(partnered.astype(int), role=BenefitUnit.ADULT) == 2)
                & (partner_sum(hh_ids) == hh_ids)
            )
            unlinked_partner = needs_derived & partnered & ~with_partner
            if np.any(unlinked_partner):
                raise ValueError(
                    "Partnered Rates Rebate without a linked partner requires an "
                    "explicit rates_rebate_household_income_override."
                )

            own_inc = calculation_amount(
                entity_values(person, "taxable_income", prev_tax_year)
            )
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                own_pos = np.where(np.isfinite(own_inc), np.fmax(0.0, own_inc), np.nan)
                own_finite = np.isfinite(own_pos)
                own_clean = np.where(own_finite, own_pos, 0.0)
                partner_inc = np.where(with_partner, partner_sum(own_clean), 0.0)
                partner_nonfinite = np.where(
                    with_partner, partner_sum((~own_finite).astype(int)) > 0, False
                )
                derived_inc = np.where(
                    with_partner,
                    np.where(
                        own_finite & ~partner_nonfinite,
                        own_clean + partner_inc,
                        np.nan,
                    ),
                    own_pos,
                )
                hh_inc = np.where(inc_sent, derived_inc, raw_inc)
        else:
            hh_inc = raw_inc

        reduction = _exact_floor_div_reduction(
            hh_inc, adj_thr, float(p.income_reduction_divisor)
        )
        with np.errstate(invalid="ignore"):
            excess_rates = np.fmax(0.0, rates - base_excess)
            # Exact 2/3 multiplication matching s 3(1)(a)(i).
            before_cap = np.fmax(0.0, (excess_rates * 2.0 / 3.0) - reduction)
            capped = np.minimum(before_cap, max_rebate)
            valid = active_claim & np.isfinite(reduction)
            return np.where(valid, capped, 0.0)

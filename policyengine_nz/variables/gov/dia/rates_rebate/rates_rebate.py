"""Rates Rebate scheme calculation (Rates Rebate Act 1973, ss 3-5)."""

from datetime import date
from decimal import Decimal, ROUND_FLOOR

from policyengine_core import periods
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


def _has_post_load_set_input(person, name: str, period) -> bool:
    """Return True if Simulation.set_input updated `name` at `period` after initial load."""
    holder = person.get_holder(name)
    storage = getattr(holder, "_memory_storage", None)
    seq_map = getattr(storage, "_sequence_numbers", None)
    if not isinstance(seq_map, dict):
        return False
    cur_seq = seq_map.get(f"default:{period}")
    if cur_seq is None:
        return False
    root = getattr(person.simulation, "_root_simulation", person.simulation)
    store_history = getattr(root, "_store_history", None)
    first_stored = getattr(store_history, "_first_stored", None)
    if not isinstance(first_stored, dict):
        return False
    per_var = first_stored.get(name)
    if not isinstance(per_var, dict):
        return False
    first_seq = per_var.get(period)
    return first_seq is None or cur_seq > first_seq


def _person_explicit_mask(person, name: str, period) -> np.ndarray:
    """Return per-person mask of whether `name` was explicitly supplied at `period`."""
    if not _has_recorded_explicit_input(person, name, period):
        return np.zeros(person.count, dtype=bool)
    if _has_post_load_set_input(person, name, period):
        return np.ones(person.count, dtype=bool)
    flag_var = f"{name}_is_explicit"
    if (
        flag_var in person.simulation.tax_benefit_system.variables
        and _has_recorded_explicit_input(person, flag_var, period)
    ):
        return np.asarray(entity_values(person, flag_var, period), dtype=bool)
    return np.ones(person.count, dtype=bool)


def _rating_period_values(person, name: str, period, default, dtype=None):
    """Merge per-person inputs across equivalent rating-year keys (period & July alias)."""
    rating_periods = _rating_year_periods(period)
    known = np.zeros(person.count, dtype=bool)
    result = (
        np.full(person.count, default, dtype=dtype)
        if dtype is not None
        else np.full(person.count, default)
    )
    for candidate in rating_periods:
        mask = _person_explicit_mask(person, name, candidate)
        take = mask & ~known
        if np.any(take):
            vals = entity_values(person, name, candidate)
            if dtype is not None:
                vals = np.asarray(vals, dtype=dtype)
            result = np.where(take, vals, result)
            known |= take
    return result, known


def _prior_stored_periods(person, name: str, before_period) -> list:
    """Return stored periods strictly before `before_period` in descending order."""
    holder = person.get_holder(name)
    storage = getattr(holder, "_memory_storage", None)
    raw_arrays = getattr(storage, "_arrays", None)
    if not isinstance(raw_arrays, dict):
        return []
    found = []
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
        if cand.start < before_period.start:
            found.append(cand)
    return sorted(found, key=lambda p: p.start, reverse=True)


def _rating_carried_values(person, name: str, period, default, dtype):
    """Read per-person values across rating-year aliases with multi-year per-person carry-over."""
    values, known = _rating_period_values(person, name, period, default, dtype=dtype)
    if np.all(known):
        return values
    # Walk stored periods strictly before the rating year's July start so an
    # unrelated person's newer input never wipes out an older person's carried value.
    july_start = Period((YEAR, Instant((_rating_year_end(period) - 1, 7, 1)), 1))
    for cand in _prior_stored_periods(person, name, july_start):
        if np.all(known):
            break
        mask = _person_explicit_mask(person, name, cand)
        take = mask & ~known
        if np.any(take):
            vals = np.asarray(entity_values(person, name, cand), dtype=dtype)
            values = np.where(take, vals, values)
            known |= take
    if not np.any(known):
        return np.asarray(entity_values(person, name, period), dtype=dtype)
    return values


def _inferred_supergold(person, period) -> np.ndarray:
    """Infer SuperGold Card status from age >= 65, NZ Super, or Veteran's Pension."""
    age = _rating_carried_values(person, "age", period, 0.0, dtype=np.float64)
    nzs_flag = _rating_carried_values(
        person, "receiving_nz_super", period, False, dtype=bool
    )
    vp_flag = _rating_carried_values(
        person, "receiving_veterans_pension", period, False, dtype=bool
    )
    with np.errstate(invalid="ignore"):
        return (np.isfinite(age) & (age >= 65.0)) | nzs_flag | vp_flag


def _supergold_effective_status(person, period) -> np.ndarray:
    """Resolve effective SuperGold Card status across equivalent rating-year aliases."""
    rating_periods = _rating_year_periods(period)
    known = np.zeros(person.count, dtype=bool)
    vals = np.zeros(person.count, dtype=bool)
    for candidate in rating_periods:
        explicit_direct = _has_recorded_explicit_input(
            person, "rates_rebate_is_supergold_cardholder", candidate
        )
        # Always evaluate the variable so Core records a dependency edge for
        # warm Simulation.set_input cache invalidation.
        cur_vals = np.asarray(
            entity_values(person, "rates_rebate_is_supergold_cardholder", candidate),
            dtype=bool,
        )
        if explicit_direct:
            take = ~known
            if np.any(take):
                vals = np.where(take, cur_vals, vals)
                known |= take
        elif _has_recorded_explicit_input(
            person,
            "rates_rebate_is_supergold_cardholder_has_partial_override",
            candidate,
        ):
            mask = np.asarray(
                entity_values(
                    person,
                    "rates_rebate_is_supergold_cardholder_has_partial_override",
                    candidate,
                ),
                dtype=bool,
            )
            take = mask & ~known
            if np.any(take):
                vals = np.where(take, cur_vals, vals)
                known |= take
    if np.all(known):
        return vals
    return np.where(known, vals, _inferred_supergold(person, period))


class age_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether age was explicitly supplied for this person in this period"


class child_birth_date_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether child_birth_date was explicitly supplied"


class has_partner_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether has_partner was explicitly supplied"


class is_financially_independent_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether is_financially_independent was explicitly supplied"


class rates_payable_before_rebate_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether rates_payable_before_rebate was explicitly supplied"


class rates_rebate_dependants_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether rates_rebate_dependants was explicitly supplied"


class rates_rebate_household_income_override_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether rates_rebate_household_income_override was explicitly supplied"


class rates_rebate_is_residential_ratepayer_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether rates_rebate_is_residential_ratepayer was explicitly supplied"


class receiving_nz_super_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether receiving_nz_super was explicitly supplied"


class receiving_veterans_pension_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether receiving_veterans_pension was explicitly supplied"


class rates_rebate_is_supergold_cardholder_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partial override value for rates_rebate_is_supergold_cardholder"


class rates_rebate_is_supergold_cardholder_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether rates_rebate_is_supergold_cardholder has a partial override"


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
        "Period-specific (matches both bare year Y and year:(Y-1)-07)."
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
        "2025; $46,400 from 1 July 2026). When unspecified, inferred from "
        "age >= 65, receiving_nz_super, or receiving_veterans_pension; "
        "an explicit False overrides inference."
    )
    reference = RRA + "DLM411145.html"

    def formula(person, period, parameters):
        inferred = _inferred_supergold(person, period)
        if _has_recorded_explicit_input(
            person, "rates_rebate_is_supergold_cardholder_has_partial_override", period
        ):
            mask = np.asarray(
                entity_values(
                    person,
                    "rates_rebate_is_supergold_cardholder_has_partial_override",
                    period,
                ),
                dtype=bool,
            )
            ov = np.asarray(
                entity_values(
                    person,
                    "rates_rebate_is_supergold_cardholder_partial_override",
                    period,
                ),
                dtype=bool,
            )
            return np.where(mask, ov, inferred)
        return inferred

    formula._supports_partial_override_relocation = True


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
        "linked under-18 (on 1 July) unmarried, non-financially-independent "
        "children ordinarily resident in the same household."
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
        "4 of the Rates Rebate Act 1973. Sentinel -1 sums preceding-tax-year "
        "non-negative reportable income (without offsetting business losses "
        "against wages, and including modelled benefits and Accommodation "
        "Supplement) of the ratepayer and any co-resident linked partner. "
        "Period-specific (matches both bare year Y and year:(Y-1)-07)."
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


def _preceding_year_reportable_income(
    person, prev_tax_year, relevant_mask: np.ndarray
) -> np.ndarray:
    """Compute preceding-tax-year Rates Rebate reportable income per person.

    Disallows offsetting business/investment losses against wages (per RRA s 2
    and the official Rates Rebate application form), includes Accommodation
    Supplement and taxable benefits only when held by a relevant person (so
    unrelated households with broken benefit inputs cannot abort valid claims),
    and respects explicit `taxable_income` overrides.
    """
    n = person.count
    tbs_vars = person.simulation.tax_benefit_system.variables

    # Explicit taxable_income overrides (full or partial) take precedence for
    # overridden rows while checking finiteness before flooring finite losses.
    ti_ov_mask = np.zeros(n, dtype=bool)
    ti_ov_vals = np.zeros(n, dtype=np.float64)
    if _has_recorded_explicit_input(person, "taxable_income", prev_tax_year):
        ti_ov_mask[:] = True
        ti_ov_vals = calculation_amount(
            entity_values(person, "taxable_income", prev_tax_year)
        )
    elif _has_recorded_explicit_input(
        person, "taxable_income_has_partial_override", prev_tax_year
    ):
        ti_ov_mask = np.asarray(
            entity_values(person, "taxable_income_has_partial_override", prev_tax_year),
            dtype=bool,
        )
        if np.any(ti_ov_mask):
            ti_ov_vals = calculation_amount(
                entity_values(person, "taxable_income_partial_override", prev_tax_year)
            )

    def _nonneg_component(var_name: str) -> np.ndarray:
        vals = calculation_amount(entity_values(person, var_name, prev_tax_year))
        with np.errstate(invalid="ignore"):
            return np.where(np.isfinite(vals), np.fmax(0.0, vals), np.nan)

    total = np.zeros(n, dtype=np.float64)
    if np.any(relevant_mask & ~ti_ov_mask):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            total = (
                _nonneg_component("employment_income")
                + _nonneg_component("self_employment_income")
                + _nonneg_component("investment_income")
            )
            # Only evaluate modelled benefit / AS formulas if at least one
            # relevant (non-overridden) person could receive that payment, so
            # unrelated households' invalid benefit inputs never abort the batch.
            check_rows = relevant_mask & ~ti_ov_mask
            for flag_var, pay_vars in (
                ("receiving_nz_super", ("nz_superannuation",)),
                (
                    "receiving_jobseeker_support",
                    ("jobseeker_support", "jobseeker_support_tax"),
                ),
                (
                    "receiving_sole_parent_support",
                    ("sole_parent_support", "sole_parent_support_tax"),
                ),
                (
                    "receiving_supported_living_payment",
                    ("supported_living_payment", "supported_living_payment_tax"),
                ),
            ):
                if pay_vars[0] not in tbs_vars:
                    continue
                if flag_var == "receiving_supported_living_payment" and (
                    prev_tax_year.start.date < date(2026, 4, 1)
                ):
                    need_eval = any(
                        has_explicit_input(person, pv, prev_tax_year) for pv in pay_vars
                    )
                else:
                    flag_vals = (
                        np.asarray(
                            entity_values(person, flag_var, prev_tax_year), dtype=bool
                        )
                        if flag_var in tbs_vars
                        else np.zeros(n, dtype=bool)
                    )
                    need_eval = bool(np.any(check_rows & flag_vals)) or any(
                        has_explicit_input(person, pv, prev_tax_year) for pv in pay_vars
                    )
                if need_eval:
                    for pv in pay_vars:
                        if pv in tbs_vars:
                            total = total + _nonneg_component(pv)

            if "accommodation_supplement" in tbs_vars:
                as_costs = (
                    calculation_amount(
                        entity_values(
                            person,
                            "accommodation_supplement_weekly_costs",
                            prev_tax_year,
                        )
                    )
                    if "accommodation_supplement_weekly_costs" in tbs_vars
                    else np.zeros(n, dtype=np.float64)
                )
                need_as = bool(
                    has_explicit_input(
                        person, "accommodation_supplement", prev_tax_year
                    )
                    or np.any(check_rows & np.isfinite(as_costs) & (as_costs > 0.0))
                )
                if need_as:
                    total = total + _nonneg_component("accommodation_supplement")

    with np.errstate(invalid="ignore"):
        ov_pos = np.where(np.isfinite(ti_ov_vals), np.fmax(0.0, ti_ov_vals), np.nan)
        return np.where(ti_ov_mask, ov_pos, total)


class rates_rebate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Rates Rebate"
    documentation = (
        "Annual Rates Rebate under section 3 of the Rates Rebate Act 1973 "
        "(effective from 1 July 2024, covering rating years 2024-25, 2025-26, "
        "and 2026-27 under either bare year Y or year:(Y-1)-07). Formula: "
        "min(max_rebate, max(0, max(0, rates - $160) * rebate_proportion - "
        "floor(max(0, household_income - adjusted_threshold) / 8))). "
        "Earlier periods return 0."
    )
    reference = RRA + "DLM411145.html"
    unit = NZD

    def formula_2024_07_01(person, period, parameters):
        p = parameters(period).gov.dia.rates_rebate.rates_rebate
        prev_tax_year = _preceding_tax_year(period)
        july_1 = date(_rating_year_end(period) - 1, 7, 1)

        raw_rates, _ = _rating_period_values(
            person, "rates_payable_before_rebate", period, 0.0, dtype=np.float64
        )
        rates = calculation_amount(raw_rates)
        with np.errstate(invalid="ignore"):
            if np.any(rates < 0.0):
                raise ValueError("rates_payable_before_rebate must be non-negative.")

        raw_inc_arr, _ = _rating_period_values(
            person,
            "rates_rebate_household_income_override",
            period,
            -1.0,
            dtype=np.float64,
        )
        raw_inc = calculation_amount(raw_inc_arr)
        with np.errstate(invalid="ignore"):
            inc_sent = raw_inc == -1.0
            if np.any(~inc_sent & (raw_inc < 0.0)):
                raise ValueError(
                    "rates_rebate_household_income_override must be non-negative or -1."
                )

        raw_deps, _ = _rating_period_values(
            person, "rates_rebate_dependants", period, -1, dtype=np.int64
        )
        if np.any(raw_deps < -1):
            raise ValueError("rates_rebate_dependants must be non-negative or -1.")

        is_ratepayer = _rating_carried_values(
            person, "rates_rebate_is_residential_ratepayer", period, False, dtype=bool
        )
        base_excess = float(p.base_excess_threshold)
        with np.errstate(invalid="ignore"):
            active_claim = is_ratepayer & np.isfinite(rates) & (rates > base_excess)
        if not np.any(active_claim):
            return np.zeros(person.count, dtype=np.float64)

        age = _rating_carried_values(person, "age", period, 0.0, dtype=np.float64)

        # Respect explicit rates_rebate_is_supergold_cardholder=False (including
        # post-load Simulation.set_input); only infer SuperGold status when unspecified.
        is_supergold = _supergold_effective_status(person, period)

        explicit_bu = np.asarray(
            entity_values(person, "benefit_unit_is_explicit", ETERNITY), dtype=bool
        )
        unit = person.benefit_unit
        adult = person.has_role(BenefitUnit.ADULT)
        child_role = person.has_role(BenefitUnit.CHILD)
        fin_indep = _rating_carried_values(
            person, "is_financially_independent", period, False, dtype=bool
        )
        partnered = _rating_carried_values(
            person, "has_partner", period, False, dtype=bool
        )
        bu_ids = unit.members_entity_id
        hh_ids = person.household.members_entity_id

        # Section 2 dependant test: child under 18 on 1 July (already born on or
        # before 1 July, not yet 18 on 1 July), unmarried/unpartnered, not
        # financially independent, and ordinarily resident in the same household.
        given_birth, birth_known = _rating_period_values(
            person, "child_birth_date", period, ""
        )
        if not np.any(birth_known):
            given_birth = entity_values(person, "child_birth_date", period)
        birth_parsed = iso_dates(given_birth, "child_birth_date")

        # O(N) accumulator keyed by (benefit_unit_id, household_id).
        dep_counts: dict[tuple[int, int], int] = {}
        child_candidates = np.flatnonzero(
            explicit_bu & child_role & ~fin_indep & ~partnered
        )
        for j in child_candidates:
            raw_b = birth_parsed[j]
            if not np.isnat(raw_b):
                b = raw_b.item()
                if b > july_1:
                    continue
                age_on_july_1 = (july_1.year - b.year) - (
                    (july_1.month, july_1.day) < (b.month, b.day)
                )
                ok = age_on_july_1 < int(DEPENDENT_CHILD_AGE_LIMIT)
            else:
                a = float(age[j])
                ok = np.isfinite(a) and (0.0 <= a < DEPENDENT_CHILD_AGE_LIMIT)
            if ok:
                key = (int(bu_ids[j]), int(hh_ids[j]))
                dep_counts[key] = dep_counts.get(key, 0) + 1

        linked_deps = np.zeros(person.count, dtype=np.int64)
        if dep_counts:
            for i in np.flatnonzero(
                active_claim & (raw_deps == -1) & explicit_bu & adult
            ):
                linked_deps[i] = dep_counts.get((int(bu_ids[i]), int(hh_ids[i])), 0)
        n_deps = np.where(raw_deps == -1, linked_deps, raw_deps)

        base_thr = np.where(
            is_supergold,
            float(p.income_abatement_threshold.supergold),
            float(p.income_abatement_threshold.standard),
        )
        adj_thr = base_thr + float(p.dependant_increment) * np.maximum(
            0, n_deps
        ).astype(np.float64)

        # Only evaluate preceding-tax-year reportable income when at least one
        # active ratepayer relies on derived income (inc_sent is True).
        needs_derived = active_claim & inc_sent
        if np.any(needs_derived):

            def partner_sum(values):
                return unit.sum(values, role=BenefitUnit.ADULT) - values

            bu_adult_count = unit.sum(adult.astype(int), role=BenefitUnit.ADULT)
            bu_has_linked_partner = explicit_bu & adult & (bu_adult_count == 2)
            # In an explicit 2-adult benefit unit, partners living in the SAME
            # household combine income (even if only one set has_partner=True);
            # a linked partner in a DIFFERENT household is non-resident per s 4
            # and excluded without raising an unlinked-partner error.
            same_hh_partner = bu_has_linked_partner & (partner_sum(hh_ids) == hh_ids)
            with_partner = same_hh_partner & (
                unit.sum(partnered.astype(int), role=BenefitUnit.ADULT) >= 1
            )
            unlinked_partner = needs_derived & partnered & ~bu_has_linked_partner
            if np.any(unlinked_partner):
                raise ValueError(
                    "Partnered Rates Rebate without a linked partner requires an "
                    "explicit rates_rebate_household_income_override."
                )

            partner_of_derived = with_partner & (
                partner_sum(needs_derived.astype(int)) > 0
            )
            relevant_for_income = needs_derived | partner_of_derived
            own_pos = _preceding_year_reportable_income(
                person, prev_tax_year, relevant_for_income
            )
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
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
        max_rebate = float(p.maximum_rebate)
        rebate_prop = float(p.rates_rebate_proportion)
        with np.errstate(invalid="ignore"):
            excess_rates = np.fmax(0.0, rates - base_excess)
            before_cap = np.fmax(0.0, (excess_rates * rebate_prop) - reduction)
            capped = np.minimum(before_cap, max_rebate)
            valid = active_claim & np.isfinite(reduction)
            return np.where(valid, capped, 0.0)

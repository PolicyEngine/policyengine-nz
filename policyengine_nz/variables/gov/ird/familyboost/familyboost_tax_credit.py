"""FamilyBoost tax credit for licensed early childhood education fees.

Statutory basis: Income Tax Act 2007, Subpart MH (sections MH 1-MH 5),
introduced from 1 July 2024 by the Taxation (Budget Measures) Act 2024 (s 14),
amended retrospectively by the Taxation (Annual Rates for 2024-25, Emergency
Response, and Remedial Measures) Act 2025 (ss 111-112), and expanded from
1 July 2025 by the Income Tax (FamilyBoost) Amendment Act 2025 (2025 No 50).
"""

from datetime import date
from decimal import Decimal, localcontext

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.periods import instant
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

BUDGET_2024_URL = (
    "https://www.legislation.govt.nz/act/public/2024/0019/latest/LMS964702.html"
)
REMEDIAL_2025_URL = (
    "https://www.legislation.govt.nz/act/public/2025/0009/latest/LMS978264.html"
)
EXPANSION_2025_URL = "https://www.legislation.govt.nz/act/public/2025/50/en/latest/"
QUARTERS_PER_YEAR = 4.0
_DERIVED_INCOME_COMPONENTS = (
    "employment_income",
    "self_employment_income",
    "investment_income",
    "nz_superannuation",
    "jobseeker_support",
    "jobseeker_support_tax",
    "sole_parent_support",
    "sole_parent_support_tax",
    "supported_living_payment",
    "supported_living_payment_tax",
    "youth_payment",
    "youth_payment_tax",
    "young_parent_payment",
    "young_parent_payment_tax",
)


def _tax_year_quarter_starts(period) -> tuple[date, date, date, date]:
    """Return the four calendar-quarter start dates inside the NZ tax year."""
    start = period.start.date
    if start.month == 1 and start.day == 1:
        y = start.year - 1
    elif start.month >= 4:
        y = start.year
    else:
        y = start.year - 1
    return (
        date(y, 4, 1),
        date(y, 7, 1),
        date(y, 10, 1),
        date(y + 1, 1, 1),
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


def _sum_decimal_float64(components: list[np.ndarray]) -> np.ndarray:
    """Sum currency arrays in high-precision Decimal to prevent cent drift and cancellation."""
    n = len(components[0])
    out = np.empty(n, dtype=np.float64)
    with localcontext() as ctx:
        ctx.prec = 50
        for i in range(n):
            total = Decimal(0)
            finite = True
            for c_val in components:
                v = float(c_val[i])
                if not np.isfinite(v):
                    finite = False
                    break
                total += Decimal(str(v))
            if not finite:
                out[i] = np.nan
            else:
                out[i] = max(0.0, float(total))
    return out


def _has_nonfinite_income_component(person, period) -> np.ndarray:
    """Return mask of people with any nonfinite underlying modelled income component."""
    nonfinite = np.zeros(person.count, dtype=bool)
    tbs_vars = person.simulation.tax_benefit_system.variables
    for comp in _DERIVED_INCOME_COMPONENTS:
        if comp not in tbs_vars:
            continue
        vals = np.asarray(entity_values(person, comp, period))
        nonfinite |= ~np.isfinite(vals)
    return nonfinite


def _branch_wrote_period(person, name: str, period) -> bool:
    """Return True if a non-default branch directly wrote ``(name, period)``."""
    cur = person.simulation
    holder = cur.get_holder(name)
    mem = getattr(holder, "_memory_storage", None)
    disk = getattr(holder, "_disk_storage", None)
    mem_arrays = getattr(mem, "_arrays", {}) if mem is not None else {}
    disk_seqs = getattr(disk, "_sequence_numbers", {}) if disk is not None else {}
    while cur is not None:
        bname = getattr(cur, "branch_name", "default")
        if bname != "default":
            mem_key = f"{bname}:{period}"
            disk_key = f"{bname}_{period}"
            if mem_key in mem_arrays or disk_key in disk_seqs or mem_key in disk_seqs:
                return True
        cur = getattr(cur, "parent_branch", None)
    return False


def _input_overwritten_after_load(person, name: str, period) -> bool:
    """Return True if ``(name, period)`` was written via set_input after load."""
    if _branch_wrote_period(person, name, period):
        return True
    root = person.simulation
    while getattr(root, "parent_branch", None) is not None:
        root = root.parent_branch
    store_history = getattr(root, "_store_history", None)
    first_stored = getattr(store_history, "_first_stored", {}).get(name, {}).get(period)
    if first_stored is None:
        return False
    holder = root.get_holder(name)
    mem = getattr(holder, "_memory_storage", None)
    disk = getattr(holder, "_disk_storage", None)
    mem_seqs = getattr(mem, "_sequence_numbers", {}) if mem is not None else {}
    disk_seqs = getattr(disk, "_sequence_numbers", {}) if disk is not None else {}
    key_colon = f"default:{period}"
    key_under = f"default_{period}"
    cur_seq = mem_seqs.get(key_colon)
    if cur_seq is None:
        cur_seq = disk_seqs.get(key_under, disk_seqs.get(key_colon))
    return cur_seq is not None and cur_seq > first_stored


def _is_abolished_or_neutralized(sim, var, period) -> bool:
    """Match Core's neutralization and gov.abolitions parameter checks."""
    if getattr(var, "is_neutralized", False):
        return True
    try:
        return bool(sim.tax_benefit_system.parameters(period).gov.abolitions[var.name])
    except Exception:
        return False


def _coerce_person_float64(raw, count: int) -> np.ndarray:
    """Coerce scalar, 1-D, or column-shaped formula output into 1-D float64."""
    arr = np.asarray(raw)
    if arr.ndim == 0:
        arr = np.broadcast_to(arr, (count,))
    elif arr.size == count:
        arr = arr.reshape((count,))
    else:
        arr = np.broadcast_to(arr, (count,))
    return np.asarray(calculation_amount(arr), dtype=np.float64)


def _calculate_taxable_formula_float64(person, period) -> np.ndarray:
    """Evaluate Core's taxable_income formula in float64 matching Core's semantics."""
    sim = person.simulation
    var = sim.tax_benefit_system.variables.get("taxable_income")
    if var is None:
        return np.zeros(person.count, dtype=np.float64)
    default_val = float(var.default_value)
    if _is_abolished_or_neutralized(sim, var, period):
        return np.full(person.count, default_val, dtype=np.float64)
    if getattr(var, "end", None) is not None and period.start.date > var.end:
        if not _has_recorded_explicit_input(person, "taxable_income", period):
            return _coerce_person_float64(
                entity_values(person, "taxable_income", period), person.count
            )
        return np.full(person.count, default_val, dtype=np.float64)
    defined_mask = None
    if getattr(var, "defined_for", None) is not None:
        defined_vals = np.asarray(
            sim.calculate(var.defined_for, period, map_to=var.entity.key)
        )
        with np.errstate(invalid="ignore"):
            defined_mask = defined_vals > 0
        if not np.any(defined_mask):
            return np.full(person.count, default_val, dtype=np.float64)
    raw = sim._run_formula(var, person, period)
    if raw is None:
        if not _has_recorded_explicit_input(person, "taxable_income", period):
            vals = _coerce_person_float64(
                entity_values(person, "taxable_income", period), person.count
            )
        else:
            vals = np.full(person.count, default_val, dtype=np.float64)
    else:
        vals = _coerce_person_float64(raw, person.count)
    if defined_mask is not None:
        vals = np.where(defined_mask, vals, default_val)
    return vals


def _taxable_income_float64(person, period) -> np.ndarray:
    """Read non-negative annual taxable_income in float64 via Core, isolating partial overrides."""
    sim = person.simulation
    var = sim.tax_benefit_system.variables.get("taxable_income")
    if var is None:
        return np.zeros(person.count, dtype=np.float64)
    if _is_abolished_or_neutralized(sim, var, period):
        default_val = float(var.default_value)
        clean_default = max(0.0, default_val) if np.isfinite(default_val) else np.nan
        return np.full(person.count, clean_default, dtype=np.float64)
    if getattr(var, "end", None) is not None and period.start.date > var.end:
        raw = np.asarray(entity_values(person, "taxable_income", period))
        vals = _coerce_person_float64(raw, person.count)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return np.where(np.isfinite(vals), np.fmax(0.0, vals), np.nan)

    has_partial_mask = _has_recorded_explicit_input(
        person, "taxable_income_has_partial_override", period
    )
    override_mask = (
        np.asarray(
            entity_values(person, "taxable_income_has_partial_override", period),
            dtype=bool,
        )
        if has_partial_mask
        else np.zeros(person.count, dtype=bool)
    )
    formula_fn = var.get_formula(period)
    has_declarative = bool(
        getattr(var, "adds", None) or getattr(var, "subtracts", None)
    )
    has_defined_for = getattr(var, "defined_for", None) is not None
    is_baseline = bool(
        formula_fn is not None
        and getattr(formula_fn, "_supports_partial_override_relocation", False)
        and not has_defined_for
        and not has_declarative
    )

    if _has_recorded_explicit_input(person, "taxable_income", period):
        stored_raw = np.asarray(entity_values(person, "taxable_income", period))
        stored_vals = _coerce_person_float64(stored_raw, person.count)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            stored_clean = np.where(
                np.isfinite(stored_vals), np.fmax(0.0, stored_vals), np.nan
            )
            default_val = float(var.default_value)
            omitted_changed = np.any(~override_mask & (stored_vals != default_val))
        # Custom-formula / declarative / defined_for reform kept explicit inputs
        # on taxable_income while recording omitted rows in the partial mask.
        if (
            has_partial_mask
            and np.any(~override_mask)
            and not omitted_changed
            and not _input_overwritten_after_load(person, "taxable_income", period)
            and (formula_fn is not None or has_declarative)
            and not is_baseline
        ):
            derived_vals = _calculate_taxable_formula_float64(person, period)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                derived_clean = np.where(
                    np.isfinite(derived_vals), np.fmax(0.0, derived_vals), np.nan
                )
            return np.where(override_mask, stored_clean, derived_clean)
        return stored_clean

    # Evaluate formula directly in float64 (preserving exact cents above $131k
    # before Core's float32 storage cache rounds them); fall back to Core's
    # entity_values when no formula/declarative rule applies so auto_carry_over
    # works natively.
    if formula_fn is None and not has_declarative:
        raw = np.asarray(entity_values(person, "taxable_income", period))
        formula_vals = _coerce_person_float64(raw, person.count)
    else:
        formula_vals = _calculate_taxable_formula_float64(person, period)
    if (
        has_partial_mask
        and np.any(override_mask)
        and not is_baseline
        and _has_recorded_explicit_input(
            person, "taxable_income_partial_override", period
        )
    ):
        reloc_raw = np.asarray(
            entity_values(person, "taxable_income_partial_override", period)
        )
        reloc_vals = _coerce_person_float64(reloc_raw, person.count)
        formula_vals = np.where(override_mask, reloc_vals, formula_vals)
    nonfinite_comp = (
        _has_nonfinite_income_component(person, period)
        if is_baseline
        else np.zeros(person.count, dtype=bool)
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        vals_clean = np.where(
            np.isfinite(formula_vals) & (~nonfinite_comp | override_mask),
            np.fmax(0.0, formula_vals),
            np.nan,
        )
    return vals_clean


def _has_explicit_benefit_units(person) -> np.ndarray:
    """Return per-person mask indicating explicitly modelled benefit units."""
    return np.asarray(
        entity_values(person, "benefit_unit_is_explicit", ETERNITY), dtype=bool
    )


def _linked_partner_context(person, period, separated: np.ndarray):
    """Identify linked relationship partners in an explicitly defined two-adult benefit unit."""
    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    has_partner = np.asarray(entity_values(person, "has_partner", period), dtype=bool)
    active_partner = has_partner & ~separated
    explicit_bu = _has_explicit_benefit_units(person)

    # Only link two adults when benefit_units are explicitly defined (never
    # via Core's omitted-unit fallback, which assigns children the ADULT role).
    two_adult = adult & (unit.sum(adult, role=BenefitUnit.ADULT) == 2) & explicit_bu
    person_idx = np.arange(person.count, dtype=np.int64)
    partner_idx = np.asarray(
        unit.sum(person_idx, role=BenefitUnit.ADULT) - person_idx, dtype=np.int64
    )
    safe_two_adult_idx = np.where(two_adult, partner_idx, person_idx)

    partner_separated = np.where(two_adult, separated[safe_two_adult_idx], False)
    with_partner = two_adult & ~separated & ~partner_separated
    effective_partner = active_partner | with_partner

    def partner_value(values, default=0.0):
        arr = np.asarray(values)
        return np.where(with_partner, arr[safe_two_adult_idx], default)

    return with_partner, effective_partner, partner_value


def _resolve_couple_income_override(
    raw_values: np.ndarray, with_partner: np.ndarray, partner_value, label: str
) -> tuple[np.ndarray, np.ndarray]:
    """Share a single-partner override across a linked couple and reject conflicts."""
    with np.errstate(invalid="ignore"):
        own_sent = raw_values == -1.0
        partner_has_ov = np.asarray(partner_value(~own_sent, False), dtype=bool)
        partner_ov_val = np.asarray(partner_value(raw_values, -1.0), dtype=np.float64)
        both_ov = with_partner & ~own_sent & partner_has_ov
        if np.any(both_ov):
            conflict = both_ov & ~(
                np.isclose(raw_values, partner_ov_val, rtol=0.0, atol=1e-6)
                | (np.isnan(raw_values) & np.isnan(partner_ov_val))
            )
            if np.any(conflict):
                raise ValueError(
                    f"Linked partners supplied conflicting {label} overrides."
                )
        resolved = np.where(
            with_partner & own_sent & partner_has_ov, partner_ov_val, raw_values
        )
        resolved_sent = resolved == -1.0
    return resolved, resolved_sent


class familyboost_annual_ece_fees(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Annual licensed early childhood education fees (FamilyBoost)"
    documentation = (
        "Annual licensed early childhood service fees incurred by a qualifying "
        "caregiver for enrolled children under Income Tax Act 2007 ss MH 2 "
        "and MH 3(1) (including optional charges, excluding donations, and net "
        "of 20 Hours ECE, Childcare Subsidy, and other subsidies). Uniform "
        "microsimulation fallback split evenly across the four quarters of the "
        "tax year unless overridden per quarter via "
        "familyboost_ece_fees_q1..q4. Period-specific."
    )
    reference = (BUDGET_2024_URL, REMEDIAL_2025_URL)
    unit = NZD


class familyboost_quarterly_tax_credit_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Combined quarterly FamilyBoost tax credit income override (s MH 4)"
    documentation = (
        "Uniform quarterly combined tax credit income for the person and their "
        "relationship partner under Income Tax Act 2007 s MH 4, used for every "
        "quarter unless overridden per quarter via "
        "familyboost_tax_credit_income_q1..q4. Sentinel -1 derives 25% of "
        "combined annual taxable income (including a linked partner's taxable "
        "income under s MH 4(7)). Because PolicyEngine Core stores currency "
        "variables in float32, individual taxable_income values are exact to "
        "the cent up to $131,072 (and exact for whole dollars up to $16.7M); "
        "supply this quarterly override when sub-cent precision above "
        "$131,072 matters near the abatement threshold. Period-specific."
    )
    reference = (BUDGET_2024_URL, REMEDIAL_2025_URL)
    unit = NZD


class familyboost_is_nz_resident(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = True
    label = "Resident in New Zealand for FamilyBoost (s MH 3(1)(c))"
    documentation = (
        "Whether the person is resident in New Zealand for FamilyBoost under "
        "section MH 3(1)(c) of the Income Tax Act 2007. Defaults to True and "
        "is period-specific (does not auto-carry across tax years)."
    )
    reference = (BUDGET_2024_URL, REMEDIAL_2025_URL)


class familyboost_separated_no_partner_at_quarter_end(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Separated with no partner at quarter end (ss MH 3(7), MH 4(8))"
    documentation = (
        "Uniform-across-quarters fallback indicating whether the person is "
        "separated from their relationship partner and has no relationship "
        "partner at quarter end, disapplying the couple claimant bar "
        "(s MH 3(7)) and partner income aggregation (s MH 4(8)). Override for "
        "individual quarters via familyboost_separated_at_quarter_end_q1..q4. "
        "Period-specific."
    )
    reference = REMEDIAL_2025_URL


class familyboost_partner_is_claimant(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Relationship partner is the couple's FamilyBoost claimant (s MH 3(6))"
    documentation = (
        "Uniform-across-quarters fallback indicating whether the person's "
        "relationship partner is the couple's FamilyBoost claimant for the "
        "period, barring a second credit under s MH 3(6) while still "
        "aggregating both partners' household ECE fees onto the claiming "
        "partner. Override per quarter via "
        "familyboost_partner_is_claimant_q1..q4. Period-specific."
    )
    reference = (BUDGET_2024_URL, REMEDIAL_2025_URL)


def _make_quarter_fee_var(q: int, label_q: str):
    class _QuarterFees(Variable):
        value_type = float
        entity = Person
        definition_period = YEAR
        quantity_type = QuantityType.STOCK
        default_value = -1.0
        label = f"FamilyBoost licensed ECE fees for tax-year quarter {q} ({label_q})"
        documentation = (
            f"Qualifying caregiver's licensed ECE fees (net of subsidies) for "
            f"quarter {q} ({label_q}) of the NZ tax year under Income Tax Act "
            "2007 ss MH 2 and MH 3(1). Sentinel -1 uses one-quarter of "
            "familyboost_annual_ece_fees. Period-specific."
        )
        reference = (BUDGET_2024_URL, REMEDIAL_2025_URL)
        unit = NZD

    _QuarterFees.__name__ = f"familyboost_ece_fees_q{q}"
    return _QuarterFees


def _make_quarter_income_var(q: int, label_q: str):
    class _QuarterIncome(Variable):
        value_type = float
        entity = Person
        definition_period = YEAR
        quantity_type = QuantityType.STOCK
        default_value = -1.0
        label = f"FamilyBoost tax credit income for tax-year quarter {q} ({label_q})"
        documentation = (
            f"Combined quarterly tax credit income under Income Tax Act 2007 "
            f"s MH 4 for quarter {q} ({label_q}) of the NZ tax year. Sentinel "
            "-1 falls back to familyboost_quarterly_tax_credit_income or 25% "
            "of combined annual taxable income. Period-specific."
        )
        reference = (BUDGET_2024_URL, REMEDIAL_2025_URL)
        unit = NZD

    _QuarterIncome.__name__ = f"familyboost_tax_credit_income_q{q}"
    return _QuarterIncome


def _make_quarter_separated_var(q: int, label_q: str):
    class _QuarterSeparated(Variable):
        value_type = float
        entity = Person
        definition_period = YEAR
        quantity_type = QuantityType.STOCK
        default_value = -1.0
        label = f"Separated with no partner at end of quarter {q} ({label_q})"
        documentation = (
            f"Quarter-specific override of separation status at the end of "
            f"quarter {q} ({label_q}) under Income Tax Act 2007 ss MH 3(7) "
            "and MH 4(8). Accepts True/1, False/0, or sentinel -1 (default) "
            "to fall back to familyboost_separated_no_partner_at_quarter_end. "
            "Any other value raises ValueError. Period-specific."
        )
        reference = REMEDIAL_2025_URL

    _QuarterSeparated.__name__ = f"familyboost_separated_at_quarter_end_q{q}"
    return _QuarterSeparated


def _make_quarter_partner_claimant_var(q: int, label_q: str):
    class _QuarterPartnerClaimant(Variable):
        value_type = float
        entity = Person
        definition_period = YEAR
        quantity_type = QuantityType.STOCK
        default_value = -1.0
        label = f"Partner is FamilyBoost claimant for quarter {q} ({label_q})"
        documentation = (
            f"Quarter-specific override indicating whether the person's "
            f"relationship partner is the couple's FamilyBoost claimant for "
            f"quarter {q} ({label_q}) under Income Tax Act 2007 s MH 3(6). "
            "Accepts True/1, False/0, or sentinel -1 (default) to fall back "
            "to familyboost_partner_is_claimant. Any other value raises "
            "ValueError. Period-specific."
        )
        reference = (BUDGET_2024_URL, REMEDIAL_2025_URL)

    _QuarterPartnerClaimant.__name__ = f"familyboost_partner_is_claimant_q{q}"
    return _QuarterPartnerClaimant


familyboost_ece_fees_q1 = _make_quarter_fee_var(1, "Apr-Jun")
familyboost_ece_fees_q2 = _make_quarter_fee_var(2, "Jul-Sep")
familyboost_ece_fees_q3 = _make_quarter_fee_var(3, "Oct-Dec")
familyboost_ece_fees_q4 = _make_quarter_fee_var(4, "Jan-Mar")

familyboost_tax_credit_income_q1 = _make_quarter_income_var(1, "Apr-Jun")
familyboost_tax_credit_income_q2 = _make_quarter_income_var(2, "Jul-Sep")
familyboost_tax_credit_income_q3 = _make_quarter_income_var(3, "Oct-Dec")
familyboost_tax_credit_income_q4 = _make_quarter_income_var(4, "Jan-Mar")

familyboost_separated_at_quarter_end_q1 = _make_quarter_separated_var(1, "Apr-Jun")
familyboost_separated_at_quarter_end_q2 = _make_quarter_separated_var(2, "Jul-Sep")
familyboost_separated_at_quarter_end_q3 = _make_quarter_separated_var(3, "Oct-Dec")
familyboost_separated_at_quarter_end_q4 = _make_quarter_separated_var(4, "Jan-Mar")

familyboost_partner_is_claimant_q1 = _make_quarter_partner_claimant_var(1, "Apr-Jun")
familyboost_partner_is_claimant_q2 = _make_quarter_partner_claimant_var(2, "Jul-Sep")
familyboost_partner_is_claimant_q3 = _make_quarter_partner_claimant_var(3, "Oct-Dec")
familyboost_partner_is_claimant_q4 = _make_quarter_partner_claimant_var(4, "Jan-Mar")


def _resolve_quarter_bool(person, q_var: str, annual_vals: np.ndarray, period):
    """Apply per-person explicit quarter bool override (-1 fallback, 0/1) on annual fallback."""
    if not _has_recorded_explicit_input(person, q_var, period):
        return annual_vals
    q_raw = np.asarray(entity_values(person, q_var, period), dtype=np.float64)
    valid = (q_raw == -1.0) | (q_raw == 0.0) | (q_raw == 1.0)
    if np.any(~valid):
        raise ValueError(
            f"{q_var} must be True/1, False/0, or -1 to inherit the annual fallback."
        )
    return np.where(q_raw == -1.0, annual_vals, q_raw == 1.0)


class familyboost_tax_credit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "FamilyBoost tax credit"
    documentation = (
        "Annual FamilyBoost tax credit under Subpart MH (ss MH 1-MH 5) of the "
        "Income Tax Act 2007, summed across the four calendar quarters of the "
        "NZ tax year (Apr-Jun, Jul-Sep, Oct-Dec, Jan-Mar). Positive ECE fee "
        "inputs presuppose a qualifying caregiver under s MH 3(1) and fees "
        "net of subsidies under s MH 2. Uniform annual inputs provide a "
        "microsimulation fallback across all four quarters, and quarter-"
        "specific inputs (familyboost_ece_fees_q1..q4, "
        "familyboost_tax_credit_income_q1..q4, "
        "familyboost_separated_at_quarter_end_q1..q4, and "
        "familyboost_partner_is_claimant_q1..q4) override individual quarters. "
        "Applies the 25% / $975 quarterly regime from 1 July 2024 to 30 June "
        "2025 and the 40% / $1,560 quarterly regime from 1 July 2025 onwards, "
        "using the statutory lesser-of abatement (s MH 3(3)), complete-dollar "
        "flooring (s MH 5(2)), and explicit cut-out (s MH 5(3)). Link "
        "relationship partners explicitly as the two adults of a benefit unit "
        "for couple aggregation and single-claimant deduplication."
    )
    reference = (BUDGET_2024_URL, REMEDIAL_2025_URL, EXPANSION_2025_URL)
    unit = NZD

    def formula_2024_04_01(person, period, parameters):
        # Validate annual fallback inputs consistently across all records.
        annual_fees = calculation_amount(
            _period_only_values(person, "familyboost_annual_ece_fees", period, 0.0)
        )
        raw_annual_q_income = calculation_amount(
            _period_only_values(
                person, "familyboost_quarterly_tax_credit_income", period, -1.0
            )
        )
        with np.errstate(invalid="ignore"):
            if np.any(annual_fees < 0.0):
                raise ValueError("familyboost_annual_ece_fees cannot be negative.")
            annual_inc_sentinel = raw_annual_q_income == -1.0
            if np.any(~annual_inc_sentinel & (raw_annual_q_income < 0.0)):
                raise ValueError(
                    "familyboost_quarterly_tax_credit_income must be non-negative "
                    "or -1 to derive from taxable_income."
                )

        # Validate all quarter-specific inputs consistently across all records.
        q_fees_inputs = []
        q_inc_raw_inputs = []
        for q in (1, 2, 3, 4):
            f_name = f"familyboost_ece_fees_q{q}"
            qf_raw = calculation_amount(
                _period_only_values(person, f_name, period, -1.0)
            )
            with np.errstate(invalid="ignore"):
                qf_sent = qf_raw == -1.0
                if np.any(~qf_sent & (qf_raw < 0.0)):
                    raise ValueError(
                        f"{f_name} must be non-negative or -1 to use annual fees."
                    )
            q_fees_inputs.append(
                np.where(qf_sent, annual_fees / QUARTERS_PER_YEAR, qf_raw)
            )

            i_name = f"familyboost_tax_credit_income_q{q}"
            qi_raw = calculation_amount(
                _period_only_values(person, i_name, period, -1.0)
            )
            with np.errstate(invalid="ignore"):
                qi_sent = qi_raw == -1.0
                if np.any(~qi_sent & (qi_raw < 0.0)):
                    raise ValueError(
                        f"{i_name} must be non-negative or -1 to fall back."
                    )
            q_inc_raw_inputs.append(qi_raw)

        resident = np.asarray(
            _period_only_values(person, "familyboost_is_nz_resident", period, True),
            dtype=bool,
        )
        annual_separated = np.asarray(
            _period_only_values(
                person, "familyboost_separated_no_partner_at_quarter_end", period, False
            ),
            dtype=bool,
        )
        annual_partner_claimant = np.asarray(
            _period_only_values(
                person, "familyboost_partner_is_claimant", period, False
            ),
            dtype=bool,
        )

        own_taxable = None
        total_credit = np.zeros(person.count, dtype=np.float64)
        idx = np.arange(person.count, dtype=np.int64)

        for q_idx, q_start in enumerate(_tax_year_quarter_starts(period), start=1):
            fb = parameters(
                instant(q_start.isoformat())
            ).gov.ird.familyboost.familyboost
            rate = float(fb.credit_rate)
            max_q = float(fb.max_quarterly_credit)
            threshold = float(fb.quarterly_abatement_threshold)
            abate_rate = float(fb.abatement_rate)
            cutout = float(fb.quarterly_zero_credit_income)
            q_separated = _resolve_quarter_bool(
                person,
                f"familyboost_separated_at_quarter_end_q{q_idx}",
                annual_separated,
                period,
            )
            q_partner_claimant = _resolve_quarter_bool(
                person,
                f"familyboost_partner_is_claimant_q{q_idx}",
                annual_partner_claimant,
                period,
            )
            if max_q <= 0.0 or rate <= 0.0:
                continue

            q_fees_own = q_fees_inputs[q_idx - 1]

            with_partner, effective_partner, partner_value = _linked_partner_context(
                person, period, q_separated
            )

            # Resolve quarter-specific income overrides across the couple FIRST,
            # then fall back to the couple-resolved uniform annual override so a
            # partner's Q4 override never conflicts with the other partner's
            # annual fallback. Run conflict checks unconditionally (independent
            # of whether unrelated households have positive fees).
            q_only_resolved, q_only_sent = _resolve_couple_income_override(
                q_inc_raw_inputs[q_idx - 1],
                with_partner,
                partner_value,
                f"familyboost_tax_credit_income_q{q_idx}",
            )
            annual_resolved, annual_sent = _resolve_couple_income_override(
                raw_annual_q_income,
                with_partner,
                partner_value,
                "familyboost_quarterly_tax_credit_income",
            )
            effective_q_inc_raw = np.where(
                q_only_sent, annual_resolved, q_only_resolved
            )
            eff_sent = q_only_sent & annual_sent

            # Household fees combine both partners' eligible ECE fees in a linked
            # couple regardless of which partner is designated claimant (TIB Aug 2024).
            with np.errstate(invalid="ignore"):
                own_fee_valid = np.isfinite(q_fees_own) & (q_fees_own >= 0.0)
                own_fee_clean = np.where(own_fee_valid, q_fees_own, 0.0)
                partner_fee_valid = np.asarray(
                    partner_value(own_fee_valid, True), dtype=bool
                )
                partner_fee_clean = np.asarray(
                    partner_value(own_fee_clean, 0.0), dtype=np.float64
                )
                household_fees = np.where(
                    with_partner,
                    np.where(
                        own_fee_valid & partner_fee_valid,
                        _sum_decimal_float64([own_fee_clean, partner_fee_clean]),
                        np.nan,
                    ),
                    q_fees_own,
                )
                has_fees = np.isfinite(household_fees) & (household_fees > 0.0)
                can_claim = (
                    resident & has_fees & ~(effective_partner & q_partner_claimant)
                )

            # Under s MH 3(6), only one partner in a linked couple receives FamilyBoost.
            both_can_claim = (
                with_partner
                & can_claim
                & np.asarray(partner_value(can_claim, False), dtype=bool)
            )
            if np.any(both_can_claim):
                partner_idx = np.asarray(partner_value(idx, -1), dtype=np.int64)
                is_second = both_can_claim & (idx > partner_idx)
                entitled = can_claim & ~is_second
            else:
                entitled = can_claim

            if not np.any(entitled):
                continue

            # Require explicit combined quarterly income for an unlinked active partner.
            unlinked_partner = entitled & effective_partner & ~with_partner & eff_sent
            if np.any(unlinked_partner):
                raise ValueError(
                    "Partnered FamilyBoost without a linked partner requires an "
                    "explicit familyboost_quarterly_tax_credit_income (s MH 4(7))."
                )

            if np.all(~eff_sent):
                derived_q_income = np.zeros(person.count, dtype=np.float64)
            else:
                if own_taxable is None:
                    own_taxable = _taxable_income_float64(person, period)
                with np.errstate(invalid="ignore"):
                    own_finite = np.isfinite(own_taxable)
                    own_clean = np.where(own_finite, own_taxable, 0.0)
                    partner_taxable = np.asarray(
                        partner_value(own_clean, 0.0), dtype=np.float64
                    )
                    partner_finite = np.asarray(
                        partner_value(own_finite, True), dtype=bool
                    )
                    combined_annual = np.where(
                        with_partner,
                        np.where(
                            own_finite & partner_finite,
                            _sum_decimal_float64([own_clean, partner_taxable]),
                            np.nan,
                        ),
                        own_taxable,
                    )
                    derived_q_income = combined_annual / QUARTERS_PER_YEAR

            q_income = np.where(eff_sent, derived_q_income, effective_q_inc_raw)

            with np.errstate(invalid="ignore"):
                pre_abate = np.minimum(rate * household_fees, max_q)
                valid_inc = np.isfinite(q_income)
                excess_dollars = np.where(
                    valid_inc & (q_income > threshold),
                    np.floor(q_income - threshold),
                    0.0,
                )
                abatement = np.where(
                    ~valid_inc | (q_income >= cutout),
                    max_q,
                    abate_rate * excess_dollars,
                )
                cap_after_abate = np.fmax(0.0, max_q - abatement)
                q_credit = np.where(
                    entitled & valid_inc,
                    np.where(
                        q_income > threshold,
                        np.minimum(pre_abate, cap_after_abate),
                        pre_abate,
                    ),
                    0.0,
                )
                total_credit = total_credit + q_credit
        return total_credit

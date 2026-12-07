"""FamilyBoost tax credit for licensed early childhood education fees.

Statutory basis: Income Tax Act 2007, Subpart MH (sections MH 1-MH 5),
introduced from 1 July 2024 by the Taxation (Budget Measures) Act 2024 (s 14),
amended retrospectively by the Taxation (Annual Rates for 2024-25, Emergency
Response, and Remedial Measures) Act 2025 (ss 111-112), and expanded from
1 July 2025 by the Income Tax (FamilyBoost) Amendment Act 2025 (2025 No 50).
"""

from datetime import date
from decimal import Decimal, localcontext
from types import FunctionType

from policyengine_core import periods
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.periods import instant
from policyengine_core.tools import eval_expression
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.ird.income_tax.taxable_income import (
    taxable_income as _BaselineTaxableIncome,
)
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


def _callable_signature(fn, seen: set[int] | None = None):
    """Return a deep bytecode and referenced-helper signature for a Python function."""
    if not isinstance(fn, FunctionType):
        return (type(fn).__qualname__, repr(fn))
    if seen is None:
        seen = set()
    fn_id = id(fn)
    if fn_id in seen:
        return ("<cycle>", fn.__qualname__)
    seen = seen | {fn_id}
    code = fn.__code__
    globals_sig = []
    for sym in code.co_names:
        if sym in fn.__globals__:
            val = fn.__globals__[sym]
            if isinstance(val, FunctionType):
                globals_sig.append((sym, _callable_signature(val, seen)))
            elif callable(val):
                globals_sig.append(
                    (
                        sym,
                        getattr(val, "__module__", None),
                        getattr(val, "__qualname__", repr(val)),
                    )
                )
    closure_sig = (
        tuple(
            (type(cell.cell_contents).__qualname__, repr(cell.cell_contents))
            for cell in fn.__closure__
        )
        if fn.__closure__
        else None
    )
    return (
        code.co_code,
        code.co_consts,
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
        fn.__defaults__,
        tuple(sorted((fn.__kwdefaults__ or {}).items())),
        closure_sig,
        tuple(globals_sig),
    )


def _formula_signature(formulas):
    """Return a deep signature for a variable's dated formulas and local helpers."""
    return tuple((k, _callable_signature(f)) for k, f in formulas.items())


_BASELINE_TAXABLE_SIGNATURE = _formula_signature(_BaselineTaxableIncome().formulas)
_TAXABLE_INCOME_COMPONENTS = (
    "employment_income",
    "self_employment_income",
    "investment_income",
    "nz_superannuation",
    "jobseeker_support",
    "jobseeker_support_tax",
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


def _situation_person_entry_for_period(
    p_data: dict, name: str, period, allow_carry: bool
):
    """Look up `(found, raw_value)` for `name` at `period` inside a situation dict.

    Entries with value ``None`` (null) are treated as omitted, matching Core's
    null-handling semantics.
    """
    var_data = p_data.get(name)
    if not isinstance(var_data, dict):
        return False, None
    best_period = None
    best_value = None
    for p_str, val in var_data.items():
        if val is None:
            continue
        try:
            p = periods.period(p_str)
        except Exception:
            continue
        if p == period:
            return True, val
        if allow_carry and p.start <= period.start:
            if best_period is None or p.start > best_period.start:
                best_period = p
                best_value = val
    if best_period is not None:
        return True, best_value
    return False, None


def _was_updated_by_set_input(person, name: str, period) -> bool:
    """Return True if ``set_input`` wrote ``(name, period)`` after simulation init."""
    sim = person.simulation
    holder = sim.get_holder(name)
    branch_chain = []
    cur = sim
    while cur is not None:
        bname = getattr(cur, "branch_name", "default")
        if bname not in branch_chain:
            branch_chain.append(bname)
        cur = getattr(cur, "parent_branch", None)
    if "default" not in branch_chain:
        branch_chain.append("default")

    seq = None
    matched_branch = None
    for bname in branch_chain:
        key = f"{bname}:{period}"
        for storage in (
            getattr(holder, "_memory_storage", None),
            getattr(holder, "_disk_storage", None),
        ):
            seq_map = getattr(storage, "_sequence_numbers", None)
            if isinstance(seq_map, dict) and key in seq_map:
                seq = seq_map[key]
                matched_branch = bname
                break
        if matched_branch is not None:
            break

    if matched_branch is not None and matched_branch != "default":
        return True

    store_history = getattr(sim, "_store_history", None)
    first_stored_map = getattr(store_history, "_first_stored", None)
    first_stored = (
        first_stored_map.get(name, {}).get(period)
        if isinstance(first_stored_map, dict)
        else None
    )
    if seq is not None and first_stored is not None and seq > first_stored:
        return True
    return False


def _axis_target_indices(
    situation: dict, name: str, period, default_period
) -> set[int]:
    """Return base-person indices explicitly swept by ``situation['axes']``."""
    indices: set[int] = set()
    axes = situation.get("axes")
    if not isinstance(axes, list):
        return indices
    for parallel_axes in axes:
        if not isinstance(parallel_axes, list):
            continue
        for axis in parallel_axes:
            if not isinstance(axis, dict) or axis.get("name") != name:
                continue
            axis_period_raw = axis.get("period") or default_period
            if axis_period_raw is None:
                continue
            try:
                axis_period = periods.period(axis_period_raw)
            except Exception:
                continue
            if axis_period == period:
                indices.add(int(axis.get("index", 0)))
    return indices


def _per_person_explicit_mask(person, name: str, period) -> np.ndarray:
    """Return per-person mask of records that explicitly supplied `name` at `period`.

    Handles ``None`` entries as omitted, honours ``axes`` targets only for the
    swept person index, and detects post-construction ``sim.set_input(...)``
    writes via Core's storage sequence numbers without value-comparison guesses.
    """
    if not _has_recorded_explicit_input(person, name, period):
        return np.zeros(person.count, dtype=bool)
    if _was_updated_by_set_input(person, name, period):
        return np.ones(person.count, dtype=bool)
    situation = getattr(person.simulation, "situation_input", None)
    if not isinstance(situation, dict) or not isinstance(situation.get("people"), dict):
        return np.ones(person.count, dtype=bool)
    people = list(situation["people"].values())
    n_base = len(people)
    if n_base == 0 or person.count % n_base != 0:
        return np.ones(person.count, dtype=bool)
    n_slices = person.count // n_base

    default_period = getattr(person.simulation, "default_input_period", None)
    axis_indices = _axis_target_indices(situation, name, period, default_period)

    base_mask = np.zeros(n_base, dtype=bool)
    for i, p_data in enumerate(people):
        found, _ = _situation_person_entry_for_period(
            p_data, name, period, allow_carry=False
        )
        base_mask[i] = found or (i in axis_indices)

    mask = np.tile(base_mask, n_slices)
    if not np.any(mask):
        # Input was supplied via set_input() rather than situation_input.
        return np.ones(person.count, dtype=bool)
    return mask


def _parse_numeric_input(raw_val):
    """Parse a raw situation_input numeric or Core string expression into float64."""
    val = eval_expression(raw_val) if isinstance(raw_val, str) else raw_val
    return float(val)


def _exact_float64_variable(person, name: str, period) -> np.ndarray:
    """Read `name` in float64, recovering full precision from situation_input when unchanged."""
    stored = entity_values(person, name, period)
    recovered = calculation_amount(stored)
    if _was_updated_by_set_input(person, name, period):
        return recovered
    situation = getattr(person.simulation, "situation_input", None)
    if not isinstance(situation, dict) or not isinstance(situation.get("people"), dict):
        return recovered
    people = list(situation["people"].values())
    n_base = len(people)
    if n_base == 0 or person.count % n_base != 0:
        return recovered
    n_slices = person.count // n_base
    default_period = getattr(person.simulation, "default_input_period", None)
    axis_indices = _axis_target_indices(situation, name, period, default_period)
    out = recovered.copy()
    for base_idx, p_data in enumerate(people):
        if base_idx in axis_indices:
            continue
        found, raw_val = _situation_person_entry_for_period(
            p_data, name, period, allow_carry=True
        )
        if not found or raw_val is None:
            continue
        try:
            f64_val = _parse_numeric_input(raw_val)
        except (TypeError, ValueError):
            continue
        for s in range(n_slices):
            idx = s * n_base + base_idx
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                if np.isnan(f64_val) and np.isnan(stored[idx]):
                    out[idx] = np.nan
                elif np.asarray(f64_val, dtype=stored.dtype) == stored[idx]:
                    out[idx] = f64_val
    return out


def _sum_exact_cents_float64(components: list[np.ndarray]) -> np.ndarray:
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


def _taxable_income_is_reformed(person) -> bool:
    """Return True if a Reform replaced, neutralized, or altered taxable_income."""
    var = person.simulation.tax_benefit_system.variables.get("taxable_income")
    if var is None or getattr(var, "is_neutralized", False):
        return True
    if getattr(var, "adds", None) or getattr(var, "subtracts", None):
        return True
    return _formula_signature(var.formulas) != _BASELINE_TAXABLE_SIGNATURE


def _exact_taxable_income_float64(person, period):
    """Compute non-negative annual taxable income in float64 while respecting reforms."""
    explicit_mask = _per_person_explicit_mask(person, "taxable_income", period)
    any_explicit = _has_recorded_explicit_input(person, "taxable_income", period)
    stored_f64 = _exact_float64_variable(person, "taxable_income", period)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        stored_clean = np.where(
            np.isfinite(stored_f64), np.fmax(0.0, stored_f64), np.nan
        )

    reformed = _taxable_income_is_reformed(person)
    if reformed:
        if not any_explicit:
            return stored_clean
        var = person.simulation.tax_benefit_system.variables.get("taxable_income")
        raw_reformed = (
            person.simulation._run_formula(var, person, period)
            if var is not None
            else None
        )
        if raw_reformed is not None:
            reformed_vals = calculation_amount(
                np.broadcast_to(np.asarray(raw_reformed), (person.count,))
            )
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                reformed_clean = np.where(
                    np.isfinite(reformed_vals), np.fmax(0.0, reformed_vals), np.nan
                )
            return np.where(explicit_mask, stored_clean, reformed_clean)
        return np.where(explicit_mask, stored_clean, 0.0)

    comp_arrays = [
        _exact_float64_variable(person, comp, period)
        for comp in _TAXABLE_INCOME_COMPONENTS
    ]
    derived = _sum_exact_cents_float64(comp_arrays)
    return np.where(explicit_mask, stored_clean, derived)


def _has_explicit_benefit_units(person) -> bool:
    """Return True when benefit units are explicitly modelled (situation or dataset)."""
    situation = getattr(person.simulation, "situation_input", None)
    if isinstance(situation, dict):
        return bool(situation.get("benefit_units") or situation.get("benefit_unit"))
    return True


def _linked_partner_context(person, period, separated: np.ndarray):
    """Identify linked relationship partners in an explicitly defined two-adult benefit unit."""
    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    has_partner = np.asarray(entity_values(person, "has_partner", period), dtype=bool)
    active_partner = has_partner & ~separated
    explicit_bu = _has_explicit_benefit_units(person)

    def partner_sum(values):
        return unit.sum(values, role=BenefitUnit.ADULT) - values

    # Only link two adults when benefit_units are explicitly defined (never
    # via Core's omitted-unit fallback, which assigns children the ADULT role).
    two_adult = adult & (unit.sum(adult, role=BenefitUnit.ADULT) == 2) & explicit_bu
    any_active = unit.sum(active_partner, role=BenefitUnit.ADULT) >= 1
    with_partner = two_adult & any_active & ~separated & ~(partner_sum(separated) > 0)
    effective_partner = active_partner | with_partner
    return with_partner, effective_partner, partner_sum


def _resolve_couple_income_override(
    raw_values: np.ndarray, with_partner: np.ndarray, partner_sum, label: str
) -> tuple[np.ndarray, np.ndarray]:
    """Share a single-partner override across a linked couple and reject conflicts."""
    with np.errstate(invalid="ignore"):
        own_sent = raw_values == -1.0
        partner_has_ov = np.where(
            with_partner,
            partner_sum((~own_sent).astype(int)) > 0,
            False,
        )
        partner_ov_val = np.where(
            with_partner,
            partner_sum(np.where(~own_sent, raw_values, 0.0)),
            -1.0,
        )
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
        "income under s MH 4(7)). In dataset runs without situation_input, "
        "Core's float32 storage loses sub-cent precision above $131,072; "
        "supply this quarterly override when exact cents matter near the "
        "abatement threshold. Period-specific."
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
        value_type = bool
        entity = Person
        definition_period = YEAR
        label = f"Separated with no partner at end of quarter {q} ({label_q})"
        documentation = (
            f"Quarter-specific override of separation status at the end of "
            f"quarter {q} ({label_q}) under Income Tax Act 2007 ss MH 3(7) "
            "and MH 4(8). When omitted for a person, falls back to "
            "familyboost_separated_no_partner_at_quarter_end. Period-specific."
        )
        reference = REMEDIAL_2025_URL

    _QuarterSeparated.__name__ = f"familyboost_separated_at_quarter_end_q{q}"
    return _QuarterSeparated


def _make_quarter_partner_claimant_var(q: int, label_q: str):
    class _QuarterPartnerClaimant(Variable):
        value_type = bool
        entity = Person
        definition_period = YEAR
        label = f"Partner is FamilyBoost claimant for quarter {q} ({label_q})"
        documentation = (
            f"Quarter-specific override indicating whether the person's "
            f"relationship partner is the couple's FamilyBoost claimant for "
            f"quarter {q} ({label_q}) under Income Tax Act 2007 s MH 3(6). "
            "When omitted for a person, falls back to "
            "familyboost_partner_is_claimant. Period-specific."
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
    """Apply per-person explicit quarter bool override on top of annual fallback."""
    explicit = _per_person_explicit_mask(person, q_var, period)
    if not np.any(explicit):
        return annual_vals
    q_vals = np.asarray(entity_values(person, q_var, period), dtype=bool)
    return np.where(explicit, q_vals, annual_vals)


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
            if max_q <= 0.0 or rate <= 0.0:
                continue

            q_fees_own = q_fees_inputs[q_idx - 1]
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

            with_partner, effective_partner, partner_sum = _linked_partner_context(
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
                partner_sum,
                f"familyboost_tax_credit_income_q{q_idx}",
            )
            annual_resolved, annual_sent = _resolve_couple_income_override(
                raw_annual_q_income,
                with_partner,
                partner_sum,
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
                partner_fee_nan = np.where(
                    with_partner,
                    partner_sum((~own_fee_valid).astype(int)) > 0,
                    False,
                )
                household_fees = np.where(
                    with_partner,
                    np.where(
                        own_fee_valid & ~partner_fee_nan,
                        own_fee_clean + partner_sum(own_fee_clean),
                        np.nan,
                    ),
                    q_fees_own,
                )
                has_fees = np.isfinite(household_fees) & (household_fees > 0.0)
                can_claim = (
                    resident & has_fees & ~(effective_partner & q_partner_claimant)
                )

            # Under s MH 3(6), only one partner in a linked couple receives FamilyBoost.
            both_can_claim = with_partner & can_claim & (partner_sum(can_claim) > 0)
            if np.any(both_can_claim):
                is_second = both_can_claim & (idx > partner_sum(idx))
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
                    own_taxable = _exact_taxable_income_float64(person, period)
                with np.errstate(invalid="ignore"):
                    own_finite = np.isfinite(own_taxable)
                    own_clean = np.where(own_finite, own_taxable, 0.0)
                    partner_taxable = np.where(
                        with_partner, partner_sum(own_clean), 0.0
                    )
                    partner_nonfinite = np.where(
                        with_partner,
                        partner_sum((~own_finite).astype(int)) > 0,
                        False,
                    )
                    combined_annual = np.where(
                        with_partner,
                        np.where(
                            own_finite & ~partner_nonfinite,
                            _sum_exact_cents_float64([own_clean, partner_taxable]),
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

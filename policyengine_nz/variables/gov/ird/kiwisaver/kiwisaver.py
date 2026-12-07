"""KiwiSaver employee, compulsory employer, and government contributions.

Statutory basis:
- Employee deductions: KiwiSaver Act 2006, sections 60 and 64-66 (as amended by
  Taxation (Budget Measures) Act 2025, section 20).
- Compulsory employer contributions: KiwiSaver Act 2006, sections 101A-101D
  (as amended by Taxation (Budget Measures) Act 2025, sections 21-22).
- Government contribution (member tax credit): Income Tax Act 2007, sections
  MK 1-MK 4, MK 2B, and YA 1 (as amended by Taxation (Budget Measures) Act
  2025, sections 9-13).
"""

from datetime import date
import math

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.periods import instant
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.ird.familyboost.familyboost_tax_credit import (
    _input_overwritten_after_load,
    _is_abolished_or_neutralized,
    _taxable_income_float64,
)
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

KSA = "https://www.legislation.govt.nz/act/public/2006/40/en/latest/sections/"
ITA = "https://www.legislation.govt.nz/act/public/2007/97/en/latest/sections/"
RATE_REDUCTION_START = date(2026, 4, 1)
FOUR_PERCENT_DEFAULT_START = date(2028, 4, 1)
PRE_2009_DEFAULT_RATE = 0.04
MTC_PRORATION_DENOMINATOR_DAYS = 365.0


def _tax_year_start(period) -> date:
    """Return the 1 April start date of the NZ tax year corresponding to `period`."""
    start = period.start.date
    if start.month == 1 and start.day == 1:
        return date(start.year - 1, 4, 1)
    if start.month == 4 and start.day == 1:
        return start
    if start.month >= 4:
        return date(start.year, 4, 1)
    return date(start.year - 1, 4, 1)


def _mtc_bounds(period) -> tuple[date, date]:
    """Return `(1 July start, 30 June end)` of the KiwiSaver tax credit year."""
    ty_start = _tax_year_start(period)
    return date(ty_start.year, 7, 1), date(ty_start.year + 1, 6, 30)


def _mtc_instant(period):
    """Return the 1 July instant for the KiwiSaver member tax credit year."""
    mtc_start, _ = _mtc_bounds(period)
    return instant(mtc_start.isoformat())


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


def _explicit_input_flag_mask(person, name: str, period) -> np.ndarray:
    """Return per-person mask of records that explicitly supplied input ``name``."""
    if not _has_recorded_explicit_input(person, name, period):
        return np.zeros(person.count, dtype=bool)
    flag_var = f"{name}_is_explicit"
    if not _has_recorded_explicit_input(person, flag_var, period):
        return np.ones(person.count, dtype=bool)
    if _input_overwritten_after_load(person, name, period):
        return np.ones(person.count, dtype=bool)
    flags = np.array(entity_values(person, flag_var, period), dtype=bool, copy=True)
    default_val = person.simulation.tax_benefit_system.variables[name].default_value
    stored = np.asarray(entity_values(person, name, period))
    with np.errstate(invalid="ignore"):
        changed_from_default = stored != default_val
    return flags | changed_from_default


def _formula_override_mask_and_values(
    person, name: str, period
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(override_mask, override_values)`` for a formula variable with partial overrides."""
    if _has_recorded_explicit_input(person, name, period):
        vals = np.asarray(
            calculation_amount(entity_values(person, name, period)), dtype=np.float64
        )
        return np.ones(person.count, dtype=bool), vals
    mask_var = f"{name}_has_partial_override"
    if _has_recorded_explicit_input(person, mask_var, period):
        mask = np.array(entity_values(person, mask_var, period), dtype=bool, copy=True)
        if np.any(mask):
            vals = np.asarray(
                calculation_amount(
                    entity_values(person, f"{name}_partial_override", period)
                ),
                dtype=np.float64,
            )
            return mask, vals
    return np.zeros(person.count, dtype=bool), None


def _carried_bool_explicit_mask(person, name: str, period) -> np.ndarray:
    """Return per-person mask of records that explicitly supplied bool variable ``name``."""
    if _has_recorded_explicit_input(person, name, period):
        return np.ones(person.count, dtype=bool)
    mask_var = f"{name}_has_partial_override"
    if _has_recorded_explicit_input(person, mask_var, period):
        return np.array(entity_values(person, mask_var, period), dtype=bool, copy=True)
    return np.zeros(person.count, dtype=bool)


def _person_has_period_payroll_inputs(person, period) -> np.ndarray:
    """Return per-person mask of whether any payroll/KiwiSaver input exists for ``period``."""
    mask = _carried_bool_explicit_mask(person, "kiwisaver_member", period)
    mask = mask | _carried_bool_explicit_mask(
        person, "kiwisaver_on_savings_suspension", period
    )
    for var_name in (
        "employment_income",
        "kiwisaver_gross_salary_or_wages",
        "kiwisaver_employee_rate",
        "kiwisaver_has_rate_reduction",
    ):
        mask = mask | _explicit_input_flag_mask(person, var_name, period)
    return mask


def _resolve_period_bool_formula(person, name: str, period) -> np.ndarray:
    """Resolve a period-specific bool variable supporting partial override relocation."""
    default_val = bool(
        person.simulation.tax_benefit_system.variables[name].default_value
    )
    mask_var = f"{name}_has_partial_override"
    if _has_recorded_explicit_input(person, mask_var, period):
        cur_explicit = np.asarray(entity_values(person, mask_var, period), dtype=bool)
        if np.any(cur_explicit):
            cur_ov = np.asarray(
                entity_values(person, f"{name}_partial_override", period), dtype=bool
            )
            return np.where(cur_explicit, cur_ov, default_val)
    return np.full(person.count, default_val, dtype=bool)


def _coerce_person_bool(raw, count: int) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.ndim == 0:
        arr = np.broadcast_to(arr, (count,))
    elif arr.size == count:
        arr = arr.reshape((count,))
    else:
        arr = np.broadcast_to(arr, (count,))
    return np.asarray(arr, dtype=bool)


def _calculate_bool_formula(person, var, period) -> np.ndarray:
    """Evaluate a reformed boolean variable's formula matching Core's semantics."""
    sim = person.simulation
    default_val = bool(var.default_value)
    if _is_abolished_or_neutralized(sim, var, period):
        return np.full(person.count, default_val, dtype=bool)
    defined_mask = None
    if getattr(var, "defined_for", None) is not None:
        defined_vals = np.asarray(
            sim.calculate(var.defined_for, period, map_to=var.entity.key)
        )
        with np.errstate(invalid="ignore"):
            defined_mask = defined_vals > 0
        if not np.any(defined_mask):
            return np.full(person.count, default_val, dtype=bool)
    raw = sim._run_formula(var, person, period)
    if raw is None:
        if not _has_recorded_explicit_input(person, var.name, period):
            vals = _coerce_person_bool(
                entity_values(person, var.name, period), person.count
            )
        else:
            vals = np.full(person.count, default_val, dtype=bool)
    else:
        vals = _coerce_person_bool(raw, person.count)
    if defined_mask is not None:
        vals = np.where(defined_mask, vals, default_val)
    return vals


def _kiwisaver_member_bool(person, period) -> np.ndarray:
    """Read kiwisaver_member boolean, preserving partial overrides under custom reforms."""
    sim = person.simulation
    var = sim.tax_benefit_system.variables.get("kiwisaver_member")
    if var is None:
        return np.zeros(person.count, dtype=bool)
    if _is_abolished_or_neutralized(sim, var, period):
        return np.full(person.count, bool(var.default_value), dtype=bool)
    if getattr(var, "end", None) is not None and period.start.date > var.end:
        return _coerce_person_bool(
            entity_values(person, "kiwisaver_member", period), person.count
        )

    has_partial_mask = _has_recorded_explicit_input(
        person, "kiwisaver_member_has_partial_override", period
    )
    override_mask = (
        np.array(
            entity_values(person, "kiwisaver_member_has_partial_override", period),
            dtype=bool,
            copy=True,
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

    if _has_recorded_explicit_input(person, "kiwisaver_member", period):
        stored = _coerce_person_bool(
            entity_values(person, "kiwisaver_member", period), person.count
        )
        if (
            has_partial_mask
            and np.any(~override_mask)
            and not _input_overwritten_after_load(person, "kiwisaver_member", period)
            and (formula_fn is not None or has_declarative)
            and not is_baseline
        ):
            derived = _calculate_bool_formula(person, var, period)
            return np.where(override_mask, stored, derived)
        return stored

    vals = _coerce_person_bool(
        entity_values(person, "kiwisaver_member", period), person.count
    )
    if (
        has_partial_mask
        and np.any(override_mask)
        and not is_baseline
        and _has_recorded_explicit_input(
            person, "kiwisaver_member_partial_override", period
        )
    ):
        reloc = _coerce_person_bool(
            entity_values(person, "kiwisaver_member_partial_override", period),
            person.count,
        )
        vals = np.where(override_mask, reloc, vals)
    return vals


def _resolve_carried_bool_formula(person, name: str, period) -> np.ndarray:
    """Carry each person's latest explicit bool value from ``period`` or prior periods."""
    store_history = getattr(person.simulation, "_store_history", None)
    mask_var = f"{name}_has_partial_override"
    ov_var = f"{name}_partial_override"
    if store_history is not None:
        store_history.record_derived(name, next_sequence_number())
        store_history.record_derived(mask_var, next_sequence_number())

    default_val = bool(
        person.simulation.tax_benefit_system.variables[name].default_value
    )
    if _has_recorded_explicit_input(person, mask_var, period):
        cur_explicit = np.asarray(entity_values(person, mask_var, period), dtype=bool)
        cur_ov = np.asarray(entity_values(person, ov_var, period), dtype=bool)
        resolved = np.where(cur_explicit, cur_ov, default_val)
    else:
        cur_explicit = np.zeros(person.count, dtype=bool)
        resolved = np.full(person.count, default_val, dtype=bool)
    if np.all(cur_explicit):
        return resolved

    branch_name = getattr(person.simulation, "branch_name", "default")
    main_holder = person.simulation.get_holder(name)
    mask_holder = person.simulation.get_holder(mask_var)
    prior_period_set = {
        p for p in main_holder.get_input_periods(branch_name) if p.start < period.start
    } | {
        p for p in mask_holder.get_input_periods(branch_name) if p.start < period.start
    }
    prior_periods = sorted(prior_period_set, key=lambda p: p.start, reverse=True)
    filled = cur_explicit.copy()
    for prev_p in prior_periods:
        if _has_recorded_explicit_input(person, name, prev_p):
            prev_explicit = np.ones(person.count, dtype=bool)
            prev_vals = np.asarray(entity_values(person, name, prev_p), dtype=bool)
        elif _has_recorded_explicit_input(person, mask_var, prev_p):
            prev_explicit = np.asarray(
                entity_values(person, mask_var, prev_p), dtype=bool
            )
            prev_vals = np.asarray(entity_values(person, ov_var, prev_p), dtype=bool)
        else:
            continue
        take = ~filled & prev_explicit
        if np.any(take):
            resolved = np.where(take, prev_vals, resolved)
            filled |= take
        if np.all(filled):
            break
    return resolved


def _allowed_elective_rates(on_date: date) -> tuple[float, ...]:
    """Return statutory elective employee rates under KiwiSaver Act s 64(2)."""
    if on_date >= FOUR_PERCENT_DEFAULT_START:
        return (0.04, 0.06, 0.08, 0.10)
    if on_date >= RATE_REDUCTION_START:
        return (0.035, 0.04, 0.06, 0.08, 0.10)
    return (0.03, 0.04, 0.06, 0.08, 0.10)


def _kiwisaver_salary_or_wages(person, period, *, fallback_emp_period=None):
    """Return validated non-negative KiwiSaver gross salary or wages."""
    raw = calculation_amount(
        _period_only_values(person, "kiwisaver_gross_salary_or_wages", period, -1.0)
    )
    with np.errstate(invalid="ignore"):
        is_sentinel = raw == -1.0
        invalid = ~is_sentinel & (raw < 0.0)
    if np.any(invalid):
        raise ValueError(
            "kiwisaver_gross_salary_or_wages must be non-negative or -1 to "
            "derive from employment_income."
        )
    if np.all(~is_sentinel):
        derived = np.zeros(person.count, dtype=np.float64)
    else:
        emp = calculation_amount(entity_values(person, "employment_income", period))
        if (
            fallback_emp_period is not None
            and bool(
                getattr(
                    person.simulation.tax_benefit_system,
                    "auto_carry_over_input_variables",
                    False,
                )
            )
            and _has_recorded_explicit_input(person, "employment_income", period)
        ):
            emp_explicit = _explicit_input_flag_mask(
                person, "employment_income", period
            )
            if np.any(~emp_explicit):
                fallback_emp = calculation_amount(
                    entity_values(person, "employment_income", fallback_emp_period)
                )
                emp = np.where(emp_explicit, emp, fallback_emp)
        with np.errstate(invalid="ignore"):
            derived = np.where(np.isfinite(emp) & (emp > 0.0), emp, 0.0)
    with np.errstate(invalid="ignore"):
        wages = np.where(is_sentinel, derived, raw)
        return np.where(np.isfinite(wages) & (wages > 0.0), wages, 0.0)


def _effective_employee_rate_at(person, period, parameters, eval_date: date):
    """Return `(rate, using_subpart_3b_reduction)` for `eval_date`."""
    rates = parameters(
        instant(eval_date.isoformat())
    ).gov.ird.kiwisaver.contribution_rates.rates
    raw_rate = calculation_amount(
        _period_only_values(person, "kiwisaver_employee_rate", period, -1.0)
    )
    with np.errstate(invalid="ignore"):
        is_sentinel = raw_rate == -1.0
        non_sentinel = ~is_sentinel
        invalid = non_sentinel & ~np.isfinite(raw_rate)
    if np.any(invalid):
        raise ValueError(
            "kiwisaver_employee_rate must be a statutory elective rate or -1 "
            "to use the statutory default rate."
        )
    allowed = _allowed_elective_rates(eval_date)
    canonical_rate = raw_rate.copy()
    if np.any(non_sentinel):
        period_allowed = _allowed_elective_rates(_tax_year_start(period))
        matches = np.zeros(person.count, dtype=bool)
        for opt in period_allowed:
            opt_match = np.isclose(raw_rate, opt, rtol=0.0, atol=1e-6)
            canonical_rate = np.where(opt_match, opt, canonical_rate)
            matches |= opt_match
        if np.any(non_sentinel & ~matches):
            raise ValueError(
                "kiwisaver_employee_rate must be a lawful statutory elective rate "
                f"in {period_allowed}, or -1 to use the statutory default rate."
            )
    pre_2009 = np.asarray(
        entity_values(person, "kiwisaver_pre_2009_member", period), dtype=bool
    )
    base_default = float(rates.employee_minimum)
    # Section 64(1)(ab): members first subject to s 60(1) before 1 April 2009
    # have a 4% default rate before 1 April 2028 (when all defaults reach 4%).
    default_rate = np.where(
        pre_2009 & (eval_date < FOUR_PERCENT_DEFAULT_START),
        max(base_default, PRE_2009_DEFAULT_RATE),
        base_default,
    )
    if eval_date >= RATE_REDUCTION_START:
        has_reduction = np.asarray(
            _period_only_values(person, "kiwisaver_has_rate_reduction", period, False),
            dtype=bool,
        )
        # An explicit elective rate revokes/supersedes a subpart 3B reduction.
        active_reduction = is_sentinel & has_reduction
        reduced_rate = float(rates.employee_rate_reduction)
        statutory = np.where(active_reduction, reduced_rate, default_rate)
    else:
        active_reduction = np.zeros(person.count, dtype=bool)
        statutory = default_rate
    clamped_elective = np.where(
        canonical_rate < min(allowed),
        default_rate,
        canonical_rate,
    )
    effective = np.where(is_sentinel, statutory, clamped_elective)
    return effective, active_reduction


def _round_half_up_cents(values):
    """Round finite non-negative currency amounts half-up to the nearest cent."""
    with np.errstate(invalid="ignore"):
        return np.floor(values * 100.0 + 0.5 + 1e-9) / 100.0


class employment_income_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = True
    label = "Internal explicitness flag for employment_income"
    documentation = (
        "Internal mask populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "when employment_income is supplied for only a subset of people in a period."
    )
    reference = KSA + "DLM378372/"


class kiwisaver_employee_contribution_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Internal partial KiwiSaver employee contribution override"
    documentation = (
        "Internal carrier populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "when kiwisaver_employee_contribution is supplied for only a subset of people "
        "in a period."
    )
    reference = KSA + "DLM379037/"
    unit = NZD


class kiwisaver_employee_contribution_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Internal flag for partial KiwiSaver employee contribution override"
    documentation = (
        "Internal mask populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "indicating which people supplied an explicit kiwisaver_employee_contribution "
        "override in a partially populated period."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_gross_salary_or_wages_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = True
    label = "Internal explicitness flag for kiwisaver_gross_salary_or_wages"
    documentation = (
        "Internal mask populated by preprocess_situation for partial periods."
    )
    reference = KSA + "DLM378372/"


class kiwisaver_employee_rate_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = True
    label = "Internal explicitness flag for kiwisaver_employee_rate"
    documentation = (
        "Internal mask populated by preprocess_situation for partial periods."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_has_rate_reduction_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = True
    label = "Internal explicitness flag for kiwisaver_has_rate_reduction"
    documentation = (
        "Internal mask populated by preprocess_situation for partial periods."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_on_savings_suspension_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Internal partial KiwiSaver savings suspension override"
    documentation = (
        "Internal carrier populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "when kiwisaver_on_savings_suspension is supplied for only a subset of people."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_on_savings_suspension_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Internal flag for partial KiwiSaver savings suspension override"
    documentation = (
        "Internal mask populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "for partial kiwisaver_on_savings_suspension periods."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_member_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Internal partial KiwiSaver membership override"
    documentation = (
        "Internal carrier populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "when kiwisaver_member is supplied for only a subset of people in a period."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_member_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Internal flag for partial KiwiSaver membership override"
    documentation = (
        "Internal mask populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "for partial kiwisaver_member periods."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_pre_2009_member_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Internal partial pre-2009 KiwiSaver membership override"
    documentation = (
        "Internal carrier populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "when kiwisaver_pre_2009_member is supplied for only a subset of people."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_pre_2009_member_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Internal flag for partial pre-2009 KiwiSaver membership override"
    documentation = (
        "Internal mask populated by NewZealandTaxBenefitSystem.preprocess_situation "
        "for partial kiwisaver_pre_2009_member periods."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_member(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "KiwiSaver member"
    documentation = (
        "Whether the person is an enrolled KiwiSaver member. Members on a "
        "payroll savings suspension remain KiwiSaver members for government "
        "contributions on voluntary contributions; set "
        "kiwisaver_on_savings_suspension=True to suspend payroll deductions."
    )
    reference = KSA + "DLM379037/"

    def formula(person, period, parameters):
        return _resolve_carried_bool_formula(person, "kiwisaver_member", period)

    formula._supports_partial_override_relocation = True


class kiwisaver_on_savings_suspension(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "On a KiwiSaver savings suspension"
    documentation = (
        "Whether the member is on an approved savings suspension (or lawful "
        "payroll non-deduction) for the period. Suspends employee payroll "
        "deductions and compulsory employer contributions while preserving "
        "government contribution eligibility on voluntary contributions. "
        "Period-specific (does not auto-carry to subsequent years)."
    )
    reference = KSA + "DLM379037/"

    def formula(person, period, parameters):
        return _resolve_period_bool_formula(
            person, "kiwisaver_on_savings_suspension", period
        )

    formula._supports_partial_override_relocation = True


class kiwisaver_pre_2009_member(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "KiwiSaver member first subject to s 60(1) before 1 April 2009"
    documentation = (
        "Whether the member was first subject to KiwiSaver Act 2006 s 60(1) "
        "before 1 April 2009, giving a 4% default employee contribution rate "
        "under section 64(1)(ab) through 31 March 2028."
    )
    reference = KSA + "DLM379037/"

    def formula(person, period, parameters):
        return _resolve_carried_bool_formula(
            person, "kiwisaver_pre_2009_member", period
        )

    formula._supports_partial_override_relocation = True


class kiwisaver_gross_salary_or_wages(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "KiwiSaver gross salary or wages override"
    documentation = (
        "Annual gross salary or wages liable for KiwiSaver deductions under "
        "section 4 of the KiwiSaver Act 2006. Sentinel -1 falls back to "
        "max(0, employment_income). Period-specific override."
    )
    reference = KSA + "DLM378372/"
    unit = NZD


class kiwisaver_employee_rate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Elected KiwiSaver employee contribution rate"
    documentation = (
        "Employee's chosen statutory KiwiSaver contribution rate under "
        "section 64(2) (3%/4%/6%/8%/10% before 1 April 2026; "
        "3.5%/4%/6%/8%/10% from 1 April 2026; 4%/6%/8%/10% from 1 April "
        "2028). Sentinel -1 uses the statutory default rate. An explicit "
        "elective rate revokes any subpart 3B temporary rate reduction. "
        "Period-specific (does not auto-carry across years)."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_has_rate_reduction(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "KiwiSaver temporary rate reduction (subpart 3B)"
    documentation = (
        "Whether the employee holds an approved temporary rate reduction under "
        "KiwiSaver Act 2006 subpart 3B (section 64(1)(c)), available from "
        "1 April 2026 for at most 12 months. Period-specific (does not "
        "auto-carry into later tax years)."
    )
    reference = KSA + "DLM379037/"


class kiwisaver_employer_uses_rate_reduction(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Employer elects reduced KiwiSaver rate (s 101D(4)(a))"
    documentation = (
        "Whether the employer elects the reduced 3% compulsory employer "
        "contribution rate under section 101D(4)(a) while the employee's "
        "subpart 3B rate reduction is active (from 1 April 2026). "
        "Period-specific (does not auto-carry into later tax years)."
    )
    reference = KSA + "DLM1233474/"


class kiwisaver_employer_qualifying_offset(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Qualifying employer superannuation offset (s 101D(1), (5), (6))"
    documentation = (
        "Annual qualifying employer contributions to a complying "
        "superannuation fund or hybrid scheme that offset compulsory KiwiSaver "
        "employer contributions under KiwiSaver Act 2006 sections 101D(1), "
        "(5), and (6). Because statutory offsets are floored at zero for each "
        "pay period separately, callers whose qualifying offset varies across "
        "pay periods should supply the annual sum of offsets already capped at "
        "each pay period's compulsory employer contribution. Period-specific."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2006/40/en/2026-02-01.pdf#page=90"
    )
    unit = NZD


class kiwisaver_employer_exempt(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Exempt from compulsory employer KiwiSaver contributions (ss 101B-101C)"
    documentation = (
        "Whether the employer is statutorily exempt from compulsory KiwiSaver "
        "contributions under sections 101B-101C (for example, defined-benefit "
        "scheme membership, historical lock-in exception, or a life-shortening "
        "congenital condition withdrawal)."
    )
    reference = KSA + "DLM1233471/"


class kiwisaver_employer_eligible_share(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Fraction of year eligible for compulsory employer contributions"
    documentation = (
        "Proportion in [0, 1] of the tax year during which the employee met "
        "section 101C age and eligibility conditions (for example, turning 16, "
        "18, or 65 mid-year). Sentinel -1 uses automatic age eligibility "
        "(1.0 when min_age <= age < max_age, 0.0 otherwise). Supplying an "
        "explicit fraction overrides the end-of-year age gate so workers "
        "turning 16, 18, or 65 mid-year receive prorated employer "
        "contributions. Period-specific."
    )
    reference = KSA + "DLM1233471/"


class kiwisaver_voluntary_contribution(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "KiwiSaver voluntary member contribution"
    documentation = (
        "Voluntary member contributions paid directly to the person's "
        "KiwiSaver scheme during the 1 July to 30 June tax credit year "
        "(Income Tax Act 2007 ss MK 4(3) and YA 1). Period-specific (does not "
        "auto-carry into later years)."
    )
    reference = (ITA + "DLM1518607/", ITA + "DLM1520575/")
    unit = NZD


class kiwisaver_mtc_eligible_days(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Eligible days in the 1 July to 30 June KiwiSaver tax credit year"
    documentation = (
        "Whole number of days (0 to 365, or 0 to 366 in a leap tax credit "
        "year) in the 1 July to 30 June tax credit year on which the member "
        "met section MK 2 eligibility conditions (prorating the maximum "
        "government contribution cap by eligible_days / 365 under section "
        "MK 4(2) and (4), capped at the annual maximum). Sentinel -1 uses "
        "full-year eligibility when age is within statutory bounds and 0 "
        "otherwise. Non-integer values representable in Core float32 storage "
        "or out-of-range values raise ValueError. Period-specific."
    )
    reference = ITA + "DLM1518607/"


class kiwisaver_missed_filing_deadline(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Required filer missed 30 June filing deadline (s MK 2B(2)(b))"
    documentation = (
        "Whether a member required to file a return missed the 30 June "
        "deadline for the corresponding tax year under Income Tax Act 2007 "
        "section MK 2B(2)(b), causing the $180,000 government contribution "
        "income test to assess the preceding tax year's taxable income. "
        "Period-specific."
    )
    reference = ITA + "LMS1454133/"


class kiwisaver_eligible_for_government_contribution(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = True
    label = "Meets non-age, non-income conditions for KiwiSaver government contribution"
    documentation = (
        "Whether the member meets the non-age, non-income eligibility "
        "conditions of Income Tax Act 2007 section MK 2(1) (principally "
        "resident in New Zealand and not disqualified). Defaults to True."
    )
    reference = ITA + "DLM1518602/"


class kiwisaver_employee_contribution(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "KiwiSaver employee contribution"
    documentation = (
        "Annual employee KiwiSaver contribution deducted from gross salary or "
        "wages under section 64 of the KiwiSaver Act 2006. Rates are modelled "
        "from 1 April 2022, so periods starting earlier return 0."
    )
    reference = KSA + "DLM379037/"
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        # Validate explicit inputs consistently across all records.
        wages = _kiwisaver_salary_or_wages(person, period)
        rate, _ = _effective_employee_rate_at(
            person, period, parameters, _tax_year_start(period)
        )
        member = _kiwisaver_member_bool(person, period)
        suspended = np.asarray(
            entity_values(person, "kiwisaver_on_savings_suspension", period),
            dtype=bool,
        )
        calculated = np.where(member & ~suspended, wages * rate, 0.0)
        if _has_recorded_explicit_input(
            person, "kiwisaver_employee_contribution_has_partial_override", period
        ):
            override_mask = np.asarray(
                entity_values(
                    person,
                    "kiwisaver_employee_contribution_has_partial_override",
                    period,
                ),
                dtype=bool,
            )
            if np.any(override_mask):
                override_vals = np.asarray(
                    calculation_amount(
                        entity_values(
                            person,
                            "kiwisaver_employee_contribution_partial_override",
                            period,
                        )
                    ),
                    dtype=np.float64,
                )
                return np.where(override_mask, override_vals, calculated)
        return calculated

    formula_2022_04_01._supports_partial_override_relocation = True


class kiwisaver_employer_contribution(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "KiwiSaver compulsory employer contribution"
    documentation = (
        "Annual compulsory employer KiwiSaver contribution (before ESCT and "
        "net of section 101D(1), (5), and (6) qualifying offsets) under "
        "sections 101A-101D of the KiwiSaver Act 2006. Applies to contributing "
        "employees aged 18-64 before 1 April 2026 and aged 16-64 from 1 April "
        "2026 (Taxation (Budget Measures) Act 2025, s 21). Supply "
        "kiwisaver_employer_eligible_share in [0, 1] to override the "
        "end-of-year age gate for workers turning 16, 18, or 65 mid-year."
    )
    reference = (KSA + "DLM1233471/", KSA + "DLM1233474/")
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        # Validate explicit inputs consistently across all records.
        wages = _kiwisaver_salary_or_wages(person, period)
        ty_start = _tax_year_start(period)
        emp_rate, active_emp_reduction = _effective_employee_rate_at(
            person, period, parameters, ty_start
        )
        offset = calculation_amount(
            _period_only_values(
                person, "kiwisaver_employer_qualifying_offset", period, 0.0
            )
        )
        raw_share = calculation_amount(
            _period_only_values(
                person, "kiwisaver_employer_eligible_share", period, -1.0
            )
        )
        with np.errstate(invalid="ignore"):
            if np.any(~np.isfinite(offset) | (offset < 0.0)):
                raise ValueError(
                    "kiwisaver_employer_qualifying_offset must be finite and non-negative."
                )
            share_sentinel = raw_share == -1.0
            if np.any(
                ~share_sentinel
                & (~np.isfinite(raw_share) | (raw_share < 0.0) | (raw_share > 1.0))
            ):
                raise ValueError(
                    "kiwisaver_employer_eligible_share must be a finite fraction "
                    "in [0, 1], or -1 for automatic age eligibility."
                )
        member = _kiwisaver_member_bool(person, period)
        suspended = np.asarray(
            entity_values(person, "kiwisaver_on_savings_suspension", period),
            dtype=bool,
        )
        exempt = np.asarray(
            entity_values(person, "kiwisaver_employer_exempt", period), dtype=bool
        )
        ks = parameters(period).gov.ird.kiwisaver.contribution_rates
        age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
        min_age = float(ks.eligibility.employer_minimum_age)
        max_age = float(ks.eligibility.employer_maximum_age)
        with np.errstate(invalid="ignore"):
            age_eligible = (age >= min_age) & (age < max_age)
            effective_share = np.where(
                share_sentinel,
                np.where(age_eligible, 1.0, 0.0),
                raw_share,
            )
            eligible = (
                member
                & ~suspended
                & ~exempt
                & (effective_share > 0.0)
                & (wages > 0.0)
                & (emp_rate > 0.0)
            )
        default_employer_rate = float(ks.rates.employer_minimum)
        if ty_start >= RATE_REDUCTION_START:
            er_uses_reduction = np.asarray(
                _period_only_values(
                    person, "kiwisaver_employer_uses_rate_reduction", period, False
                ),
                dtype=bool,
            )
            reduced_rate = float(ks.rates.employer_rate_reduction)
            er_rate = np.where(
                active_emp_reduction & er_uses_reduction,
                reduced_rate,
                default_employer_rate,
            )
        else:
            er_rate = np.full(person.count, default_employer_rate, dtype=np.float64)
        gross = wages * er_rate * effective_share
        return np.where(eligible, np.fmax(0.0, gross - offset), 0.0)


class kiwisaver_government_contribution(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "KiwiSaver government contribution (member tax credit)"
    documentation = (
        "Annual KiwiSaver government contribution (member tax credit) under "
        "Income Tax Act 2007 sections MK 1-MK 4 for the 1 July to 30 June "
        "tax credit year starting inside the NZ tax year. Evaluates eligible "
        "employee deductions across the July-June period (9 months in the "
        "queried tax year plus 3 months at the next 1 April rate, using "
        "next-year payroll inputs when supplied, or an explicit "
        "kiwisaver_employee_contribution override), adds voluntary "
        "contributions, prorates the annual cap by min(eligible_days / 365, 1) "
        "under section MK 4(4), and rounds to the nearest cent. Matches at "
        "50% up to $521.43 (aged 18-64, no income test) before 1 July 2025, "
        "and at 25% up to $260.72 (aged 16-64, taxable income <= $180,000 "
        "under s MK 2B) from 1 July 2025. Because PolicyEngine Core stores "
        "currency variables in float32, individual taxable_income components "
        "are exact to the cent up to ~$131,072 and whole dollars are exact "
        "up to $16.7M."
    )
    reference = (
        ITA + "DLM1518602/",
        ITA + "LMS1454133/",
        ITA + "DLM1518607/",
    )
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        # Validate explicit inputs consistently across all records.
        vol_raw = calculation_amount(
            _period_only_values(person, "kiwisaver_voluntary_contribution", period, 0.0)
        )
        elig_days_raw = np.asarray(
            _period_only_values(person, "kiwisaver_mtc_eligible_days", period, -1.0),
            dtype=np.float64,
        )

        mtc_start, mtc_end = _mtc_bounds(period)
        total_mtc_days = float((mtc_end - mtc_start).days + 1)
        with np.errstate(invalid="ignore"):
            if np.any(vol_raw < 0.0):
                raise ValueError("kiwisaver_voluntary_contribution cannot be negative.")
            days_sentinel = elig_days_raw == -1.0
            non_integer_days = ~days_sentinel & (
                elig_days_raw != np.floor(elig_days_raw)
            )
            if np.any(
                ~days_sentinel
                & (
                    ~np.isfinite(elig_days_raw)
                    | (elig_days_raw < 0.0)
                    | (elig_days_raw > total_mtc_days)
                    | non_integer_days
                )
            ):
                raise ValueError(
                    "kiwisaver_mtc_eligible_days must be a whole number of days "
                    f"between 0 and {int(total_mtc_days)}, or -1 for automatic "
                    "age eligibility."
                )

        # Always validate payroll inputs (including elective rates) across the
        # population, then combine explicit kiwisaver_employee_contribution
        # overrides with calculated July-June payroll deductions (9 months in
        # `period`, 3 months in `period.offset(1, YEAR)` whenever next-year
        # payroll inputs exist).
        ty_start = _tax_year_start(period)
        next_ty_start = date(ty_start.year + 1, 4, 1)
        next_period = period.offset(1, YEAR)

        wages_1 = _kiwisaver_salary_or_wages(person, period)
        rate_1, _ = _effective_employee_rate_at(person, period, parameters, ty_start)
        member_1 = _kiwisaver_member_bool(person, period)
        suspended_1 = np.asarray(
            entity_values(person, "kiwisaver_on_savings_suspension", period),
            dtype=bool,
        )
        payroll_q1_q3 = np.where(member_1 & ~suspended_1, 0.75 * wages_1 * rate_1, 0.0)

        has_next = _person_has_period_payroll_inputs(person, next_period)
        emp_override_next_mask, emp_override_next = _formula_override_mask_and_values(
            person, "kiwisaver_employee_contribution", next_period
        )
        rate_q4_same, _ = _effective_employee_rate_at(
            person, period, parameters, next_ty_start
        )
        has_next_age = _has_recorded_explicit_input(person, "age", next_period)
        if np.any(has_next) or np.any(emp_override_next_mask) or has_next_age:
            member_2_eval = _kiwisaver_member_bool(person, next_period)
            use_next_member = has_next | emp_override_next_mask | has_next_age
            member_2 = np.where(use_next_member, member_2_eval, member_1)
        else:
            member_2 = member_1
        payroll_q4_same = np.where(
            member_2 & ~suspended_1, 0.25 * wages_1 * rate_q4_same, 0.0
        )

        if np.any(has_next):
            wages_2 = _kiwisaver_salary_or_wages(
                person, next_period, fallback_emp_period=period
            )
            rate_2, _ = _effective_employee_rate_at(
                person, next_period, parameters, next_ty_start
            )
            suspended_2 = np.asarray(
                entity_values(person, "kiwisaver_on_savings_suspension", next_period),
                dtype=bool,
            )
            payroll_q4_next = np.where(
                member_2 & ~suspended_2, 0.25 * wages_2 * rate_2, 0.0
            )
            payroll_q4 = np.where(has_next, payroll_q4_next, payroll_q4_same)
        else:
            payroll_q4 = payroll_q4_same

        if np.any(emp_override_next_mask) and emp_override_next is not None:
            with np.errstate(invalid="ignore"):
                q4_override = np.where(
                    np.isfinite(emp_override_next) & (emp_override_next >= 0.0),
                    0.25 * emp_override_next,
                    np.nan,
                )
            payroll_q4 = np.where(emp_override_next_mask, q4_override, payroll_q4)

        member_any = member_1 | member_2
        calculated_emp = payroll_q1_q3 + payroll_q4
        emp_override_mask, emp_override = _formula_override_mask_and_values(
            person, "kiwisaver_employee_contribution", period
        )
        if np.any(emp_override_mask) and emp_override is not None:
            emp_contrib = np.where(emp_override_mask, emp_override, calculated_emp)
        else:
            emp_contrib = calculated_emp

        if not np.any(member_any):
            return np.zeros(person.count, dtype=np.float64)

        ks = parameters(_mtc_instant(period)).gov.ird.kiwisaver.contribution_rates
        age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
        min_age = float(ks.eligibility.government_contribution_minimum_age)
        max_age = float(ks.eligibility.government_contribution_maximum_age)
        resident_elig = np.asarray(
            entity_values(
                person, "kiwisaver_eligible_for_government_contribution", period
            ),
            dtype=bool,
        )
        income_threshold = float(ks.rates.government_contribution_income_threshold)

        # Before 1 July 2025, no income test applies (bypass taxable_income).
        if math.isinf(income_threshold):
            income_ok = np.ones(person.count, dtype=bool)
        else:
            missed_deadline = np.asarray(
                _period_only_values(
                    person, "kiwisaver_missed_filing_deadline", period, False
                ),
                dtype=bool,
            )
            current_taxable = _taxable_income_float64(person, period)
            if np.any(missed_deadline):
                prev_taxable = _taxable_income_float64(person, period.offset(-1, YEAR))
                assessed_taxable = np.where(
                    missed_deadline, prev_taxable, current_taxable
                )
            else:
                assessed_taxable = current_taxable
            with np.errstate(invalid="ignore"):
                income_ok = np.isfinite(assessed_taxable) & (
                    assessed_taxable <= income_threshold
                )

        with np.errstate(invalid="ignore"):
            age_full_year = (age >= min_age) & (age < max_age)
            eligible_days = np.where(
                days_sentinel,
                np.where(age_full_year, MTC_PRORATION_DENOMINATOR_DAYS, 0.0),
                elig_days_raw,
            )
            vol_contrib = np.where(np.isfinite(vol_raw) & (vol_raw > 0.0), vol_raw, 0.0)
            valid_emp = np.isfinite(emp_contrib) & (emp_contrib >= 0.0)
            credit_contributions = np.where(valid_emp, emp_contrib, 0.0) + vol_contrib
            eligible = (
                member_any
                & resident_elig
                & income_ok
                & valid_emp
                & (eligible_days > 0.0)
            )
            match_rate = float(ks.rates.government_contribution_match_rate)
            full_cap = float(ks.rates.government_contribution)
            prorated_cap = full_cap * np.minimum(
                eligible_days / MTC_PRORATION_DENOMINATOR_DAYS, 1.0
            )
            matched = np.minimum(credit_contributions * match_rate, prorated_cap)
            rounded = _round_half_up_cents(matched)
        return np.where(eligible & np.isfinite(rounded), np.fmax(0.0, rounded), 0.0)

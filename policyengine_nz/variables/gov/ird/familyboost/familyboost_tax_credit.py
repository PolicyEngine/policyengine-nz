"""FamilyBoost tax credit for licensed early childhood education fees.

Statutory basis: Income Tax Act 2007, Subpart MH (sections MH 1-MH 5),
introduced from 1 July 2024 by the Taxation (Budget Measures) Act 2024 (s 60),
amended retrospectively by the Taxation (Annual Rates for 2024-25, Emergency
Response, and Remedial Measures) Act 2025 (ss 111-112), and expanded from
1 July 2025 by the Income Tax (FamilyBoost) Amendment Act 2025 (2025 No 50).
"""

from datetime import date

from policyengine_core import periods
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.periods import instant
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.ird.income_tax.taxable_income import (
    sum_currency_float64,
)
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

BUDGET_2024_URL = (
    "https://www.legislation.govt.nz/act/public/2024/19/en/latest/sections/LMS964764/"
)
REMEDIAL_2025_URL = (
    "https://www.legislation.govt.nz/act/public/2025/0009/latest/LMS978264.html"
)
EXPANSION_2025_URL = "https://www.legislation.govt.nz/act/public/2025/50/en/latest/"
QUARTERS_PER_YEAR = 4.0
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
    """Look up `(found, raw_value)` for `name` at `period` inside a situation dict."""
    var_data = p_data.get(name)
    if not isinstance(var_data, dict):
        return False, None
    best_period = None
    best_value = None
    for p_str, val in var_data.items():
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


def _per_person_explicit_mask(person, name: str, period) -> np.ndarray:
    """Return per-person mask of records that explicitly supplied `name` at `period`."""
    if not _has_recorded_explicit_input(person, name, period):
        return np.zeros(person.count, dtype=bool)
    situation = getattr(person.simulation, "situation_input", None)
    if not isinstance(situation, dict) or not isinstance(situation.get("people"), dict):
        return np.ones(person.count, dtype=bool)
    people = list(situation["people"].values())
    n_base = len(people)
    if n_base == 0 or person.count % n_base != 0:
        return np.ones(person.count, dtype=bool)
    base_mask = np.array(
        [
            _situation_person_entry_for_period(p_data, name, period, allow_carry=False)[
                0
            ]
            for p_data in people
        ],
        dtype=bool,
    )
    if not np.any(base_mask):
        return np.ones(person.count, dtype=bool)
    return np.tile(base_mask, person.count // n_base)


def _exact_float64_variable(person, name: str, period) -> np.ndarray:
    """Read `name` in float64, recovering full precision from situation_input when unchanged."""
    stored = entity_values(person, name, period)
    recovered = calculation_amount(stored)
    situation = getattr(person.simulation, "situation_input", None)
    if not isinstance(situation, dict) or not isinstance(situation.get("people"), dict):
        return recovered
    people = list(situation["people"].values())
    n_base = len(people)
    if n_base == 0 or person.count % n_base != 0:
        return recovered
    n_slices = person.count // n_base
    out = recovered.copy()
    for base_idx, p_data in enumerate(people):
        found, raw_val = _situation_person_entry_for_period(
            p_data, name, period, allow_carry=True
        )
        if not found or raw_val is None:
            continue
        try:
            f64_val = float(raw_val)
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


def _exact_taxable_income_float64(person, period):
    """Compute non-negative annual taxable income in float64 while preserving nonfinite flags."""
    explicit_mask = _per_person_explicit_mask(person, "taxable_income", period)
    any_explicit = _has_recorded_explicit_input(person, "taxable_income", period)
    stored_raw = entity_values(person, "taxable_income", period)
    stored_f64 = _exact_float64_variable(person, "taxable_income", period)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        stored_clean = np.where(
            np.isfinite(stored_f64), np.fmax(0.0, stored_f64), np.nan
        )

        # Sum components while propagating ANY nonfinite component (-inf, +inf, NaN)
        # as NaN rather than flooring -inf to 0.
        derived_sum = np.zeros(person.count, dtype=np.float64)
        all_finite = np.ones(person.count, dtype=bool)
        for comp in _TAXABLE_INCOME_COMPONENTS:
            c_val = _exact_float64_variable(person, comp, period)
            all_finite &= np.isfinite(c_val)
            derived_sum = derived_sum + np.where(np.isfinite(c_val), c_val, 0.0)
        derived = np.where(all_finite, np.fmax(0.0, derived_sum), np.nan)

        baseline_f32 = sum_currency_float64(person, _TAXABLE_INCOME_COMPONENTS, period)
        baseline_f32 = np.where(
            np.isnan(baseline_f32), np.nan, np.fmax(0.0, baseline_f32)
        ).astype(stored_raw.dtype)
        matches_baseline = (baseline_f32 == stored_raw) | (
            np.isnan(baseline_f32) & np.isnan(stored_raw)
        )

    return np.where(
        explicit_mask,
        stored_clean,
        np.where(
            any_explicit | matches_baseline,
            derived,
            stored_clean,
        ),
    )


def _has_explicit_benefit_units(person) -> bool:
    """Return True when benefit units are explicitly modelled (situation or dataset)."""
    situation = getattr(person.simulation, "situation_input", None)
    if isinstance(situation, dict):
        return bool(situation.get("benefit_units"))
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
        q_inc_inputs = []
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
            q_inc_inputs.append(np.where(qi_sent, raw_annual_q_income, qi_raw))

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
            q_inc_raw = q_inc_inputs[q_idx - 1]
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

            # Propagate a combined quarterly income override supplied on either
            # linked partner onto the claiming partner (and reject conflicting overrides).
            with np.errstate(invalid="ignore"):
                own_sent = q_inc_raw == -1.0
                partner_has_ov = np.where(
                    with_partner,
                    partner_sum((~own_sent).astype(int)) > 0,
                    False,
                )
                partner_ov_val = np.where(
                    with_partner,
                    partner_sum(np.where(~own_sent, q_inc_raw, 0.0)),
                    -1.0,
                )
                both_ov = with_partner & ~own_sent & partner_has_ov
                if np.any(both_ov):
                    conflict = both_ov & ~(
                        np.isclose(q_inc_raw, partner_ov_val, rtol=0.0, atol=1e-6)
                        | (np.isnan(q_inc_raw) & np.isnan(partner_ov_val))
                    )
                    if np.any(conflict):
                        raise ValueError(
                            "Linked partners supplied conflicting "
                            "familyboost_quarterly_tax_credit_income overrides."
                        )
                effective_q_inc_raw = np.where(
                    with_partner & own_sent & partner_has_ov,
                    partner_ov_val,
                    q_inc_raw,
                )
                eff_sent = effective_q_inc_raw == -1.0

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
                            own_clean + partner_taxable,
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

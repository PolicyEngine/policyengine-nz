"""Rates Rebate scheme calculation (Rates Rebate Act 1973, ss 3-5)."""

from decimal import Decimal, ROUND_FLOOR

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

RRA = "https://www.legislation.govt.nz/act/public/1973/0005/latest/"
DEPENDENT_CHILD_AGE_LIMIT = 18.0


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
        rates = calculation_amount(
            _period_only_values(person, "rates_payable_before_rebate", period, 0.0)
        )
        with np.errstate(invalid="ignore"):
            if np.any(rates < 0.0):
                raise ValueError("rates_payable_before_rebate must be non-negative.")

        raw_inc = calculation_amount(
            _period_only_values(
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
            entity_values(person, "rates_rebate_dependants", period), dtype=np.int64
        )
        if np.any(raw_deps < -1):
            raise ValueError("rates_rebate_dependants must be non-negative or -1.")

        is_ratepayer = np.asarray(
            entity_values(person, "rates_rebate_is_residential_ratepayer", period),
            dtype=bool,
        )
        if not np.any(is_ratepayer):
            return np.zeros(person.count, dtype=np.float64)

        age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
        supergold_flag = np.asarray(
            entity_values(person, "rates_rebate_is_supergold_cardholder", period),
            dtype=bool,
        )
        with np.errstate(invalid="ignore"):
            is_supergold = (
                supergold_flag
                | (np.isfinite(age) & (age >= 65.0))
                | np.asarray(
                    entity_values(person, "receiving_nz_super", period), dtype=bool
                )
                | np.asarray(
                    entity_values(person, "receiving_veterans_pension", period),
                    dtype=bool,
                )
            )

        unit = person.benefit_unit
        adult = person.has_role(BenefitUnit.ADULT)
        child_role = person.has_role(BenefitUnit.CHILD)
        fin_indep = np.asarray(
            entity_values(person, "is_financially_independent", period), dtype=bool
        )
        with np.errstate(invalid="ignore"):
            dep_child = child_role & (age < DEPENDENT_CHILD_AGE_LIMIT) & ~fin_indep
        linked_deps = np.where(adult, unit.sum(dep_child, role=BenefitUnit.CHILD), 0)
        n_deps = np.where(raw_deps == -1, linked_deps, raw_deps)

        base_thr = np.where(
            is_supergold,
            float(p.income_abatement_threshold.supergold),
            float(p.income_abatement_threshold.standard),
        )
        adj_thr = base_thr + float(p.dependant_increment) * np.maximum(
            0, n_deps
        ).astype(np.float64)

        # Derive household income from ratepayer + linked partner in explicit
        # or same-household partnered benefit unit when override is sentinel -1.
        sole_parent = np.asarray(
            entity_values(person, "is_sole_parent", period), dtype=bool
        )
        has_partner = np.asarray(
            entity_values(person, "has_partner", period), dtype=bool
        )
        partnered = has_partner & ~sole_parent
        household = person.household.members_entity_id

        def partner_sum(values):
            return unit.sum(values, role=BenefitUnit.ADULT) - values

        with_partner = (
            adult
            & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
            & (unit.sum(partnered, role=BenefitUnit.ADULT) == 2)
            & (partner_sum(household) == household)
        )
        unlinked_partner = is_ratepayer & partnered & ~with_partner & inc_sent
        if np.any(unlinked_partner):
            raise ValueError(
                "Partnered Rates Rebate without a linked partner requires an "
                "explicit rates_rebate_household_income_override."
            )

        own_inc = calculation_amount(entity_values(person, "taxable_income", period))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            own_pos = np.where(np.isnan(own_inc), np.nan, np.fmax(0.0, own_inc))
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

        reduction = _exact_floor_div_reduction(
            hh_inc, adj_thr, float(p.income_reduction_divisor)
        )
        base_excess = float(p.base_excess_threshold)
        max_rebate = float(p.maximum_rebate)
        with np.errstate(invalid="ignore"):
            excess_rates = np.fmax(0.0, rates - base_excess)
            # Exact 2/3 multiplication matching s 3(1)(a)(i).
            before_cap = np.fmax(0.0, (excess_rates * 2.0 / 3.0) - reduction)
            capped = np.minimum(before_cap, max_rebate)
            valid = is_ratepayer & np.isfinite(rates) & np.isfinite(reduction)
            return np.where(valid, capped, 0.0)

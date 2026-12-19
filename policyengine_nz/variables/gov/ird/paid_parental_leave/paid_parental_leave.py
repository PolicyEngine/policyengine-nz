"""Paid Parental Leave calculation (Parental Leave and Employment Protection Act 1987 Part 7A)."""

from decimal import Decimal

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.periods import Instant, Period
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

PLEPA = "https://www.legislation.govt.nz/act/public/1987/0129/latest/DLM120109.html"


def _has_recorded_explicit_input(person, name: str, period) -> bool:
    """Check explicit input while recording a store_history dependency for branches."""
    store_history = getattr(person.simulation, "_store_history", None)
    if store_history is not None:
        store_history.record_store(name, period, next_sequence_number())
    return has_explicit_input(person, name, period)


def _ppl_year_periods(period) -> tuple:
    """Return equivalent July-to-June annual period keys (bare Y and year:(Y-1)-07)."""
    end_year = period.start.year + 1 if period.start.month >= 7 else period.start.year
    bare = Period((YEAR, Instant((end_year, 1, 1)), 1))
    july = Period((YEAR, Instant((end_year - 1, 7, 1)), 1))
    if period == bare:
        return (bare, july)
    if period == july:
        return (july, bare)
    return (period,)


def _ppl_period_values(person, name: str, period, default):
    """Read an input from `period` or its equivalent July-year alias (no carry-over)."""
    for candidate in _ppl_year_periods(period):
        if _has_recorded_explicit_input(person, name, candidate):
            return entity_values(person, name, candidate)
    return np.full(person.count, default)


class paid_parental_leave_eligible(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Eligible for Paid Parental Leave (PLEPA 1987 Part 7A)"
    documentation = (
        "Whether the person is an eligible primary carer satisfying the "
        "employment or self-employment work test (at least 10 hours/week "
        "across at least 26 of the preceding 52 weeks under section 2BA) for "
        "Paid Parental Leave. Period-specific."
    )
    reference = PLEPA


class paid_parental_leave_average_weekly_earnings(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Average weekly earnings for Paid Parental Leave (s 71M)"
    documentation = (
        "Primary carer's gross ordinary weekly pay or average weekly earnings "
        "used to calculate the weekly Paid Parental Leave rate under section "
        "71M. Sentinel -1 derives from max(0, employment_income) / 52. "
        "Period-specific."
    )
    reference = PLEPA
    unit = NZD


class paid_parental_leave_weeks_taken(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Total Paid Parental Leave weeks taken before transfers (s 71J)"
    documentation = (
        "Number of Paid Parental Leave weeks claimed across the entitlement "
        "(capped at the statutory 26-week maximum). Sentinel -1 uses the full "
        "statutory entitlement_weeks parameter (26). Period-specific."
    )
    reference = PLEPA


class paid_parental_leave_transfer_requested(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Requested transfer of Paid Parental Leave entitlement to partner (s 71E)"
    documentation = (
        "Whether an eligible primary carer has requested to transfer part or "
        "all of their Paid Parental Leave entitlement to an eligible spouse "
        "or partner under section 71E. Period-specific."
    )
    reference = PLEPA


class paid_parental_leave_transfer_recipient_eligible(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Transfer recipient is eligible spouse/partner primary carer (s 71E)"
    documentation = (
        "Whether the intended transferee is the primary carer's spouse or "
        "partner, assumes primary care, meets the parental leave work test, "
        "and the entitlement has not already been transferred. Period-specific."
    )
    reference = PLEPA


class paid_parental_leave_transfer_requested_weeks(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weeks of Paid Parental Leave requested to transfer to partner (s 71E)"
    documentation = (
        "Number of Paid Parental Leave weeks transferred from the eligible "
        "primary carer to their eligible spouse or partner (capped at the "
        "claimant's available entitlement weeks). Period-specific."
    )
    reference = PLEPA


class paid_parental_leave_transfer_recipient_average_weekly_earnings(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Transfer recipient's average weekly earnings for Paid Parental Leave"
    documentation = (
        "Gross weekly earnings of the spouse or partner receiving transferred "
        "Paid Parental Leave weeks under section 71M. Period-specific."
    )
    reference = PLEPA
    unit = NZD


def _ppl_weekly_rate_f64(person, period, parameters) -> np.ndarray:
    """Compute exact float64 weekly Paid Parental Leave rate."""
    p = parameters(period).gov.ird.paid_parental_leave.rates
    eligible = np.asarray(
        _ppl_period_values(person, "paid_parental_leave_eligible", period, False),
        dtype=bool,
    )
    if not np.any(eligible):
        return np.zeros(person.count, dtype=np.float64)

    raw_awe = calculation_amount(
        _ppl_period_values(
            person, "paid_parental_leave_average_weekly_earnings", period, -1.0
        )
    )
    with np.errstate(invalid="ignore"):
        awe_sent = raw_awe == -1.0
        if np.any(eligible & ~awe_sent & (raw_awe < 0.0)):
            raise ValueError(
                "paid_parental_leave_average_weekly_earnings must be non-negative or -1."
            )

    emp = calculation_amount(entity_values(person, "employment_income", period))
    max_rate = Decimal(str(float(p.maximum_weekly_rate)))
    zero = Decimal("0")
    weeks = Decimal(str(int(WEEKS_IN_YEAR)))
    out = np.zeros(person.count, dtype=np.float64)
    for i in np.flatnonzero(eligible):
        if awe_sent[i]:
            e = float(emp[i])
            if not np.isfinite(e):
                continue
            wk = max(zero, Decimal(str(e))) / weeks
        else:
            r = float(raw_awe[i])
            if not np.isfinite(r):
                continue
            wk = max(zero, Decimal(str(r)))
        out[i] = float(min(wk, max_rate))
    return out


class paid_parental_leave_weekly_rate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Weekly Paid Parental Leave payment rate (PLEPA 1987 s 71M)"
    documentation = (
        "Gross weekly Paid Parental Leave payment rate under section 71M of "
        "the Parental Leave and Employment Protection Act 1987: the lower of "
        "the primary carer's average weekly earnings and the statutory "
        "maximum weekly rate ($754.87 from 1 July 2024, $788.66 from 1 July "
        "2025, $811.05 from 1 July 2026). Earlier periods return 0."
    )
    reference = PLEPA
    unit = NZD

    def formula_2024_07_01(person, period, parameters):
        return _ppl_weekly_rate_f64(person, period, parameters)


class paid_parental_leave_transferred_weeks(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Paid Parental Leave weeks transferred to partner (s 71E)"
    documentation = (
        "Number of Paid Parental Leave weeks transferred to an eligible "
        "spouse or partner primary carer under section 71E (capped at the "
        "claimant's available entitlement weeks). Earlier periods return 0."
    )
    reference = PLEPA

    def formula_2024_07_01(person, period, parameters):
        p = parameters(period).gov.ird.paid_parental_leave.rates
        eligible = np.asarray(
            _ppl_period_values(person, "paid_parental_leave_eligible", period, False),
            dtype=bool,
        )
        req = np.asarray(
            _ppl_period_values(
                person, "paid_parental_leave_transfer_requested", period, False
            ),
            dtype=bool,
        )
        recip_ok = np.asarray(
            _ppl_period_values(
                person, "paid_parental_leave_transfer_recipient_eligible", period, False
            ),
            dtype=bool,
        )
        can_transfer = eligible & req & recip_ok
        if not np.any(can_transfer):
            return np.zeros(person.count, dtype=np.float64)

        raw_taken = calculation_amount(
            _ppl_period_values(person, "paid_parental_leave_weeks_taken", period, -1.0)
        )
        req_weeks = calculation_amount(
            _ppl_period_values(
                person, "paid_parental_leave_transfer_requested_weeks", period, 0.0
            )
        )
        with np.errstate(invalid="ignore"):
            taken_sent = raw_taken == -1.0
            if np.any(can_transfer & ~taken_sent & (raw_taken < 0.0)):
                raise ValueError(
                    "paid_parental_leave_weeks_taken must be non-negative or -1."
                )
            if np.any(can_transfer & (req_weeks < 0.0)):
                raise ValueError(
                    "paid_parental_leave_transfer_requested_weeks must be non-negative."
                )
            max_weeks = float(p.entitlement_weeks)
            avail_weeks = np.where(
                taken_sent,
                max_weeks,
                np.where(
                    np.isfinite(raw_taken), np.minimum(raw_taken, max_weeks), np.nan
                ),
            )
            valid = can_transfer & np.isfinite(avail_weeks) & np.isfinite(req_weeks)
            return np.where(valid, np.minimum(req_weeks, avail_weeks), 0.0)


class paid_parental_leave_transferred_total(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Transferred Paid Parental Leave total payment (s 71E, s 71M)"
    documentation = (
        "Total gross Paid Parental Leave payment for weeks transferred to an "
        "eligible spouse or partner under sections 71E and 71M (transferred "
        "weeks times the lesser of the recipient's average weekly earnings "
        "and the statutory maximum weekly rate). Earlier periods return 0."
    )
    reference = PLEPA
    unit = NZD

    def formula_2024_07_01(person, period, parameters):
        p = parameters(period).gov.ird.paid_parental_leave.rates
        t_weeks = calculation_amount(
            entity_values(person, "paid_parental_leave_transferred_weeks", period)
        )
        with np.errstate(invalid="ignore"):
            active = np.isfinite(t_weeks) & (t_weeks > 0.0)
        if not np.any(active):
            return np.zeros(person.count, dtype=np.float64)

        recip_awe = calculation_amount(
            _ppl_period_values(
                person,
                "paid_parental_leave_transfer_recipient_average_weekly_earnings",
                period,
                0.0,
            )
        )
        with np.errstate(invalid="ignore"):
            if np.any(active & (recip_awe < 0.0)):
                raise ValueError(
                    "paid_parental_leave_transfer_recipient_average_weekly_earnings "
                    "must be non-negative."
                )
        max_rate = Decimal(str(float(p.maximum_weekly_rate)))
        zero = Decimal("0")
        out = np.zeros(person.count, dtype=np.float64)
        for i in np.flatnonzero(active):
            a = float(recip_awe[i])
            w = float(t_weeks[i])
            if not (np.isfinite(a) and np.isfinite(w)):
                continue
            rate = min(max(zero, Decimal(str(a))), max_rate)
            out[i] = float(rate * Decimal(str(w)))
        return out


class paid_parental_leave(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Paid Parental Leave"
    documentation = (
        "Total gross Paid Parental Leave payable to the primary carer under "
        "Part 7A of the Parental Leave and Employment Protection Act 1987 "
        "(effective from 1 July 2024, covering 2024-25 through 2026-27): "
        "retained entitlement weeks (up to 26 minus any weeks transferred to "
        "a partner under section 71E) times the weekly rate under section 71M. "
        "Earlier periods return 0."
    )
    reference = PLEPA
    unit = NZD

    def formula_2024_07_01(person, period, parameters):
        p = parameters(period).gov.ird.paid_parental_leave.rates
        eligible = np.asarray(
            _ppl_period_values(person, "paid_parental_leave_eligible", period, False),
            dtype=bool,
        )
        if not np.any(eligible):
            return np.zeros(person.count, dtype=np.float64)

        raw_taken = calculation_amount(
            _ppl_period_values(person, "paid_parental_leave_weeks_taken", period, -1.0)
        )
        with np.errstate(invalid="ignore"):
            taken_sent = raw_taken == -1.0
            if np.any(eligible & ~taken_sent & (raw_taken < 0.0)):
                raise ValueError(
                    "paid_parental_leave_weeks_taken must be non-negative or -1."
                )

        weekly = _ppl_weekly_rate_f64(person, period, parameters)
        transferred = calculation_amount(
            entity_values(person, "paid_parental_leave_transferred_weeks", period)
        )
        max_weeks = Decimal(str(float(p.entitlement_weeks)))
        zero = Decimal("0")
        out = np.zeros(person.count, dtype=np.float64)
        for i in np.flatnonzero(eligible):
            w_rate = float(weekly[i])
            t_wk = float(transferred[i])
            if not (np.isfinite(w_rate) and np.isfinite(t_wk)):
                continue
            if taken_sent[i]:
                claim_wk = max_weeks
            else:
                r = float(raw_taken[i])
                if not np.isfinite(r):
                    continue
                claim_wk = min(max_weeks, max(zero, Decimal(str(r))))
            own_wk = max(zero, claim_wk - max(zero, Decimal(str(t_wk))))
            out[i] = float(Decimal(str(w_rate)) * own_wk)
        return out

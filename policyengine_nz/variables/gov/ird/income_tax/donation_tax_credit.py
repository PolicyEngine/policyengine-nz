"""Donation tax credits for charitable gifts and payroll giving.

Statutory basis:
- Income Tax Act 2007, Subpart LD (sections LD 1-LD 8) and section LA 7.
- Tax Administration Act 1994, section 41A (refund claims for charitable or
  other public benefit gifts).
- Taxation (Budget Measures) Act 2026 (2026 No 25), section 6 (inserting the
  $100,000 ceiling in section LD 1(3) for gifts made on or after 1 April 2027).
"""

from decimal import Decimal, localcontext

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.errors import ParameterNotFoundError

from policyengine_nz.model_api import NZD, YEAR, Person, Variable, np
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

LD1_URL = "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518016.html"
LD2_URL = "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518020.html"
LD3_URL = "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518022.html"
LD4_URL = "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM2781407.html"
YA1_URL = "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html"
TAA_41A_URL = (
    "https://www.legislation.govt.nz/act/public/1994/0166/latest/DLM351302.html"
)
BUDGET_2026_URL = (
    "https://www.legislation.govt.nz/act/public/2026/0025/latest/whole.html"
)

FIRST_BARE_TAX_YEAR = 2022
FIRST_APRIL_TAX_YEAR = 2021
PAYROLL_TAX_SENTINEL = -1.0


def _check_modeled_period(period):
    """Validate that `period` is a modeled NZ tax year from 2021-22 onwards.

    Accepts bare tax years (`2022` = 2021-22 through `2028` = 2027-28+) and
    April-start tax years (`year:2021-04` = 2021-22 onwards), matching
    ``income_tax``.
    """
    if period.unit != YEAR:
        raise ValueError(
            "Donation tax credits require a full tax-year period from 2021-22 "
            f"(period 2022 or year:2021-04) onwards; got period {period}."
        )
    start = period.start
    is_bare_year = (
        start.month == 1 and start.day == 1 and start.year >= FIRST_BARE_TAX_YEAR
    )
    is_april_year = (
        start.month == 4 and start.day == 1 and start.year >= FIRST_APRIL_TAX_YEAR
    )
    if not (is_bare_year or is_april_year):
        raise ValueError(
            "Donation tax credits require a bare tax-year period starting on "
            "1 January from 2022 onwards or an April-start tax year from "
            f"year:2021-04 onwards; got period {period}."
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


def _validated_nonnegative_currency(person, name: str, period) -> np.ndarray:
    raw = np.asarray(_period_only_values(person, name, period, 0.0))
    vals = np.asarray(calculation_amount(raw), dtype=np.float64)
    if np.any(~np.isfinite(vals)):
        raise ValueError(f"{name} must be finite.")
    if np.any(vals < 0.0):
        raise ValueError(f"{name} must be non-negative.")
    return vals


def _rate_decimal(rate_value: float) -> Decimal:
    """Return one third to the precision of the decimal context or the reform rate."""
    rate = float(rate_value)
    if not np.isfinite(rate) or rate < 0.0:
        raise ValueError(
            f"Donation tax credit rate must be finite and non-negative; got {rate}."
        )
    if abs(rate - (1.0 / 3.0)) <= 1e-15:
        return Decimal(1) / Decimal(3)
    return Decimal(str(rate))


class charitable_donations(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = 0.0
    label = "Charitable or public benefit donations"
    documentation = (
        "Enter the year's total qualifying monetary gifts of $5 or more each. "
        "Exclude smaller gifts before adding them. The model sees only the "
        "total, so entering three $4 gifts as $12 would wrongly earn $4. "
        "Exclude payroll gifts, gifts by will and forgiven debts. LD 1 covers "
        "gifts made by the person. Each partner has a separate credit, taxable "
        "income limit and, from 1 April 2027, $100,000 limit. The model does "
        "not split receipts. Enter each partner's share without exceeding the "
        "receipt in total. Inland Revenue's December 2025 sharing guidance "
        "predates the cap. The model takes no position on whether splitting "
        "one gift above $100,000 allows a couple to use two limits. "
        "Read for the queried year only."
    )
    reference = (
        LD1_URL,
        LD3_URL,
        TAA_41A_URL,
        "https://www.ird.govt.nz/income-tax/income-tax-for-individuals/"
        "individual-tax-credits/donation-tax-credits/"
        "sharing-and-transferring-your-donation-tax-credit",
    )
    unit = NZD


class payroll_donations(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = 0.0
    label = "Payroll donations"
    documentation = (
        "Total qualifying payroll donations deducted from PAYE income payments "
        "during the tax year under sections LD 4 to LD 8 of the Income Tax Act "
        "2007. Read for the queried period only (no multi-year carry-over)."
    )
    reference = (LD4_URL,)
    unit = NZD


class donation_tax_credit_is_absentee(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Absentee excluded from donation tax credit"
    documentation = (
        "True only if the person was never resident in New Zealand during "
        "the tax year (YA 1), excluding them from the LD 1 credit under "
        "LD 2(a). A part-year resident is not an absentee. Read for the "
        "queried year only."
    )
    reference = (LD2_URL, YA1_URL)


class payroll_donation_credit_limit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = PAYROLL_TAX_SENTINEL
    label = "Annual payroll donation credit limit"
    documentation = (
        "For each pay period take the smaller of one third of payroll gifts "
        "and the tax on that period's pay (LD 4(4)). Enter the year's sum "
        "for the exact credit. The default -1 estimates the limit from the "
        "annual scale on employment_income alone. This works for even pay "
        "and gifts under the ordinary scale. Supply the sum for uneven pay "
        "or gifts, gifts in only some periods, code ME, or a secondary tax "
        "code (a second job, or a job beside NZ Superannuation or a benefit). "
        "The limit applies only to the queried year."
    )
    reference = (LD4_URL,)
    unit = NZD


class donation_tax_credit_qualifying_donations(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Qualifying donations for donation tax credit"
    documentation = (
        "Annual charitable or other public benefit gifts eligible for the "
        "section LD 1 tax credit after applying the absentee exclusion (s LD 2(a)), "
        "$5 minimum gift threshold (s LD 3(1)), taxable income cap (s LD 1(3)), "
        "and from 1 April 2027 the $100,000 statutory "
        "ceiling (Taxation (Budget Measures) Act 2026, s 6)."
    )
    reference = (LD1_URL, LD2_URL, LD3_URL, TAA_41A_URL, BUDGET_2026_URL)
    unit = NZD

    def formula(person, period, parameters):
        _check_modeled_period(period)
        p = parameters(period).gov.ird.income_tax.donation_tax_credit

        gifts = _validated_nonnegative_currency(person, "charitable_donations", period)
        absentee = np.asarray(
            _period_only_values(
                person, "donation_tax_credit_is_absentee", period, False
            ),
            dtype=bool,
        )

        min_gift = float(p.minimum_gift_amount)
        if not np.isfinite(min_gift) or min_gift < 0.0:
            raise ValueError(
                f"minimum_gift_amount must be finite and non-negative; got {min_gift}."
            )
        try:
            max_cap_raw = p.max_qualifying_donations
        except ParameterNotFoundError:
            max_cap_raw = None
        max_cap_dec = None
        if max_cap_raw is not None:
            max_cap_val = float(max_cap_raw)
            if not np.isfinite(max_cap_val) or max_cap_val < 0.0:
                raise ValueError(
                    f"max_qualifying_donations must be None or finite non-negative; got {max_cap_val}."
                )
            max_cap_dec = Decimal(str(max_cap_val))

        min_gift_dec = Decimal(str(min_gift))
        need_taxable = np.zeros(person.count, dtype=bool)
        for i in range(person.count):
            if not absentee[i] and Decimal(str(float(gifts[i]))) >= min_gift_dec:
                need_taxable[i] = True

        out = np.zeros(person.count, dtype=np.float64)
        if not np.any(need_taxable):
            return out

        raw_taxable = np.asarray(entity_values(person, "taxable_income", period))
        taxable = np.asarray(calculation_amount(raw_taxable), dtype=np.float64)

        with localcontext() as ctx:
            ctx.prec = 50
            for i in range(person.count):
                if not need_taxable[i]:
                    continue
                ti = float(taxable[i])
                if np.isnan(ti) or np.isposinf(ti):
                    raise ValueError(
                        "taxable_income must be finite (or <= 0) for donation_tax_credit claimants."
                    )
                if np.isneginf(ti) or ti <= 0.0:
                    continue
                cap = Decimal(str(ti))
                if max_cap_dec is not None and max_cap_dec < cap:
                    cap = max_cap_dec
                eligible = min(Decimal(str(float(gifts[i]))), cap)
                out[i] = float(max(Decimal(0), eligible))

        return out


class donation_tax_credit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Donation tax credit"
    documentation = (
        "Annual refundable tax credit for charitable or other public benefit "
        "gifts under sections LD 1 and LA 7 of the Income Tax Act 2007 and "
        "section 41A of the Tax Administration Act 1994, calculated at 33 1/3% "
        "of qualifying donations (capped at taxable income, and from 1 April "
        "2027 capped at the lesser of $100,000 and taxable income). Stored "
        "in single precision before rounding. Inland Revenue truncates refunds "
        "to two decimal places. A $5 gift gives about $1.6667 here and a "
        "$1.66 refund."
    )
    reference = (LD1_URL, TAA_41A_URL, BUDGET_2026_URL)
    unit = NZD

    def formula(person, period, parameters):
        _check_modeled_period(period)
        p = parameters(period).gov.ird.income_tax.donation_tax_credit

        raw_qual = np.asarray(
            entity_values(person, "donation_tax_credit_qualifying_donations", period)
        )
        qual = np.asarray(calculation_amount(raw_qual), dtype=np.float64)

        out = np.zeros(person.count, dtype=np.float64)
        with localcontext() as ctx:
            ctx.prec = 50
            rate_dec = _rate_decimal(p.credit_rate)
            for i in range(person.count):
                q = float(qual[i])
                if not np.isfinite(q):
                    raise ValueError(
                        "donation_tax_credit_qualifying_donations must be finite."
                    )
                if q <= 0.0:
                    continue
                out[i] = float(Decimal(str(q)) * rate_dec)
        return out


class payroll_donation_credit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Payroll donation tax credit"
    documentation = (
        "Employer's non-refundable credit (LD 4(5)) of one third of payroll "
        "gifts, limited to tax on pay each pay period (LD 4(4)). The annual "
        "estimate uses the ordinary scale on non-negative employment_income "
        "alone unless payroll_donation_credit_limit is supplied. The employer's "
        "credit can exceed the year's tax remaining after other credits."
    )
    reference = (LD4_URL,)
    unit = NZD

    def formula(person, period, parameters):
        _check_modeled_period(period)
        p = parameters(period).gov.ird.income_tax.donation_tax_credit

        donations = _validated_nonnegative_currency(person, "payroll_donations", period)
        raw_cap = np.asarray(
            _period_only_values(
                person,
                "payroll_donation_credit_limit",
                period,
                PAYROLL_TAX_SENTINEL,
            )
        )
        limits = np.asarray(calculation_amount(raw_cap), dtype=np.float64)
        if np.any(~np.isfinite(limits)):
            raise ValueError("payroll_donation_credit_limit must be finite.")
        is_sentinel = limits == PAYROLL_TAX_SENTINEL
        if np.any((~is_sentinel) & (limits < 0.0)):
            raise ValueError(
                "payroll_donation_credit_limit must be non-negative (or sentinel -1.0)."
            )

        positive_mask = donations > 0.0
        out = np.zeros(person.count, dtype=np.float64)
        if not np.any(positive_mask):
            return out

        estimate = positive_mask & is_sentinel
        if np.any(estimate):
            raw_pay = np.asarray(entity_values(person, "employment_income", period))
            pay = calculation_amount(raw_pay[estimate])
            if not np.all(np.isfinite(pay)):
                raise ValueError(
                    "employment_income must be finite for payroll estimates."
                )
            schedule = parameters(period).gov.ird.income_tax.schedule
            limits[estimate] = schedule.calc(np.maximum(pay, 0.0))

        with localcontext() as ctx:
            ctx.prec = 50
            rate_dec = _rate_decimal(p.payroll_credit_rate)
            for i in range(person.count):
                if not positive_mask[i]:
                    continue
                tax_cap = Decimal(str(float(limits[i])))
                raw_credit = Decimal(str(float(donations[i]))) * rate_dec
                out[i] = float(min(raw_credit, tax_cap))

        return out


class total_donation_tax_credits(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Total donation tax credits"
    documentation = (
        "Combined annual tax credits for charitable or other public benefit "
        "gifts (section LD 1) and payroll donations (section LD 4) under "
        "Subpart LD of the Income Tax Act 2007. A person giving both ways "
        "gets both credits on separate gifts. Never enter a gift twice. "
        "We read 'in relation to the credit' in LD 2(g) with LD 4(6) and "
        "Inland Revenue's payroll giving guidance. Its general donation page "
        "could instead suggest that payroll donors cannot claim LD 1 at all. "
        "income_tax_after_credits already accounts for the payroll credit, "
        "so do not subtract this total from it."
    )
    reference = (
        LD1_URL,
        LD2_URL,
        LD4_URL,
        "https://www.ird.govt.nz/payroll-giving",
        "https://www.ird.govt.nz/income-tax/income-tax-for-individuals/"
        "individual-tax-credits/donation-tax-credits/about-donation-tax-credits",
    )
    unit = NZD

    def formula(person, period, parameters):
        _check_modeled_period(period)
        dtc = np.asarray(
            calculation_amount(
                np.asarray(entity_values(person, "donation_tax_credit", period))
            ),
            dtype=np.float64,
        )
        pdc = np.asarray(
            calculation_amount(
                np.asarray(entity_values(person, "payroll_donation_credit", period))
            ),
            dtype=np.float64,
        )
        out = np.empty(person.count, dtype=np.float64)
        with localcontext() as ctx:
            ctx.prec = 50
            for i in range(person.count):
                d_val = float(dtc[i])
                p_val = float(pdc[i])
                if not (np.isfinite(d_val) and np.isfinite(p_val)):
                    raise ValueError(
                        "donation_tax_credit and payroll_donation_credit must be finite."
                    )
                out[i] = float(Decimal(str(d_val)) + Decimal(str(p_val)))
        return out

"""FamilyBoost tax credit for licensed early childhood education fees.

Statutory basis: Income Tax Act 2007, Subpart MH (sections MH 1-MH 5),
introduced from 1 July 2024 by the Taxation (Budget Measures) Act 2024 and
expanded from 1 July 2025 by the Income Tax (FamilyBoost) Amendment Act 2025.
"""

from datetime import date

from policyengine_core.periods import instant

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.ird.income_tax.taxable_income import (
    sum_currency_float64,
)
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

ITA = "https://www.legislation.govt.nz/act/public/2007/97/en/latest/sections/"
QUARTERS_PER_YEAR = 4.0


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


def _period_only_values(person, name: str, period, default):
    """Read an input only if explicitly supplied for `period` (no auto carry-over)."""
    if not has_explicit_input(person, name, period):
        return np.full(person.count, default)
    return entity_values(person, name, period)


def _exact_taxable_income_float64(person, period):
    """Compute annual taxable income in float64 exact cents."""
    if has_explicit_input(person, "taxable_income", period):
        return calculation_amount(entity_values(person, "taxable_income", period))
    components = (
        "employment_income",
        "self_employment_income",
        "investment_income",
        "nz_superannuation",
        "jobseeker_support",
        "jobseeker_support_tax",
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        total = sum_currency_float64(person, components, period)
        return np.where(np.isnan(total), np.nan, np.fmax(0.0, total))


def _linked_partner_context(person, period):
    """Identify linked relationship partners in a two-adult benefit unit."""
    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    has_partner = np.asarray(entity_values(person, "has_partner", period), dtype=bool)
    separated = np.asarray(
        _period_only_values(
            person, "familyboost_separated_no_partner_at_quarter_end", period, False
        ),
        dtype=bool,
    )
    active_partner = has_partner & ~separated
    household = person.household.members_entity_id
    bu_ids = person.simulation.populations["benefit_unit"].ids
    default_unit = len(bu_ids) == 1 and str(bu_ids[0]) == "benefit_unit"

    def partner_sum(values):
        return unit.sum(values, role=BenefitUnit.ADULT) - values

    same_hh = partner_sum(household) == household
    two_adult = (
        adult
        & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
        & (same_hh | (not default_unit))
    )
    any_active = unit.sum(active_partner, role=BenefitUnit.ADULT) >= 1
    with_partner = two_adult & any_active & ~separated & ~(partner_sum(separated) > 0)
    return with_partner, active_partner, partner_sum


class familyboost_annual_ece_fees(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Annual licensed early childhood education fees (FamilyBoost)"
    documentation = (
        "Annual licensed early childhood service fees incurred by the person "
        "for enrolled children (including optional charges, excluding "
        "donations, under section MH 2 of the Income Tax Act 2007), split "
        "evenly across the four quarters of the tax year. Period-specific."
    )
    reference = ITA + "LMS977049/"
    unit = NZD


class familyboost_quarterly_tax_credit_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    label = "Combined quarterly FamilyBoost tax credit income override (s MH 4)"
    documentation = (
        "Combined quarterly tax credit income for the person and their "
        "relationship partner under section MH 4 of the Income Tax Act 2007. "
        "Sentinel -1 derives 25% of combined annual taxable income (including "
        "a linked partner's taxable income under s MH 4(7)). Period-specific."
    )
    reference = ITA + "LMS977052/"
    unit = NZD


class familyboost_is_nz_resident(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = True
    label = "Resident in New Zealand for FamilyBoost (s MH 3(1)(c))"
    documentation = (
        "Whether the person is resident in New Zealand for FamilyBoost under "
        "section MH 3(1)(c) of the Income Tax Act 2007. Defaults to True."
    )
    reference = ITA + "LMS977049/"


class familyboost_separated_no_partner_at_quarter_end(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Separated with no partner at quarter end (ss MH 3(7), MH 4(8))"
    documentation = (
        "Whether the person is separated from their relationship partner and "
        "has no relationship partner at quarter end, disapplying the couple "
        "claimant bar (s MH 3(7)) and partner income aggregation (s MH 4(8)). "
        "Period-specific."
    )
    reference = ITA + "LMS977049/"


class familyboost_partner_is_claimant(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Relationship partner is the couple's FamilyBoost claimant (s MH 3(6))"
    documentation = (
        "Whether the person's relationship partner is the couple's FamilyBoost "
        "claimant for the period, barring a second credit under s MH 3(6). "
        "Period-specific."
    )
    reference = ITA + "LMS977049/"


class familyboost_tax_credit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "FamilyBoost tax credit"
    documentation = (
        "Annual FamilyBoost tax credit under Subpart MH (ss MH 1-MH 5) of the "
        "Income Tax Act 2007, summed across the four calendar quarters of the "
        "NZ tax year (Apr-Jun, Jul-Sep, Oct-Dec, Jan-Mar). Applies the "
        "25% / $975 quarterly regime from 1 July 2024 to 30 June 2025 and the "
        "40% / $1,560 quarterly regime from 1 July 2025 onwards, using the "
        "statutory lesser-of abatement (s MH 3(3)) with complete-dollar "
        "flooring (s MH 5(2)) and explicit cut-out (s MH 5(3)). Periods "
        "ending before 1 July 2024 return 0."
    )
    reference = (ITA + "LMS977049/", ITA + "LMS977054/")
    unit = NZD

    def formula_2024_04_01(person, period, parameters):
        # Validate explicit inputs consistently across all records.
        annual_fees = calculation_amount(
            _period_only_values(person, "familyboost_annual_ece_fees", period, 0.0)
        )
        raw_q_income = calculation_amount(
            _period_only_values(
                person, "familyboost_quarterly_tax_credit_income", period, -1.0
            )
        )
        with np.errstate(invalid="ignore"):
            if np.any(annual_fees < 0.0):
                raise ValueError("familyboost_annual_ece_fees cannot be negative.")
            income_sentinel = raw_q_income == -1.0
            if np.any(~income_sentinel & (raw_q_income < 0.0)):
                raise ValueError(
                    "familyboost_quarterly_tax_credit_income must be non-negative "
                    "or -1 to derive from taxable_income."
                )

        resident = np.asarray(
            entity_values(person, "familyboost_is_nz_resident", period), dtype=bool
        )
        partner_claimant = np.asarray(
            _period_only_values(
                person, "familyboost_partner_is_claimant", period, False
            ),
            dtype=bool,
        )
        with_partner, active_partner, partner_sum = _linked_partner_context(
            person, period
        )
        with np.errstate(invalid="ignore"):
            has_fees = np.isfinite(annual_fees) & (annual_fees > 0.0)
            entitled = resident & has_fees & ~(active_partner & partner_claimant)

        # Under s MH 3(6), only one partner in a linked couple receives FamilyBoost.
        # If both linked partners incur fees and neither defers, assign to the first
        # adult and aggregate the couple's fees onto that claimant.
        both_entitled = with_partner & entitled & (partner_sum(entitled) > 0)
        if np.any(both_entitled):
            idx = np.arange(person.count, dtype=np.int64)
            is_second = both_entitled & (idx > partner_sum(idx))
            claimant_fees = np.where(
                both_entitled & ~is_second,
                annual_fees + partner_sum(np.where(both_entitled, annual_fees, 0.0)),
                annual_fees,
            )
            entitled = entitled & ~is_second
        else:
            claimant_fees = annual_fees

        if not np.any(entitled):
            return np.zeros(person.count, dtype=np.float64)

        # Require explicit combined quarterly income for an unlinked active partner.
        unlinked_partner = entitled & active_partner & ~with_partner & income_sentinel
        if np.any(unlinked_partner):
            raise ValueError(
                "Partnered FamilyBoost without a linked partner requires an "
                "explicit familyboost_quarterly_tax_credit_income (s MH 4(7))."
            )

        if np.all(~income_sentinel):
            derived_q_income = np.zeros(person.count, dtype=np.float64)
        else:
            own_taxable = _exact_taxable_income_float64(person, period)
            with np.errstate(invalid="ignore"):
                own_clean = np.where(np.isnan(own_taxable), 0.0, own_taxable)
                partner_taxable = np.where(
                    with_partner,
                    partner_sum(own_clean),
                    0.0,
                )
                partner_nan = np.where(
                    with_partner,
                    partner_sum(np.isnan(own_taxable).astype(int)) > 0,
                    False,
                )
                combined_annual = np.where(
                    with_partner,
                    np.where(partner_nan, np.nan, own_taxable + partner_taxable),
                    own_taxable,
                )
                derived_q_income = combined_annual / QUARTERS_PER_YEAR

        q_income = np.where(income_sentinel, derived_q_income, raw_q_income)
        q_fees = claimant_fees / QUARTERS_PER_YEAR

        total_credit = np.zeros(person.count, dtype=np.float64)
        for q_start in _tax_year_quarter_starts(period):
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
            with np.errstate(invalid="ignore"):
                pre_abate = np.minimum(rate * q_fees, max_q)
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

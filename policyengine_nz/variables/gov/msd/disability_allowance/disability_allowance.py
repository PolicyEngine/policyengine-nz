"""Disability Allowance and Child Disability Allowance (Social Security Act 2018, ss 78-88)."""

from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SCH4_PT9 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118455/"
)
SCH5_PT3 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6784830/"
)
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


class disability_allowance_eligible_disability(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Has qualifying ongoing disability for Disability Allowance (s 85)"
    documentation = (
        "Whether the person meets the medical, residency, and continuing-"
        "disability duration criteria for Disability Allowance under section "
        "85 of the Social Security Act 2018 (and Social Security Regulations "
        "2018 regs 50-51)."
    )
    reference = SSA + "DLM6783254.html"


class disability_allowance_weekly_expenses(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly ongoing additional disability expenses (s 85(2)(d))"
    documentation = (
        "Weekly ongoing additional costs arising directly from the person's "
        "disability before Schedule 3 clause 19 health/disability insurance "
        "reductions and other assistance. Period-specific."
    )
    reference = SSA + "DLM6783254.html"
    unit = NZD


class disability_allowance_weekly_insurance_reduction(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = (
        "Weekly insurance reimbursement reduction for disability expenses (Sch 3 cl 19)"
    )
    documentation = (
        "Weekly health or disability insurance payment offsetting the person's "
        "disability expenses under Schedule 3 clause 19. Period-specific."
    )
    reference = SSA + "DLM6783254.html"
    unit = NZD


class disability_allowance_weekly_other_assistance(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly other assistance for disability expenses (s 85(2)(d))"
    documentation = (
        "Weekly assistance received from other agencies or sources towards "
        "ongoing disability expenses under section 85(2)(d). Period-specific."
    )
    reference = SSA + "DLM6783254.html"
    unit = NZD


class disability_allowance_section_87_weekly_reduction(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Weekly section 87 reduction for overlapping disability entitlement"
    documentation = (
        "Discretionary weekly reduction under section 87 where the person "
        "receives ACC, Veteran's Support disablement pension, or an analogous "
        "overseas payment for the same disability. Period-specific."
    )
    reference = SSA + "DLM6783256.html"
    unit = NZD


class disability_allowance_expenses_excluded_s86(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Disability expenses excluded under section 86"
    documentation = (
        "Whether the claimed costs are excluded under section 86 (contracted "
        "residential care or Pae Ora Act funded residential care costs). "
        "Period-specific."
    )
    reference = SSA + "DLM6783255.html"


class disability_allowance_receiving_main_benefit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "Receiving an unmodelled SSA main benefit (Disability Allowance s 85(2)(c)(i))"
    )
    documentation = (
        "Explicit flag for a main benefit under the Social Security Act 2018 "
        "exempting the person from the Schedule 5 Part 3 income test under "
        "section 85(2)(c)(i), in addition to modelled Jobseeker Support, "
        "Sole Parent Support, and Supported Living Payment."
    )
    reference = SSA + "DLM6783254.html"


class disability_allowance_dependent_children(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1
    label = "Dependent children count override for Disability Allowance income limit"
    documentation = (
        "Explicit count of dependent children for Schedule 5 Part 3 clauses "
        "10-14. Sentinel -1 counts linked under-18 non-financially-independent "
        "children in the benefit unit (with a floor of 1 if is_sole_parent is "
        "True)."
    )
    reference = SCH5_PT3


class disability_allowance_weekly_assessable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1.0
    label = "Weekly assessable income override for Disability Allowance (Sch 5 Pt 3)"
    documentation = (
        "Weekly total income (including a partner's income if partnered) "
        "compared strictly against the Schedule 5 Part 3 income limit under "
        "section 85(2)(c)(ii). Sentinel -1 divides annual employment, "
        "self-employment, investment income, and modelled taxable benefits "
        "(including NZ Superannuation) by 52. Required for an unlinked "
        "partnered applicant not receiving a main benefit. Period-specific."
    )
    reference = (SSA + "DLM6783254.html", SCH5_PT3)
    unit = NZD


def _receives_modelled_main_benefit(person, period) -> np.ndarray:
    """Return True for people paid a modelled SSA 2018 main benefit."""
    tbs_vars = person.simulation.tax_benefit_system.variables
    receiving = np.asarray(
        entity_values(person, "disability_allowance_receiving_main_benefit", period),
        dtype=bool,
    ).copy()
    for var_name in (
        "jobseeker_support",
        "sole_parent_support",
        "supported_living_payment",
    ):
        if var_name not in tbs_vars:
            continue
        vals = calculation_amount(entity_values(person, var_name, period))
        with np.errstate(invalid="ignore"):
            receiving |= np.isfinite(vals) & (vals > 0.0)
    return receiving


def _validate_nonneg_weekly(raw: np.ndarray, name: str) -> None:
    with np.errstate(invalid="ignore"):
        if np.any(raw < 0.0):
            raise ValueError(f"{name} must be non-negative.")


class disability_allowance_weekly_income_limit(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Weekly income limit for Disability Allowance (Sch 5 Pt 3)"
    documentation = (
        "Weekly income threshold under Schedule 5 Part 3 clauses 10-14 of the "
        "Social Security Act 2018 (strict `<` test under s 85(2)(c)(ii)). "
        "Rates start on 1 April 2026; earlier periods return 0."
    )
    reference = SCH5_PT3
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        lim = parameters(
            period
        ).gov.msd.disability_allowance.payment_rates.income_limits
        age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
        sole_parent = np.asarray(
            entity_values(person, "is_sole_parent", period), dtype=bool
        )
        has_partner = np.asarray(
            entity_values(person, "has_partner", period), dtype=bool
        )
        partnered = has_partner & ~sole_parent

        raw_children = np.asarray(
            entity_values(person, "disability_allowance_dependent_children", period),
            dtype=np.int64,
        )
        if np.any(raw_children < -1):
            raise ValueError(
                "disability_allowance_dependent_children must be non-negative or -1."
            )
        unit = person.benefit_unit
        adult = person.has_role(BenefitUnit.ADULT)
        child_role = person.has_role(BenefitUnit.CHILD)
        fin_indep = np.asarray(
            entity_values(person, "is_financially_independent", period), dtype=bool
        )
        with np.errstate(invalid="ignore"):
            dep_child = child_role & (age < DEPENDENT_CHILD_AGE_LIMIT) & ~fin_indep
        linked_children = np.where(
            adult, unit.sum(dep_child, role=BenefitUnit.CHILD), 0
        )
        derived_children = np.where(
            sole_parent, np.maximum(linked_children, 1), linked_children
        )
        n_children = np.where(raw_children == -1, derived_children, raw_children)

        min_young = float(lim.young_single_minimum_age)
        max_young = float(lim.young_single_maximum_age)
        with np.errstate(invalid="ignore"):
            young_single = (
                ~partnered
                & ~sole_parent
                & (n_children == 0)
                & (age >= min_young)
                & (age <= max_young)
            )
        single_limit = np.where(
            sole_parent | (n_children > 0),
            np.where(
                n_children <= 1,
                float(lim.sole_parent_one_child),
                float(lim.sole_parent_two_or_more_children),
            ),
            np.where(
                young_single,
                float(lim.single_16_or_17_without_children),
                float(lim.single_other_without_children),
            ),
        )
        return np.where(partnered, float(lim.partnered), single_limit)


class disability_allowance(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Disability Allowance"
    documentation = (
        "52 times the weekly Disability Allowance payable under sections "
        "84-88, Schedule 3 clause 19, Schedule 4 Part 9 clause 2, and "
        "Schedule 5 Part 3 of the Social Security Act 2018 (effective from "
        "1 April 2026 under SL 2026/36). Non-taxable under Income Tax Act "
        "2007 section CW 33. Earlier periods return 0."
    )
    reference = (SSA + "DLM6783254.html", SCH4_PT9, SCH5_PT3)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        p = parameters(period).gov.msd.disability_allowance.payment_rates
        expenses = calculation_amount(
            _period_only_values(
                person, "disability_allowance_weekly_expenses", period, 0.0
            )
        )
        insurance = calculation_amount(
            _period_only_values(
                person, "disability_allowance_weekly_insurance_reduction", period, 0.0
            )
        )
        other_assist = calculation_amount(
            _period_only_values(
                person, "disability_allowance_weekly_other_assistance", period, 0.0
            )
        )
        s87_red = calculation_amount(
            _period_only_values(
                person, "disability_allowance_section_87_weekly_reduction", period, 0.0
            )
        )
        _validate_nonneg_weekly(expenses, "disability_allowance_weekly_expenses")
        _validate_nonneg_weekly(
            insurance, "disability_allowance_weekly_insurance_reduction"
        )
        _validate_nonneg_weekly(
            other_assist, "disability_allowance_weekly_other_assistance"
        )
        _validate_nonneg_weekly(
            s87_red, "disability_allowance_section_87_weekly_reduction"
        )

        raw_inc = calculation_amount(
            _period_only_values(
                person, "disability_allowance_weekly_assessable_income", period, -1.0
            )
        )
        with np.errstate(invalid="ignore"):
            inc_sent = raw_inc == -1.0
            if np.any(~inc_sent & (raw_inc < 0.0)):
                raise ValueError(
                    "disability_allowance_weekly_assessable_income must be "
                    "non-negative or -1 to derive from annual income."
                )

        eligible_med = np.asarray(
            entity_values(person, "disability_allowance_eligible_disability", period),
            dtype=bool,
        )
        excluded_s86 = np.asarray(
            _period_only_values(
                person, "disability_allowance_expenses_excluded_s86", period, False
            ),
            dtype=bool,
        )
        active = eligible_med & ~excluded_s86
        if not np.any(active):
            return np.zeros(person.count, dtype=np.float64)

        on_main = _receives_modelled_main_benefit(person, period)
        sole_parent = np.asarray(
            entity_values(person, "is_sole_parent", period), dtype=bool
        )
        has_partner = np.asarray(
            entity_values(person, "has_partner", period), dtype=bool
        )
        partnered = has_partner & ~sole_parent

        unit = person.benefit_unit
        adult = person.has_role(BenefitUnit.ADULT)
        household = person.household.members_entity_id

        def partner_sum(values):
            return unit.sum(values, role=BenefitUnit.ADULT) - values

        with_partner = (
            adult
            & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
            & (unit.sum(partnered, role=BenefitUnit.ADULT) == 2)
            & (partner_sum(household) == household)
        )
        # Main benefit received by a linked partner also satisfies s 85(2)(c)(i)
        # for a partnered applicant under SSA 2018.
        partner_on_main = with_partner & (partner_sum(on_main.astype(int)) > 0)
        income_test_exempt = on_main | partner_on_main

        unlinked_needs_inc = (
            active & ~income_test_exempt & partnered & ~with_partner & inc_sent
        )
        if np.any(unlinked_needs_inc):
            raise ValueError(
                "Partnered Disability Allowance without a linked partner or main "
                "benefit requires an explicit disability_allowance_weekly_assessable_income."
            )

        # Derive combined weekly income (market income + NZ Super; main-benefit
        # recipients are already exempt via s 85(2)(c)(i)).
        emp = calculation_amount(entity_values(person, "employment_income", period))
        se = calculation_amount(entity_values(person, "self_employment_income", period))
        inv = calculation_amount(entity_values(person, "investment_income", period))
        nzs = calculation_amount(entity_values(person, "nz_superannuation", period))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            own_weekly = (
                np.where(np.isnan(emp), np.nan, np.fmax(0.0, emp))
                + np.where(np.isnan(se), np.nan, np.fmax(0.0, se))
                + np.where(np.isnan(inv), np.nan, np.fmax(0.0, inv))
                + np.where(np.isnan(nzs), np.nan, np.fmax(0.0, nzs))
            ) / WEEKS_IN_YEAR
            own_finite = np.isfinite(own_weekly)
            own_clean = np.where(own_finite, own_weekly, 0.0)
            partner_weekly = np.where(with_partner, partner_sum(own_clean), 0.0)
            partner_nonfinite = np.where(
                with_partner, partner_sum((~own_finite).astype(int)) > 0, False
            )
            derived_weekly = np.where(
                with_partner,
                np.where(
                    own_finite & ~partner_nonfinite,
                    own_clean + partner_weekly,
                    np.nan,
                ),
                own_weekly,
            )
            assessed_weekly = np.where(inc_sent, derived_weekly, raw_inc)

        limit = np.asarray(
            entity_values(person, "disability_allowance_weekly_income_limit", period),
            dtype=np.float64,
        )
        with np.errstate(invalid="ignore"):
            income_ok = income_test_exempt | (
                np.isfinite(assessed_weekly) & (assessed_weekly < limit)
            )
            finite_costs = (
                np.isfinite(expenses)
                & np.isfinite(insurance)
                & np.isfinite(other_assist)
                & np.isfinite(s87_red)
            )
            after_insurance = np.fmax(0.0, expenses - insurance)
            unmet = np.fmax(0.0, after_insurance - other_assist)
            max_rate = float(p.rates.disability_allowance_maximum_weekly)
            before_s87 = np.minimum(unmet, max_rate)
            weekly = np.where(
                active & income_ok & finite_costs & (unmet > 0.0),
                np.fmax(0.0, before_s87 - s87_red),
                0.0,
            )
        return weekly * WEEKS_IN_YEAR


class receiving_child_disability_allowance(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving Child Disability Allowance (SSA 2018 ss 78-83)"
    documentation = (
        "Whether the caregiver receives Child Disability Allowance for one "
        "qualifying seriously disabled dependent child under sections 78-83 "
        "of the Social Security Act 2018. For caregivers with multiple "
        "qualifying children, set child_disability_allowance_qualifying_children."
    )
    reference = SSA + "DLM6783242.html"


class child_disability_allowance_qualifying_children(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Number of qualifying children for Child Disability Allowance"
    documentation = (
        "Count of dependent children with serious disabilities for whom the "
        "caregiver qualifies for Child Disability Allowance (sections 78-83, "
        "net of section 83 exclusions). Overrides receiving_child_disability_allowance "
        "when positive. Period-specific."
    )
    reference = (SSA + "DLM6783242.html", SCH4_PT9)


class child_disability_allowance_excluded_s83(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Child Disability Allowance excluded under section 83"
    documentation = (
        "Whether Child Disability Allowance is excluded under section 83 "
        "(e.g. child receives another non-exempt SSA benefit, non-children's "
        "Veteran's Support pension, or ACC weekly compensation). "
        "Period-specific."
    )
    reference = SSA + "DLM6783251.html"


class child_disability_allowance(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Child Disability Allowance"
    documentation = (
        "52 times the weekly Child Disability Allowance ($62.43/wk per "
        "qualifying child from 1 April 2026 under SL 2026/36) payable under "
        "sections 78-83 and Schedule 4 Part 9 clause 1 of the Social Security "
        "Act 2018. Non-income-tested and non-taxable under Income Tax Act "
        "2007 section CW 33. Earlier periods return 0."
    )
    reference = (SSA + "DLM6783242.html", SCH4_PT9)
    unit = NZD

    def formula_2026_04_01(person, period, parameters):
        p = parameters(period).gov.msd.disability_allowance.payment_rates
        raw_count = np.asarray(
            _period_only_values(
                person, "child_disability_allowance_qualifying_children", period, 0
            ),
            dtype=np.int64,
        )
        if np.any(raw_count < 0):
            raise ValueError(
                "child_disability_allowance_qualifying_children must be non-negative."
            )
        flag = np.asarray(
            entity_values(person, "receiving_child_disability_allowance", period),
            dtype=bool,
        )
        excluded = np.asarray(
            _period_only_values(
                person, "child_disability_allowance_excluded_s83", period, False
            ),
            dtype=bool,
        )
        n_qualifying = np.where(
            excluded, 0, np.where(raw_count > 0, raw_count, flag.astype(np.int64))
        )
        rate = float(p.rates.child_disability_allowance_weekly)
        return n_qualifying.astype(np.float64) * rate * WEEKS_IN_YEAR

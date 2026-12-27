"""Winter Energy Payment calculation (Social Security Act 2018, ss 70-75, 220, Sch 4 Pt 8)."""

from datetime import date

from policyengine_core.periods import Instant
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
    has_young_parent_payment,
    independent_from_16,
)
from policyengine_nz.working_for_families import entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SCH4_PT8 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118454/"
)
SECTION_74 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS4446/"
)
DEPENDENT_CHILD_AGE_LIMIT = 18
DAYS_PER_WEEK = 7.0


def _winter_instant(period):
    """Return the winter-start Instant corresponding to a NZ tax year period.

    Bare year ``N`` (starting 1 January ``N``) represents NZ tax year
    ``(N-1)-N`` ending 31 March ``N``, whose winter period falls in calendar
    year ``N - 1``. An April-anchored tax year ``year:Y-04`` (starting 1 April
    ``Y``) has its winter period in calendar year ``Y``. The initial 2018
    transitional winter began on 1 July 2018; subsequent winters begin on
    1 May.
    """
    start = period.start
    winter_year = start.year - 1 if start.month < 4 else start.year
    if winter_year == 2018:
        return Instant((2018, 7, 1))
    return Instant((winter_year, 5, 1))


def _wep_params(parameters, period):
    """Read Winter Energy Payment parameters at the period's winter instant."""
    return parameters(_winter_instant(period)).gov.msd.winter_energy.payment_rates


def _positive_divisor(value, name):
    divisor = float(value)
    if not np.isfinite(divisor) or divisor <= 0.0:
        raise ValueError(
            f"Winter Energy Payment parameter {name} must be finite and positive, "
            f"got {divisor!r}."
        )
    return divisor


def _ceil_to_cent(amounts, divisor):
    """Round ``amounts / divisor`` up to the nearest cent (SSA s 74(3)).

    Recovers exact cents from Core's float32 storage via ``calculation_amount``
    before dividing in float64 so cents-valued reforms (such as ``$440.22 / 22``
    = ``$20.01``) do not suffer spurious one-cent round-ups from float32 noise.
    """
    recovered = np.asarray(calculation_amount(amounts), dtype=np.float64)
    quotient = recovered / divisor
    scaled = quotient * 100.0
    ceiled = np.ceil(scaled - 1e-11) / 100.0
    return np.where(np.isfinite(recovered), np.maximum(0.0, ceiled), np.nan)


class WinterEnergyQualifyingBenefitStatus(Enum):
    AUTOMATIC = "Inferred from modelled qualifying benefits"
    PAYABLE = "Receiving a payable qualifying benefit"
    NOT_PAYABLE = "Not receiving a payable qualifying benefit"


class WinterEnergyDependentChildStatus(Enum):
    AUTOMATIC = (
        "Inferred from non-independent benefit unit children under 18 in the "
        "same household, is_sole_parent or a Young Parent Payment above $0"
    )
    HAS_CHILDREN = "Has one or more dependent children"
    NO_CHILDREN = "Has no dependent children"


class winter_energy_payment_receiving_other_qualifying_benefit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving another qualifying benefit for Winter Energy Payment"
    documentation = (
        "Whether the person receives a payable qualifying main benefit not yet "
        "individually modelled in policyengine-nz (such as "
        "an emergency benefit) under section 71 and "
        "section 72(1). Until 1 April 2026 that includes the Youth Payment and "
        "Young Parent Payment, unless their amount is entered for a period from "
        "1 April 2022. From 1 April 2026 the model calculates both."
    )
    reference = (SSA + "DLM6783232.html", SSA + "DLM6783233.html")


class winter_energy_payment_qualifying_benefit_status(Variable):
    value_type = Enum
    possible_values = WinterEnergyQualifyingBenefitStatus
    default_value = WinterEnergyQualifyingBenefitStatus.AUTOMATIC
    entity = Person
    definition_period = YEAR
    label = "Qualifying benefit status for Winter Energy Payment"
    documentation = (
        "Whether the person receives a qualifying benefit that is payable "
        "(section 72(1)). From 1 April 2022, AUTOMATIC checks for a positive "
        "amount of nz_superannuation, jobseeker_support, sole_parent_support, "
        "supported_living_payment, youth_payment or young_parent_payment. For "
        "earlier periods it checks "
        "receiving_nz_super, receiving_jobseeker_support, "
        "receiving_sole_parent_support or receiving_supported_living_payment. "
        "Supported Living Payment rates start on 1 April 2026, so from 1 April "
        "2022 until then its flag counts too, unless anyone in the run has an "
        "entered amount: enter amounts for all recipients or for none. "
        "In all periods it also checks receiving_veterans_pension and "
        "winter_energy_payment_receiving_other_qualifying_benefit."
    )
    reference = (SSA + "DLM6783232.html", SSA + "DLM6783233.html")


class winter_energy_payment_dependent_child_status(Variable):
    value_type = Enum
    possible_values = WinterEnergyDependentChildStatus
    default_value = WinterEnergyDependentChildStatus.AUTOMATIC
    entity = Person
    definition_period = YEAR
    label = "Dependent child status for Winter Energy Payment"
    documentation = (
        "Whether the person has one or more dependent children for Schedule 4 "
        "Part 8 clause 1(b). AUTOMATIC treats an adult in a benefit unit with "
        "a child-role member aged under 18 in the same household, and anyone with "
        "is_sole_parent=True or a Young Parent Payment above $0, as having "
        "dependent children. It leaves out a "
        "member of 16 or 17 who is financially independent, as entered or by "
        "their own youth payment."
    )
    reference = SCH4_PT8


class benefit_unit_is_explicit(Variable):
    value_type = bool
    entity = Person
    definition_period = ETERNITY
    default_value = True
    label = "Person's benefit unit was explicitly specified"
    documentation = (
        "Whether benefit_units was explicitly supplied by the caller or "
        "dataset (True) rather than auto-generated by Core when omitted from "
        "a situation dict (False)."
    )


class winter_energy_payment_opted_out(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Valid election not to receive Winter Energy Payment (s 73)"
    documentation = (
        "Whether the person has a valid election in force under section 73 not "
        "to receive the Winter Energy Payment. For a linked couple in a "
        "two-adult benefit unit, section 73(2) requires both partners to elect "
        "out to cancel the relationship-rate payment (even if one partner is "
        "individually disqualified)."
    )
    reference = SSA + "DLM6783235.html"


class winter_energy_payment_partner_determined_entitled(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner determined entitled to Winter Energy Payment (s 72(2)(a))"
    documentation = (
        "Whether MSD has determined that the person's spouse or partner is the "
        "one entitled to the Winter Energy Payment under section 72(2)(a). When "
        "both partners in a linked two-adult partnered benefit unit otherwise "
        "qualify and neither sets this flag, the model assigns entitlement to "
        "the qualifying partner with more payable winter days (breaking ties "
        "to the first adult) so the couple receives one partnered payment "
        "rather than two. Under section 73(2), an opt-out takes effect for a "
        "linked couple only when both partners elect out. If a linked partner "
        "is disqualified, individually opted out, or has fewer payable winter "
        "days (for example, absent > 28 days under section 220), this flag does "
        "not suppress the partner with more payable winter days."
    )
    reference = SSA + "DLM6783233.html"


class winter_energy_payment_hospital_terminated(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "Winter Energy Payment terminated after long-term hospital review (s 72(2)(b))"
    )
    documentation = (
        "Whether the person's qualifying benefit has been reduced to the "
        "long-term hospital rate and MSD has terminated the Winter Energy "
        "Payment after review under sections 72(2)(b) and 75."
    )
    reference = (SSA + "DLM6783233.html", SSA + "DLM6783237.html")


class winter_energy_payment_rcdss_qualifying(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Qualifying person under Residential Care and Disability Support Services Act (s 72(2)(c))"
    documentation = (
        "Whether the person (aged 65 or over) is a qualifying person receiving "
        "funded long-term residential care under the Residential Care and "
        "Disability Support Services Act 2018 (section 72(2)(c))."
    )
    reference = SSA + "DLM6783233.html"


class winter_energy_payment_rcdss_50_plus_single(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Single person aged 50-64 in funded residential care (s 72(2)(ca))"
    documentation = (
        "Whether the person (aged 50 to 64) is a single person receiving funded "
        "long-term residential care under the Residential Care and Disability "
        "Support Services Act 2018 (section 72(2)(ca))."
    )
    reference = SSA + "DLM6783233.html"


class winter_energy_payment_ltr_care_contribution_below_max(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Income-based long-term residential care contribution below maximum (s 72(2)(c)-(ca))"
    documentation = (
        "Whether the person pays an income-based contribution toward long-term "
        "residential care that is less than the maximum contribution."
    )
    reference = SSA + "DLM6783233.html"


class winter_energy_payment_disability_care_partly_funded(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "Partly funded disability or chronic-condition residential care (s 72(2)(d))"
    )
    documentation = (
        "Whether the person resides in partly funded disability or chronic "
        "health condition residential care (section 72(2)(d))."
    )
    reference = SSA + "DLM6783233.html"


class winter_energy_payment_care_contribution_redirected(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Residential care cost contribution redirected from benefit (s 72(2)(d))"
    documentation = (
        "Whether the person's contribution toward residential care costs is "
        "redirected from their benefit (section 72(2)(d))."
    )
    reference = SSA + "DLM6783233.html"


class winter_energy_payment_absent_days(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Days absent from New Zealand during the winter period (s 220)"
    documentation = (
        "Non-negative number of qualifying days absent from New Zealand during "
        "the winter period while section 72 eligibility continues. Under "
        "section 220(2), up to 28 qualifying absent days remain payable; "
        "qualifying absent days exceeding 28 reduce payable winter days "
        "proportionally across the winter period (154 days in a 22-week "
        "winter). When winter_energy_payment_absence_disqualifies_s72 is True, "
        "every day entered in winter_energy_payment_absent_days is unpaid "
        "without the 28-day allowance. For mixed trips in the same winter, "
        "record qualifying absent days here and disqualifying absent days "
        "separately in winter_energy_payment_disqualifying_absent_days (do not "
        "double-count disqualifying days in both fields). Negative values raise "
        "ValueError."
    )
    reference = SSA + "DLM6783556.html"


class winter_energy_payment_absence_disqualifies_s72(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Absence from New Zealand breaks section 72 eligibility (s 220(2))"
    documentation = (
        "Whether days recorded in winter_energy_payment_absent_days broke "
        "section 72 eligibility (s 220(2)(b)), making those absent days "
        "unpayable without the 28-day allowance while leaving remaining winter "
        "days in New Zealand payable. For mixed trips in the same winter, use "
        "winter_energy_payment_disqualifying_absent_days alongside "
        "winter_energy_payment_absent_days."
    )
    reference = SSA + "DLM6783556.html"


class winter_energy_payment_disqualifying_absent_days(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Disqualifying days absent from New Zealand during winter (s 220(2)(b))"
    documentation = (
        "Number of days absent from New Zealand during the winter period on "
        "which the person ceased to be eligible under section 72 (s 220(2)(b)). "
        "Every disqualifying absent day reduces payable winter days without "
        "the 28-day allowance, independently of qualifying absent days in "
        "winter_energy_payment_absent_days. Negative values raise ValueError."
    )
    reference = SSA + "DLM6783556.html"


class winter_energy_payment_has_dependent_children(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Has dependent children for Winter Energy Payment"
    documentation = (
        "Whether the person has one or more dependent children for Schedule 4 "
        "Part 8. A person with a Young Parent Payment above $0 has one. Set "
        "winter_energy_payment_dependent_child_status to override."
    )
    reference = SCH4_PT8

    def formula(person, period, parameters):
        age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
        fin_indep = np.asarray(independent_from_16(person, period), dtype=bool)
        adult = person.has_role(BenefitUnit.ADULT)
        child_role = person.has_role(BenefitUnit.CHILD)
        with np.errstate(invalid="ignore"):
            dep_child = child_role & (age < DEPENDENT_CHILD_AGE_LIMIT) & ~fin_indep
        # Require at least one dependent child to belong to BOTH the same
        # benefit unit AND the same household as the adult (never satisfied by
        # one child in the benefit unit elsewhere and a different child in the
        # household).
        bu_ids = person.benefit_unit.members_entity_id
        hh_ids = person.household.members_entity_id
        dep_pairs = set(zip(bu_ids[dep_child].tolist(), hh_ids[dep_child].tolist()))
        has_same_bu_hh_dep_child = np.array(
            [(b, h) in dep_pairs for b, h in zip(bu_ids.tolist(), hh_ids.tolist())],
            dtype=bool,
        )
        sole_parent = np.asarray(
            entity_values(person, "is_sole_parent", period), dtype=bool
        )
        # Section 56 grants a Young Parent Payment only to somebody with a
        # dependent child, whether or not the child is in the run.
        young_parent = has_young_parent_payment(person, period)
        auto = (adult & has_same_bu_hh_dep_child) | sole_parent | young_parent
        status = entity_values(
            person, "winter_energy_payment_dependent_child_status", period
        )
        return where(
            status == WinterEnergyDependentChildStatus.AUTOMATIC,
            auto,
            status == WinterEnergyDependentChildStatus.HAS_CHILDREN,
        )


class winter_energy_payment_residential_care_disqualified(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "Disqualified from Winter Energy Payment by residential care (s 72(2)(c)-(d))"
    )
    documentation = (
        "Whether the person is disqualified from Winter Energy Payment under "
        "section 72(2)(c), (ca), or (d) due to funded long-term residential care."
    )
    reference = SSA + "DLM6783233.html"

    def formula(person, period, parameters):
        p = _wep_params(parameters, period).residential_care
        age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
        rcdss_qual = np.asarray(
            entity_values(person, "winter_energy_payment_rcdss_qualifying", period),
            dtype=bool,
        )
        rcdss_50_64 = np.asarray(
            entity_values(person, "winter_energy_payment_rcdss_50_plus_single", period),
            dtype=bool,
        )
        below_max = np.asarray(
            entity_values(
                person,
                "winter_energy_payment_ltr_care_contribution_below_max",
                period,
            ),
            dtype=bool,
        )
        disability_care = np.asarray(
            entity_values(
                person,
                "winter_energy_payment_disability_care_partly_funded",
                period,
            ),
            dtype=bool,
        )
        redirected = np.asarray(
            entity_values(
                person,
                "winter_energy_payment_care_contribution_redirected",
                period,
            ),
            dtype=bool,
        )
        with np.errstate(invalid="ignore"):
            aged_65_plus = age >= float(p.older_age_threshold)
            aged_50_64 = (age >= float(p.middle_age_minimum)) & (
                age <= float(p.middle_age_maximum)
            )
        return (
            (aged_65_plus & rcdss_qual & below_max)
            | (aged_50_64 & rcdss_50_64 & below_max)
            | (disability_care & redirected)
        )


def _linked_couple_context(person, period):
    """Return ``(with_partner, effective_partnered, partner_sum)`` for a person.

    Links two adults in the same two-adult benefit unit whenever at least one
    has ``has_partner=True`` (covering couples living together or apart under
    MSD's single couple-payment rule). Multi-household simulations with
    unrelated partnered individuals should assign each couple its own
    ``benefit_units`` entry.
    """
    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    has_partner = np.asarray(entity_values(person, "has_partner", period), dtype=bool)

    def partner_sum(values):
        return unit.sum(values, role=BenefitUnit.ADULT) - values

    household = person.household.members_entity_id
    explicit_bu = np.asarray(
        entity_values(person, "benefit_unit_is_explicit", period),
        dtype=bool,
    )
    same_hh = partner_sum(household) == household
    two_adult_unit = (
        adult & (unit.sum(adult, role=BenefitUnit.ADULT) == 2) & (same_hh | explicit_bu)
    )
    any_partnered = unit.sum(has_partner, role=BenefitUnit.ADULT) >= 1
    with_partner = two_adult_unit & any_partnered
    effective_partnered = has_partner | with_partner
    return with_partner, effective_partnered, partner_sum


def _payable_winter_days(person, period, parameters):
    """Compute payable winter days per person after applying s 220 absence rules."""
    p = _wep_params(parameters, period)
    winter_weeks = _positive_divisor(p.winter_period_weeks, "winter_period_weeks")
    winter_days = winter_weeks * DAYS_PER_WEEK
    limit = float(p.absence_payable_days_limit)
    absent_days = np.asarray(
        entity_values(person, "winter_energy_payment_absent_days", period),
        dtype=np.float64,
    )
    disq_absent_days = np.asarray(
        entity_values(
            person, "winter_energy_payment_disqualifying_absent_days", period
        ),
        dtype=np.float64,
    )
    with np.errstate(invalid="ignore"):
        if np.any(absent_days < 0.0):
            raise ValueError("winter_energy_payment_absent_days cannot be negative.")
        if np.any(disq_absent_days < 0.0):
            raise ValueError(
                "winter_energy_payment_disqualifying_absent_days cannot be negative."
            )
    absence_disq = np.asarray(
        entity_values(person, "winter_energy_payment_absence_disqualifies_s72", period),
        dtype=bool,
    )
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(absent_days) & np.isfinite(disq_absent_days)
        # Qualifying absent days get up to `limit` (28) payable days;
        # disqualifying absent days (s 220(2)(b)) are all unpaid, while
        # remaining winter days in NZ stay payable.
        unpaid_qualifying = np.where(
            absence_disq,
            absent_days,
            np.maximum(0.0, absent_days - limit),
        )
        unpaid_absent = unpaid_qualifying + disq_absent_days
        days = np.where(
            valid,
            np.maximum(0.0, winter_days - unpaid_absent),
            0.0,
        )
    return days, winter_days


def _receives_pension(person, period):
    """Check whether the payee receives NZ Super or a veteran pension."""
    if period.start >= Instant((2022, 4, 1)):
        with np.errstate(invalid="ignore"):
            nzs = entity_values(person, "nz_superannuation", period) > 0
    else:
        nzs = entity_values(person, "receiving_nz_super", period)
    veterans = np.asarray(
        entity_values(person, "receiving_veterans_pension", period), dtype=bool
    )
    return nzs | veterans


def _qualifying_benefit_payable(person, period, use_modelled_amounts):
    """Determine whether each person receives a payable qualifying benefit."""
    pension = _receives_pension(person, period)
    other = np.asarray(
        entity_values(
            person, "winter_energy_payment_receiving_other_qualifying_benefit", period
        ),
        dtype=bool,
    )
    if use_modelled_amounts:
        js = np.asarray(
            entity_values(person, "jobseeker_support", period), dtype=np.float64
        )
        sps = np.asarray(
            entity_values(person, "sole_parent_support", period), dtype=np.float64
        )
        yp = np.asarray(
            entity_values(person, "youth_payment", period), dtype=np.float64
        )
        ypp = np.asarray(
            entity_values(person, "young_parent_payment", period), dtype=np.float64
        )
        if period.start.date >= date(2026, 4, 1):
            slp = np.asarray(
                entity_values(person, "supported_living_payment", period),
                dtype=np.float64,
            )
            with np.errstate(invalid="ignore"):
                slp_qual = slp > 0.0
        else:
            slp_direct = np.asarray(
                entity_values(person, "supported_living_payment", period),
                dtype=np.float64,
            )
            if has_explicit_input(person, "supported_living_payment", period):
                with np.errstate(invalid="ignore"):
                    slp_qual = slp_direct > 0.0
            else:
                slp_flag = np.asarray(
                    entity_values(person, "receiving_supported_living_payment", period),
                    dtype=bool,
                )
                with np.errstate(invalid="ignore"):
                    slp_qual = (slp_direct > 0.0) | slp_flag
        with np.errstate(invalid="ignore"):
            auto = (
                (js > 0.0)
                | (sps > 0.0)
                | slp_qual
                | (yp > 0.0)
                | (ypp > 0.0)
                | pension
                | other
            )
    else:
        js_flag = np.asarray(
            entity_values(person, "receiving_jobseeker_support", period), dtype=bool
        )
        sps_flag = np.asarray(
            entity_values(person, "receiving_sole_parent_support", period), dtype=bool
        )
        slp_flag = np.asarray(
            entity_values(person, "receiving_supported_living_payment", period),
            dtype=bool,
        )
        auto = js_flag | sps_flag | slp_flag | pension | other

    status = entity_values(
        person, "winter_energy_payment_qualifying_benefit_status", period
    )
    return where(
        status == WinterEnergyQualifyingBenefitStatus.AUTOMATIC,
        auto,
        status == WinterEnergyQualifyingBenefitStatus.PAYABLE,
    )


def _compute_entitled(person, period, parameters, use_modelled_amounts):
    qualifying = _qualifying_benefit_payable(person, period, use_modelled_amounts)
    partner_entitled = np.asarray(
        entity_values(
            person, "winter_energy_payment_partner_determined_entitled", period
        ),
        dtype=bool,
    )
    hospital_terminated = np.asarray(
        entity_values(person, "winter_energy_payment_hospital_terminated", period),
        dtype=bool,
    )
    care_disqualified = np.asarray(
        entity_values(
            person, "winter_energy_payment_residential_care_disqualified", period
        ),
        dtype=bool,
    )
    opted_out = np.asarray(
        entity_values(person, "winter_energy_payment_opted_out", period), dtype=bool
    )
    with_partner, _, partner_sum = _linked_couple_context(person, period)

    # Under section 73(2), opting out of a relationship-rate payment requires
    # both partners to elect out whenever the person is in a linked couple
    # (even if the other partner is individually disqualified). For an unlinked
    # person, their own opt-out applies directly.
    base_eligible = qualifying & ~hospital_terminated & ~care_disqualified
    effective_opt_out = np.where(
        with_partner,
        opted_out & (partner_sum(opted_out) > 0),
        opted_out,
    )
    eligible_after_opt_out = base_eligible & ~effective_opt_out

    payable_days, _ = _payable_winter_days(person, period, parameters)
    has_payable_days = payable_days > 0.0
    partner_eligible_payable_days = np.where(
        with_partner,
        partner_sum(np.where(eligible_after_opt_out, payable_days, 0.0)),
        0.0,
    )

    # Do not let a stale partner_determined_entitled flag suppress an eligible
    # partner when the linked partner is disqualified, opted out, or has fewer
    # payable winter days (e.g. absent > 28 days under s 220, where MSD
    # transfers payment to the partner in NZ from day 29).
    partner_can_take = (
        with_partner
        & (partner_sum(eligible_after_opt_out & has_payable_days) > 0)
        & (partner_eligible_payable_days >= payable_days)
    )
    effective_partner_determined = np.where(
        with_partner,
        partner_entitled & partner_can_take,
        partner_entitled,
    )
    individual_entitled = eligible_after_opt_out & ~effective_partner_determined

    # Under section 72(2)(a), only one partner in a relationship is entitled.
    # If both linked partners are still entitled, assign payment to the partner
    # with more payable winter days (preserving full couple coverage during
    # partial or full-winter absences), breaking ties by selecting the first
    # adult in the unit.
    both_entitled = (
        with_partner & individual_entitled & (partner_sum(individual_entitled) > 0)
    )
    if np.any(both_entitled):
        partner_days = partner_sum(payable_days)
        defer_due_to_absence = both_entitled & (payable_days < partner_days)
        still_both = (
            both_entitled
            & ~defer_due_to_absence
            & (partner_sum(both_entitled & ~defer_due_to_absence) > 0)
        )
        idx = np.arange(person.count, dtype=np.int64)
        is_second_partner = still_both & (idx > partner_sum(idx))
        individual_entitled = (
            individual_entitled & ~defer_due_to_absence & ~is_second_partner
        )

    return individual_entitled


class entitled_to_winter_energy_payment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Entitled to Winter Energy Payment (s 72)"
    documentation = (
        "Whether the person meets section 72 entitlement for Winter Energy "
        "Payment (receives a payable qualifying benefit and is not disqualified "
        "under sections 72(2), 73, or 75). In a linked two-adult partnered "
        "benefit unit where both qualify, only one partner is entitled under "
        "section 72(2)(a)."
    )
    reference = (SSA + "DLM6783233.html", SSA + "DLM6783235.html")

    def formula(person, period, parameters):
        return _compute_entitled(person, period, parameters, use_modelled_amounts=False)

    def formula_2022_04_01(person, period, parameters):
        return _compute_entitled(person, period, parameters, use_modelled_amounts=True)


class winter_energy_payment_payable(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Winter Energy Payment is payable (ss 72, 74, 220)"
    documentation = (
        "Whether any Winter Energy Payment is payable during the winter period "
        "after applying the section 220 temporary absence rule."
    )
    reference = (SSA + "DLM6783233.html", SSA + "DLM6783556.html")

    def formula(person, period, parameters):
        entitled = np.asarray(
            entity_values(person, "entitled_to_winter_energy_payment", period),
            dtype=bool,
        )
        payable_days, _ = _payable_winter_days(person, period, parameters)
        return entitled & (payable_days > 0.0)


class winter_energy_payment_rate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Applicable Winter Energy Payment winter-period rate"
    documentation = (
        "Statutory Winter Energy Payment amount per winter period under "
        "Schedule 4 Part 8 ($450 single without dependent children; $700 couple "
        "or with dependent children; $265.91/$413.64 in the 2018 13-week "
        "winter; temporarily $900/$1,400 in the 2020 winter), resolved for the "
        "winter falling inside the requested NZ tax year."
    )
    reference = SCH4_PT8
    unit = NZD

    def formula(person, period, parameters):
        p = _wep_params(parameters, period).rates
        _, effective_partnered, _ = _linked_couple_context(person, period)
        has_children = np.asarray(
            entity_values(
                person, "winter_energy_payment_has_dependent_children", period
            ),
            dtype=bool,
        )
        single_no_children = ~effective_partnered & ~has_children
        return where(
            single_no_children,
            float(p.single_no_dependent_children),
            float(p.couple_or_with_dependent_children),
        )


class winter_energy_payment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Winter Energy Payment"
    documentation = (
        "Annual tax-free Winter Energy Payment payable for the winter period "
        "(1 May to 1 October, 22 weeks from 2019; 1 July to 1 October, 13 weeks "
        "in 2018) under sections 70-75, 220, and Schedule 4 Part 8 of the "
        "Social Security Act 2018. Exempt from income tax under section "
        "CW 33(1)(a) of the Income Tax Act 2007 and excluded from family scheme "
        "income. From winter 2019, section 74 rounds each of 11 fortnightly "
        "instalments for NZ Super and veteran pension recipients or 22 weekly "
        "instalments for other recipients up to the nearest cent. The sum (the "
        "Schedule 4 rate in 2018) is prorated by "
        "payable winter days under section 220 (absences over 28 days reduce "
        "payable days beyond day 28). For a linked couple, the full partnered "
        "amount is assigned to the single entitled partner under section "
        "72(2)(a) (note MSD operationally splits partnered main-benefit "
        "payments 50/50). Both bare year N (TY (N-1)-N) and April-anchored "
        "year:(N-1)-04 resolve the same winter period."
    )
    reference = (
        SSA + "DLM6783231.html",
        SSA + "DLM6783233.html",
        SECTION_74,
        SCH4_PT8,
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1513426.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        entitled = np.asarray(
            entity_values(person, "entitled_to_winter_energy_payment", period),
            dtype=bool,
        )
        if _winter_instant(period) < Instant((2019, 5, 1)):
            total = calculation_amount(
                entity_values(person, "winter_energy_payment_rate", period)
            )
        else:
            p = _wep_params(parameters, period)
            weekly = calculation_amount(
                entity_values(person, "winter_energy_payment_weekly_instalment", period)
            )
            fortnightly = calculation_amount(
                entity_values(
                    person, "winter_energy_payment_fortnightly_instalment", period
                )
            )
            total = np.where(
                _receives_pension(person, period),
                fortnightly * p.winter_period_fortnights,
                weekly * p.winter_period_weeks,
            )
        payable_days, winter_days = _payable_winter_days(person, period, parameters)
        with np.errstate(invalid="ignore"):
            share = np.where(
                entitled & (payable_days > 0.0), payable_days / winter_days, 0.0
            )
            amount = np.round(total * share, 2)
        return amount


class winter_energy_payment_weekly_instalment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Winter Energy Payment weekly instalment (s 74(1)(a) & (3))"
    documentation = (
        "Statutory weekly Winter Energy Payment instalment (paid for qualifying "
        "main benefits under section 74(1)(a)): the full winter-period rate "
        "divided by winter_period_weeks, rounded up to the nearest cent under "
        "section 74(3) ($20.46 single without children; $31.82 couple or with "
        "dependent children; $0 when not payable)."
    )
    reference = SECTION_74
    unit = NZD

    def formula(person, period, parameters):
        payable = np.asarray(
            entity_values(person, "winter_energy_payment_payable", period), dtype=bool
        )
        rate = entity_values(person, "winter_energy_payment_rate", period)
        weeks = _positive_divisor(
            _wep_params(parameters, period).winter_period_weeks,
            "winter_period_weeks",
        )
        return where(payable, _ceil_to_cent(rate, weeks), 0.0)


class winter_energy_payment_fortnightly_instalment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Winter Energy Payment fortnightly instalment (s 74(1)(b) & (3))"
    documentation = (
        "Statutory fortnightly Winter Energy Payment instalment (paid for NZ "
        "Superannuation and Veteran's Pension under section 74(1)(b)): the full "
        "winter-period rate divided by winter_period_fortnights, rounded up to "
        "the nearest cent under section 74(3) ($40.91 single without children; "
        "$63.64 couple or with dependent children; $0 when not payable)."
    )
    reference = SECTION_74
    unit = NZD

    def formula(person, period, parameters):
        payable = np.asarray(
            entity_values(person, "winter_energy_payment_payable", period), dtype=bool
        )
        rate = entity_values(person, "winter_energy_payment_rate", period)
        fortnights = _positive_divisor(
            _wep_params(parameters, period).winter_period_fortnights,
            "winter_period_fortnights",
        )
        return where(payable, _ceil_to_cent(rate, fortnights), 0.0)

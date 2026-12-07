"""Winter Energy Payment calculation (Social Security Act 2018, ss 70-75, 220, Sch 4 Pt 8)."""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.working_for_families import entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
SCH4_PT8 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118454/"
)
DEPENDENT_CHILD_AGE_LIMIT = 18


def _ceil_to_cent(values):
    """Round positive currency amounts up to the nearest cent (SSA s 74(3)).

    Computes ``ceil(values * 100) / 100`` in float64 with a small tolerance
    (``1e-11``) so exact cent multiples (e.g. ``700 / 20 = 35.00``) do not
    round up by an extra cent due to binary floating-point representation.
    """
    arr = np.asarray(values, dtype=np.float64)
    scaled = arr * 100.0
    ceiled = np.ceil(scaled - 1e-11) / 100.0
    return np.where(np.isfinite(arr), np.maximum(0.0, ceiled), np.nan)


class WinterEnergyQualifyingBenefitStatus(Enum):
    AUTOMATIC = "Inferred from modelled qualifying benefits"
    PAYABLE = "Receiving a payable qualifying benefit"
    NOT_PAYABLE = "Not receiving a payable qualifying benefit"


class WinterEnergyDependentChildStatus(Enum):
    AUTOMATIC = "Inferred from benefit unit children under 18 or is_sole_parent"
    HAS_CHILDREN = "Has one or more dependent children"
    NO_CHILDREN = "Has no dependent children"


class winter_energy_payment_receiving_other_qualifying_benefit(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving another qualifying benefit for Winter Energy Payment"
    documentation = (
        "Whether the person receives a payable qualifying main benefit not yet "
        "individually modelled in policyengine-nz (such as Sole Parent Support, "
        "Supported Living Payment, Youth Payment, Young Parent Payment, or "
        "Emergency Benefit) under section 71 and section 72(1)."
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
        "(section 72(1)). AUTOMATIC checks modelled nz_superannuation > 0, "
        "jobseeker_support > 0 (from 1 April 2022; earlier periods check the "
        "receiving_nz_super and receiving_jobseeker_support flags), "
        "receiving_veterans_pension, and "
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
        "a child-role member aged under 18, or anyone with is_sole_parent=True, "
        "as having dependent children."
    )
    reference = SCH4_PT8


class winter_energy_payment_opted_out(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Valid election not to receive Winter Energy Payment (s 73)"
    documentation = (
        "Whether the person has a valid election in force under section 73 not "
        "to receive the Winter Energy Payment."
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
        "left False for both partners in a linked two-adult partnered benefit "
        "unit where both otherwise qualify, the model automatically assigns the "
        "payment to the first qualifying adult so the couple receives one "
        "$700 payment rather than two."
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
        "Number of days absent from New Zealand during the winter period. "
        "Under section 220(2), Winter Energy Payment remains payable for "
        "absences of up to 28 days (provided section 72 eligibility continues); "
        "an absence exceeding 28 days makes it not payable."
    )
    reference = SSA + "DLM6783556.html"


class winter_energy_payment_absence_disqualifies_s72(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Absence from New Zealand breaks section 72 eligibility (s 220(2))"
    documentation = (
        "Whether an absence from New Zealand during the winter period affects "
        "section 72 eligibility, disqualifying payment under section 220(2) "
        "even if the absence is 28 days or less."
    )
    reference = SSA + "DLM6783556.html"


class winter_energy_payment_has_dependent_children(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Has dependent children for Winter Energy Payment"
    documentation = (
        "Whether the person has one or more dependent children for Schedule 4 "
        "Part 8. Set winter_energy_payment_dependent_child_status to override."
    )
    reference = SCH4_PT8

    def formula(person, period, parameters):
        age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
        with np.errstate(invalid="ignore"):
            unit_has_child = (
                person.benefit_unit.sum(
                    age < DEPENDENT_CHILD_AGE_LIMIT, role=BenefitUnit.CHILD
                )
                > 0
            )
        adult = person.has_role(BenefitUnit.ADULT)
        sole_parent = np.asarray(
            entity_values(person, "is_sole_parent", period), dtype=bool
        )
        auto = (adult & unit_has_child) | sole_parent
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
        p = parameters(period).gov.msd.winter_energy.payment_rates.residential_care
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


def _qualifying_benefit_payable(person, period, use_modelled_amounts):
    """Determine whether each person receives a payable qualifying benefit."""
    veterans = np.asarray(
        entity_values(person, "receiving_veterans_pension", period), dtype=bool
    )
    other = np.asarray(
        entity_values(
            person, "winter_energy_payment_receiving_other_qualifying_benefit", period
        ),
        dtype=bool,
    )
    if use_modelled_amounts:
        nzs = np.asarray(
            entity_values(person, "nz_superannuation", period), dtype=np.float64
        )
        js = np.asarray(
            entity_values(person, "jobseeker_support", period), dtype=np.float64
        )
        with np.errstate(invalid="ignore"):
            auto = (nzs > 0.0) | (js > 0.0) | veterans | other
    else:
        nzs_flag = np.asarray(
            entity_values(person, "receiving_nz_super", period), dtype=bool
        )
        js_flag = np.asarray(
            entity_values(person, "receiving_jobseeker_support", period), dtype=bool
        )
        auto = nzs_flag | js_flag | veterans | other

    status = entity_values(
        person, "winter_energy_payment_qualifying_benefit_status", period
    )
    return where(
        status == WinterEnergyQualifyingBenefitStatus.AUTOMATIC,
        auto,
        status == WinterEnergyQualifyingBenefitStatus.PAYABLE,
    )


def _compute_entitled(person, period, use_modelled_amounts):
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
    individual_entitled = (
        qualifying
        & ~partner_entitled
        & ~hospital_terminated
        & ~care_disqualified
        & ~opted_out
    )

    # Under section 72(2)(a), only one partner in a relationship is entitled
    # to the partnered Winter Energy Payment. In a linked two-adult partnered
    # benefit unit where both partners are otherwise entitled (neither was
    # explicitly marked partner_determined_entitled), assign entitlement to
    # the first qualifying adult in the benefit unit so couples are not
    # double-paid.
    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    has_partner = np.asarray(entity_values(person, "has_partner", period), dtype=bool)
    household = person.household.members_entity_id

    def partner_sum(values):
        return unit.sum(values, role=BenefitUnit.ADULT) - values

    with_partner = (
        adult
        & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
        & (unit.sum(has_partner, role=BenefitUnit.ADULT) == 2)
        & (partner_sum(household) == household)
    )
    both_entitled = (
        with_partner & individual_entitled & (partner_sum(individual_entitled) > 0)
    )
    if np.any(both_entitled):
        idx = np.arange(person.count, dtype=np.int64)
        # Keep the smaller index among the two linked entitled adults.
        is_second_partner = both_entitled & (idx > partner_sum(idx))
        individual_entitled = individual_entitled & ~is_second_partner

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
        "benefit unit where both qualify, only the first qualifying partner is "
        "entitled under section 72(2)(a) unless overridden."
    )
    reference = (SSA + "DLM6783233.html", SSA + "DLM6783235.html")

    def formula(person, period, parameters):
        return _compute_entitled(person, period, use_modelled_amounts=False)

    def formula_2022_04_01(person, period, parameters):
        return _compute_entitled(person, period, use_modelled_amounts=True)


class winter_energy_payment_payable(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Winter Energy Payment is payable (ss 72, 74, 220)"
    documentation = (
        "Whether Winter Energy Payment is payable after applying the section "
        "220 temporary absence rule (payable for absences up to 28 days during "
        "the winter period if section 72 eligibility continues)."
    )
    reference = (SSA + "DLM6783233.html", SSA + "DLM6783556.html")

    def formula(person, period, parameters):
        entitled = np.asarray(
            entity_values(person, "entitled_to_winter_energy_payment", period),
            dtype=bool,
        )
        absent_days = np.asarray(
            entity_values(person, "winter_energy_payment_absent_days", period),
            dtype=np.float64,
        )
        absence_disq = np.asarray(
            entity_values(
                person, "winter_energy_payment_absence_disqualifies_s72", period
            ),
            dtype=bool,
        )
        limit = float(
            parameters(
                period
            ).gov.msd.winter_energy.payment_rates.absence_payable_days_limit
        )
        with np.errstate(invalid="ignore"):
            absence_ok = (absent_days <= 0.0) | ((absent_days <= limit) & ~absence_disq)
        return entitled & absence_ok


class winter_energy_payment_rate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Applicable Winter Energy Payment winter-period rate"
    documentation = (
        "Statutory Winter Energy Payment amount per winter period under "
        "Schedule 4 Part 8 ($450 single without dependent children; $700 couple "
        "or with dependent children; temporarily $900/$1,400 from 1 May 2020 "
        "to 30 April 2021), regardless of whether the person is entitled."
    )
    reference = SCH4_PT8
    unit = NZD

    def formula(person, period, parameters):
        p = parameters(period).gov.msd.winter_energy.payment_rates.rates
        has_partner = np.asarray(
            entity_values(person, "has_partner", period), dtype=bool
        )
        has_children = np.asarray(
            entity_values(
                person, "winter_energy_payment_has_dependent_children", period
            ),
            dtype=bool,
        )
        single_no_children = ~has_partner & ~has_children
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
        "Annual tax-free Winter Energy Payment payable for the full winter "
        "period (1 May to 1 October, 22 weeks) under sections 70-75 and "
        "Schedule 4 Part 8 of the Social Security Act 2018. Exempt from income "
        "tax under section CW 33(1)(a) of the Income Tax Act 2007 and excluded "
        "from family scheme income. Rates start on 26 November 2018 (Social "
        "Security Act 2018 commencement), with the temporary 2020 COVID-19 "
        "doubling in force from 1 May 2020 to 30 April 2021 (covering bare "
        "year 2021 / TY2020-21)."
    )
    reference = (
        SSA + "DLM6783231.html",
        SSA + "DLM6783233.html",
        SCH4_PT8,
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1513426.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        payable = np.asarray(
            entity_values(person, "winter_energy_payment_payable", period), dtype=bool
        )
        rate = np.asarray(
            entity_values(person, "winter_energy_payment_rate", period),
            dtype=np.float64,
        )
        return where(payable, rate, 0.0)


class winter_energy_payment_weekly_instalment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Winter Energy Payment weekly instalment (s 74(3))"
    documentation = (
        "Weekly Winter Energy Payment instalment for a payable recipient: the "
        "winter-period rate divided by 22 weeks, rounded up to the nearest "
        "cent under section 74(3) ($20.46 single without children; $31.82 "
        "couple or with dependent children; $0 when not payable)."
    )
    reference = SSA + "DLM6783236.html"
    unit = NZD

    def formula(person, period, parameters):
        amount = np.asarray(
            entity_values(person, "winter_energy_payment", period), dtype=np.float64
        )
        weeks = float(
            parameters(period).gov.msd.winter_energy.payment_rates.winter_period_weeks
        )
        return where(amount > 0.0, _ceil_to_cent(amount / weeks), 0.0)


class winter_energy_payment_fortnightly_instalment(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Winter Energy Payment fortnightly instalment (s 74(3))"
    documentation = (
        "Fortnightly Winter Energy Payment instalment for a payable recipient: "
        "the winter-period rate divided by 11 fortnights, rounded up to the "
        "nearest cent under section 74(3) ($40.91 single without children; "
        "$63.64 couple or with dependent children; $0 when not payable)."
    )
    reference = SSA + "DLM6783236.html"
    unit = NZD

    def formula(person, period, parameters):
        amount = np.asarray(
            entity_values(person, "winter_energy_payment", period), dtype=np.float64
        )
        fortnights = float(
            parameters(
                period
            ).gov.msd.winter_energy.payment_rates.winter_period_fortnights
        )
        return where(amount > 0.0, _ceil_to_cent(amount / fortnights), 0.0)

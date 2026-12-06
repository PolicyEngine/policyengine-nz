"""Minimum Family Tax Credit (Income Tax Act 2007, subpart ME and s MA 7)."""

from datetime import date

from policyengine_nz.model_api import (
    NZD,
    WEEKS_IN_YEAR,
    YEAR,
    Family,
    Person,
    Variable,
    np,
)
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    calculation_amount,
    has_explicit_input,
)
from policyengine_nz.working_for_families import (
    caregivers,
    child_counts,
    entity_values,
    family_any,
    tax_year,
)

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"
PART_M_ME = (
    "https://www.legislation.govt.nz/act/public/2007/97/en/latest/parts/DLM1518569/"
)
FIRST_MODELED_YEAR = 2022
BENEFIT_RATES_START = date(2022, 4, 1)


def _check_modeled_period(period):
    if (
        period.unit != YEAR
        or period.start.month != 1
        or period.start.day != 1
        or period.start.year < FIRST_MODELED_YEAR
    ):
        raise ValueError(
            "Minimum Family Tax Credit requires a bare tax-year period "
            "starting on 1 January from 2022 (the 2021-22 tax year) onwards; "
            f"got period {period}."
        )


def _flat_float64(population, name, period):
    with np.errstate(invalid="ignore"):
        return np.asarray(entity_values(population, name, period), dtype=np.float64)


def _flat_bool(population, name, period):
    return np.asarray(entity_values(population, name, period), dtype=bool)


def _calc_float64(population, name, period):
    raw = np.asarray(entity_values(population, name, period))
    with np.errstate(invalid="ignore"):
        return np.asarray(calculation_amount(raw), dtype=np.float64)


def _validate_weeks(values, name):
    finite = np.isfinite(values)
    if np.any(~finite):
        raise ValueError(f"{name} must be finite.")
    if np.any((values < 0) | (values > float(WEEKS_IN_YEAR))):
        raise ValueError(f"{name} must lie between 0 and {WEEKS_IN_YEAR}.")
    if np.any(values != np.trunc(values)):
        raise ValueError(f"{name} must be whole numbers.")


def _caregiver_qualifying_hours(person, period):
    """Return each person's weekly qualifying hours under s MA 7 and s ME 2."""
    explicit_paye = _flat_float64(person, "mftc_paye_hours_per_week", period)
    work_hours = _flat_float64(person, "work_hours_per_week", period)
    raw_paye = np.where(explicit_paye == -1.0, work_hours, explicit_paye)
    excluded = _flat_bool(person, "mftc_excluded_paye_employment", period)
    paye_hours = np.where(excluded, 0.0, np.maximum(raw_paye, 0.0))
    deemed_hours = np.maximum(
        _flat_float64(person, "mftc_deemed_hours_per_week", period), 0.0
    )
    return paye_hours + deemed_hours


def _family_has_barred_payment(family, period):
    """Return True for families with a caregiver barred under s MC 6(b).

    Section MC 6(b) bars a main benefit, parent's allowance, or children's
    pension during the relationship period. NZ Superannuation is not a main
    benefit and does not bar the Minimum Family Tax Credit.
    """
    members = family.members
    is_caregiver = caregivers(family, period, Family.PARENT)
    explicit_bar = _flat_bool(members, "mftc_excluded_payment", period)
    if period.start.date < BENEFIT_RATES_START:
        js_bar = _flat_bool(members, "receiving_jobseeker_support", period)
        if has_explicit_input(members, "jobseeker_support", period):
            js_bar = js_bar | (_flat_float64(members, "jobseeker_support", period) > 0)
    else:
        js_bar = _flat_float64(members, "jobseeker_support", period) > 0
    return family_any(family, is_caregiver & (explicit_bar | js_bar))


def _default_child_entitlement_weeks(family, period):
    """Return whole weeks (0..52) on which the family has a qualifying caregiver and dependent child."""
    year_start, year_end = tax_year(period)
    n_days = int((year_end - year_start).astype(int))
    day = np.arange(n_days)
    caregiver_first = entity_values(family, "wff_caregiver_first_day", period)
    qualifies = day >= caregiver_first[:, None]
    dependent = child_counts(
        family,
        period,
        n_days,
        exclude=_flat_bool(family.members, "wff_care_payment_child", period),
    )
    eligible_days = np.sum(qualifies & (dependent > 0), axis=1)
    return np.minimum(eligible_days // 7, WEEKS_IN_YEAR).astype(np.float64)


def _derive_relationship_full_time_weeks(family, period, parameters):
    """Derive whole full-time weeks in the relationship period (0..52)."""
    members = family.members
    is_caregiver = caregivers(family, period, Family.PARENT)
    raw_person_weeks = _flat_float64(members, "mftc_full_time_weeks", period)
    has_person_override = is_caregiver & (raw_person_weeks != -1.0)
    if np.any(has_person_override):
        _validate_weeks(raw_person_weeks[has_person_override], "mftc_full_time_weeks")

    person_override_weeks = np.zeros(family.count, dtype=np.float64)
    family_has_person_override = family_any(family, has_person_override)
    if np.any(has_person_override):
        np.maximum.at(
            person_override_weeks,
            family.members_entity_id[has_person_override],
            raw_person_weeks[has_person_override],
        )

    qualifying_hours = _caregiver_qualifying_hours(members, period)
    caregiver_count = np.zeros(family.count, dtype=np.int64)
    np.add.at(
        caregiver_count,
        family.members_entity_id,
        is_caregiver.astype(np.int64),
    )
    family_hours = np.zeros(family.count, dtype=np.float64)
    np.add.at(
        family_hours,
        family.members_entity_id,
        np.where(is_caregiver, qualifying_hours, 0.0),
    )

    hours_p = parameters(
        period
    ).gov.ird.working_for_families.minimum_family_tax_credit.full_time_hours
    required_hours = np.where(
        caregiver_count >= 2, float(hours_p.couple), float(hours_p.single)
    )
    meets_hours = (caregiver_count >= 1) & (family_hours >= required_hours)
    hours_based_weeks = np.where(meets_hours, float(WEEKS_IN_YEAR), 0.0)

    return np.where(
        family_has_person_override, person_override_weeks, hours_based_weeks
    )


class mftc_paye_hours_per_week(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    label = "Qualifying PAYE employment hours per week for MFTC"
    documentation = (
        "Average weekly hours of PAYE employment outside section ME 2(1) "
        "exclusions (such as close-company payments to a major shareholder or "
        "payments to a spouse/partner). Sentinel -1 defers to "
        "work_hours_per_week (still zeroed if mftc_excluded_paye_employment "
        "is True). Under s MA 7(2)(a), spread pay periods longer than a week "
        "evenly over their days."
    )
    reference = (ACT + "DLM1518419.html", PART_M_ME + "#DLM1518573")


class mftc_excluded_paye_employment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Employment excluded under s ME 2(1) for MFTC"
    documentation = (
        "True when the person's reported employment hours arise solely from "
        "payments excluded by section ME 2(1) (for example, payments by a "
        "close company to a major shareholder under s ME 2(1)(c), or payments "
        "to a spouse or partner under s ME 2(1)(d)-(e)). Zeroes qualifying "
        "PAYE hours while leaving s MA 7(2) deemed hours intact."
    )
    reference = (PART_M_ME + "#DLM1518573",)


class mftc_deemed_hours_per_week(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = 0.0
    label = "Deemed weekly work hours under s MA 7(2) or s ME 2(3)"
    documentation = (
        "Weekly hours deemed worked under section MA 7(2) (incapacity covered "
        "by ACC or veterans' weekly compensation, live organ donor "
        "compensation, parental leave or preterm baby payments, or deceased "
        "claimant's hours) or a Commissioner determination under s ME 2(3)."
    )
    reference = (ACT + "DLM1518419.html", PART_M_ME + "#DLM1518573")


class mftc_full_time_weeks(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    label = "Full-time earner weeks in the relationship period"
    documentation = (
        "Whole weeks (0 to 52) in the relationship period in which the "
        "person's family meets the full-time earner test (s MA 7), including "
        "weeks covered by s MA 7(2) deemed hours (such as parental leave "
        "payments). Sentinel -1 derives 52 when qualifying weekly hours meet "
        "the s MA 7(1) threshold (20 single, 30 couple) and 0 otherwise."
    )
    reference = (ACT + "DLM1518419.html", PART_M_ME + "#DLM1518571")


class mftc_full_time_weeks_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    label = "Family scheme income attributable to full-time weeks"
    documentation = (
        "Person's family scheme income attributable to their full-time weeks "
        "in the relationship period, excluding section MB 1(2) and (3) "
        "amounts (s ME 3(3)(a)(i)). Sentinel -1 defaults to "
        "family_scheme_income plus nz_superannuation (from period 2023 "
        "onwards, since NZ Superannuation is included in family scheme income "
        "and does not bar MFTC)."
    )
    reference = (PART_M_ME + "#DLM1518575",)
    unit = NZD


class mftc_mb1_amount_received(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = 0.0
    label = "Section MB 1(2) amount received for MFTC"
    documentation = (
        "Annual section MB 1(2) amount included in net family scheme income "
        "under section ME 3(2) (overseas pensions, maintenance received, and "
        "certain exempt salaries)."
    )
    reference = (ACT + "DLM1518454.html", PART_M_ME + "#DLM1518575")
    unit = NZD


class mftc_mb1_amount_paid(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = 0.0
    label = "Section MB 1(3) amount paid for MFTC"
    documentation = (
        "Annual section MB 1(3) amount deducted from net family scheme income "
        "under section ME 3(2) (maintenance and similar payments made by the "
        "person)."
    )
    reference = (ACT + "DLM1518454.html", PART_M_ME + "#DLM1518575")
    unit = NZD


class mftc_excluded_payment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Receives a s MC 6(b) payment that bars MFTC"
    documentation = (
        "Whether the person receives a main benefit (other than Jobseeker "
        "Support, which is checked directly via jobseeker_support), a "
        "parent's allowance, or a children's pension during the relationship "
        "period (section MC 6(b)). NZ Superannuation does not bar MFTC."
    )
    reference = (ACT + "DLM1518484.html",)


class mftc_relationship_full_time_weeks(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    default_value = -1.0
    label = "Full-time weeks in the relationship period"
    documentation = (
        "Whole weeks (0 to 52) in the relationship period in which the family "
        "is a full-time earner under section MA 7. Used as the denominator "
        "when annualising full-time-week income under section ME 3(3)(a)(i). "
        "Sentinel -1 derives the count from caregivers' mftc_full_time_weeks "
        "or weekly qualifying hours."
    )
    reference = (ACT + "DLM1518419.html", PART_M_ME + "#DLM1518575")

    def formula(family, period, parameters):
        _check_modeled_period(period)
        return _derive_relationship_full_time_weeks(family, period, parameters)


class mftc_entitlement_weeks(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    default_value = -1.0
    label = "Full-time weekly periods in the MFTC entitlement period"
    documentation = (
        "Whole weeks (0 to 52) in the entitlement period during which the "
        "family meets ss MC 3 to MC 5, MC 8, and MC 11(1)(b) (including any "
        "Commissioner-determined period for an 18-year-old under s MC 9(2)) "
        "and is a full-time earner (s ME 1(3)(c)). Sentinel -1 takes the "
        "minimum of mftc_relationship_full_time_weeks and whole weeks with a "
        "qualifying caregiver and dependent child."
    )
    reference = (
        PART_M_ME + "#DLM1518571",
        ACT + "DLM1518488.html",
        ACT + "DLM1518490.html",
    )

    def formula(family, period, parameters):
        _check_modeled_period(period)
        rel_weeks = _flat_float64(family, "mftc_relationship_full_time_weeks", period)
        if np.any(rel_weeks == -1.0):
            derived = _derive_relationship_full_time_weeks(family, period, parameters)
            rel_weeks = np.where(rel_weeks == -1.0, derived, rel_weeks)
        _validate_weeks(rel_weeks, "mftc_relationship_full_time_weeks")
        child_weeks = _default_child_entitlement_weeks(family, period)
        return np.minimum(rel_weeks, child_weeks)


class mftc_net_family_scheme_income(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Net family scheme income for MFTC"
    documentation = (
        "Annual net family scheme income under sections ME 1(3)(b) and ME 3 "
        "for one relationship period covering the tax year. For each "
        "caregiver, annualises full-time-week income by 52 / full-time weeks "
        "(s ME 3(3)(a)(i)), subtracts Schedule 1 income tax on that adjusted "
        "income (s ME 3(3)(b)), adds s MB 1(2) amounts received, and "
        "subtracts s MB 1(3) amounts paid, then sums across caregivers "
        "(child passive income over the s MB 11 exemption is not added "
        "automatically; supply mftc_full_time_weeks_income or "
        "mftc_net_family_scheme_income directly if applicable)."
    )
    reference = (PART_M_ME + "#DLM1518571", PART_M_ME + "#DLM1518575")
    unit = NZD

    def formula(family, period, parameters):
        _check_modeled_period(period)
        rel_weeks = _flat_float64(family, "mftc_relationship_full_time_weeks", period)
        if np.any(rel_weeks == -1.0):
            derived = _derive_relationship_full_time_weeks(family, period, parameters)
            rel_weeks = np.where(rel_weeks == -1.0, derived, rel_weeks)
        _validate_weeks(rel_weeks, "mftc_relationship_full_time_weeks")

        members = family.members
        is_caregiver = caregivers(family, period, Family.PARENT)
        person_weeks = rel_weeks[family.members_entity_id]

        raw_ft_income = _calc_float64(members, "mftc_full_time_weeks_income", period)
        default_income = _calc_float64(members, "family_scheme_income", period)
        if period.start.date >= BENEFIT_RATES_START:
            default_income = default_income + _calc_float64(
                members, "nz_superannuation", period
            )
        ft_income = np.where(raw_ft_income == -1.0, default_income, raw_ft_income)

        with np.errstate(divide="ignore", invalid="ignore"):
            adjusted_income = np.where(
                is_caregiver & (person_weeks > 0),
                ft_income * (float(WEEKS_IN_YEAR) / person_weeks),
                0.0,
            )

        schedule = parameters(period).gov.ird.income_tax.schedule
        adjusted_liability = np.asarray(
            schedule.calc(np.maximum(adjusted_income, 0.0)), dtype=np.float64
        )
        mb1_received = _calc_float64(members, "mftc_mb1_amount_received", period)
        mb1_paid = _calc_float64(members, "mftc_mb1_amount_paid", period)

        person_net = np.where(
            is_caregiver & (person_weeks > 0),
            adjusted_income - adjusted_liability + mb1_received - mb1_paid,
            0.0,
        )
        family_net = np.zeros(family.count, dtype=np.float64)
        np.add.at(family_net, family.members_entity_id, person_net)
        return family_net


class minimum_family_tax_credit(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Minimum Family Tax Credit"
    documentation = (
        "Annual Minimum Family Tax Credit under sections ME 1 to ME 3 of the "
        "Income Tax Act 2007: max(prescribed amount - net family scheme "
        "income, 0) x full-time weekly periods in the entitlement period / 52 "
        "(s MA 4 zero floor). Bare year N refers to the tax year ending on "
        "31 March N (matching income_tax and Working for Families); modeled "
        "from period 2022 (the 2021-22 tax year) onwards. Assumes one "
        "relationship period covering the tax year and NZ residence (s MC 5). "
        "Bars families where any caregiver receives a main benefit or other "
        "s MC 6(b) payment (NZ Superannuation does not bar MFTC)."
    )
    reference = (
        PART_M_ME + "#DLM1518571",
        PART_M_ME + "#DLM1518573",
        PART_M_ME + "#DLM1518575",
        ACT + "DLM1518419.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        _check_modeled_period(period)

        raw_rel = _flat_float64(family, "mftc_relationship_full_time_weeks", period)
        if np.any(raw_rel == -1.0):
            derived = _derive_relationship_full_time_weeks(family, period, parameters)
            rel_weeks = np.where(raw_rel == -1.0, derived, raw_rel)
        else:
            rel_weeks = raw_rel
        _validate_weeks(rel_weeks, "mftc_relationship_full_time_weeks")

        raw_ent = _flat_float64(family, "mftc_entitlement_weeks", period)
        child_weeks = _default_child_entitlement_weeks(family, period)
        if np.any(raw_ent == -1.0):
            ent_weeks = np.where(
                raw_ent == -1.0, np.minimum(rel_weeks, child_weeks), raw_ent
            )
        else:
            ent_weeks = raw_ent
        _validate_weeks(ent_weeks, "mftc_entitlement_weeks")
        effective_ent_weeks = np.minimum(ent_weeks, rel_weeks)

        # Require at least one qualifying caregiver (age >= 16, no s MC 6(a)
        # veterans' payment) and at least one dependent child in the year, and
        # no s MC 6(b) barring payment.
        year_start, year_end = tax_year(period)
        n_days = int((year_end - year_start).astype(int))
        has_caregiver = (
            entity_values(family, "wff_caregiver_first_day", period) < n_days
        )
        has_child = child_weeks > 0
        barred = _family_has_barred_payment(family, period)
        eligible = (
            has_caregiver
            & has_child
            & ~barred
            & (rel_weeks > 0)
            & (effective_ent_weeks > 0)
        )

        prescribed = float(
            parameters(
                period
            ).gov.ird.working_for_families.minimum_family_tax_credit.prescribed_amount
        )
        net_fsi = _calc_float64(family, "mftc_net_family_scheme_income", period)
        with np.errstate(invalid="ignore"):
            p_cent = (
                np.isfinite(prescribed)
                and abs(prescribed) <= 1e13
                and round(prescribed, 2) == prescribed
            )
            n_cent = (
                np.isfinite(net_fsi)
                & (np.abs(net_fsi) <= 1e13)
                & (np.round(net_fsi, 2) == net_fsi)
            )
            if p_cent:
                diff = np.where(
                    n_cent,
                    (round(prescribed * 100.0) - np.round(net_fsi * 100.0)) / 100.0,
                    prescribed - net_fsi,
                )
            else:
                diff = prescribed - net_fsi
            gap = np.where(np.isfinite(net_fsi), np.maximum(diff, 0.0), 0.0)
        return np.where(
            eligible, gap * (effective_ent_weeks / float(WEEKS_IN_YEAR)), 0.0
        )

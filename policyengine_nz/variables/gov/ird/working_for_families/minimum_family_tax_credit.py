"""Minimum Family Tax Credit (Income Tax Act 2007, subpart ME and s MA 7)."""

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
)
from policyengine_nz.variables.household.family_income import child_passive_cents
from policyengine_nz.working_for_families import (
    care_payment_children,
    caregivers,
    changes,
    child_counts,
    daily_values,
    entitlement_periods,
    entity_values,
    family_any,
    first_days,
    iso_dates,
    offsets,
    require_order,
    tax_year,
    tax_year_days,
)

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"
PART_M_ME = (
    "https://www.legislation.govt.nz/act/public/2007/97/en/latest/parts/DLM1518569/"
)
FIRST_MODELED_YEAR = 2023


def _check_modeled_period(period):
    if (
        period.unit != YEAR
        or period.start.month != 1
        or period.start.day != 1
        or period.start.year < FIRST_MODELED_YEAR
    ):
        raise ValueError(
            "Minimum Family Tax Credit requires a bare tax-year period "
            "starting on 1 January from 2023 (the 2022-23 tax year, starting "
            f"1 April 2022) onwards; got period {period}."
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


def _known_work_days(family, period):
    names = ("mftc_work_first_day", "mftc_work_last_day")
    first, last = (
        iso_dates(entity_values(family, name, period), name) for name in names
    )
    require_order(first, last, *names)
    return first, last


def _run_week_end_indices(mask_1d, period_starts_1d=None):
    """Return ending day indices (capped at 52 weeks) for whole 7-day weeks in each unbroken entitlement period."""
    n = len(mask_1d)
    ends = []
    run_start = None
    for i in range(n + 1):
        active = i < n and bool(mask_1d[i])
        new_period = (
            i < n
            and period_starts_1d is not None
            and bool(period_starts_1d[i])
            and run_start is not None
        )
        if (not active or new_period) and run_start is not None:
            run_len = i - run_start
            n_weeks = run_len // 7
            for w in range(n_weeks):
                if len(ends) < WEEKS_IN_YEAR:
                    ends.append(run_start + (w + 1) * 7 - 1)
            run_start = i if active else None
        elif active and run_start is None:
            run_start = i
    return ends


def _caregiver_qualifying_hours(person, period):
    """Return each person's weekly qualifying hours under s MA 7 and s ME 2.

    When ``mftc_paye_hours_per_week`` is unset (sentinel -1), falls back to
    ``work_hours_per_week`` only for pure PAYE employees (positive
    ``employment_income`` with zero ``self_employment_income`` and zero
    ``self_employment_activity_losses``), so mixed PAYE/self-employment hours
    never falsely qualify without explicit ``mftc_paye_hours_per_week``.
    """
    explicit_paye = _flat_float64(person, "mftc_paye_hours_per_week", period)
    work_hours = _flat_float64(person, "work_hours_per_week", period)
    wages = _calc_float64(person, "employment_income", period)
    se = _calc_float64(person, "self_employment_income", period)
    se_losses = _calc_float64(person, "self_employment_activity_losses", period)
    pure_paye = (wages > 0) & (se == 0) & (se_losses == 0)
    fallback_paye = np.where(pure_paye, work_hours, 0.0)
    raw_paye = np.where(explicit_paye == -1.0, fallback_paye, explicit_paye)
    excluded = _flat_bool(person, "mftc_excluded_paye_employment", period)
    paye_hours = np.where(excluded, 0.0, np.maximum(raw_paye, 0.0))
    deemed_hours = np.maximum(
        _flat_float64(person, "mftc_deemed_hours_per_week", period), 0.0
    )
    return paye_hours + deemed_hours


def _family_has_barred_payment(family, period):
    """Return True for families with a caregiver barred under s MC 6(b).

    Section MC 6(b) bars a main benefit (checked via positive
    ``jobseeker_support``, ``sole_parent_support``, ``supported_living_payment``,
    ``youth_payment`` or ``young_parent_payment``, or ``mftc_excluded_payment``) or a parent's allowance,
    children's pension, or veterans' payment (``wff_veterans_payment``) for
    either partner during the relationship period. NZ Superannuation is not a
    main benefit and does not bar MFTC. When full-time work ends a Jobseeker
    Support grant, its amount no longer bars MFTC, so a main benefit that
    ``jobseeker_partner_has_main_benefit`` records for the partner does.
    """
    members = family.members
    is_caregiver = caregivers(family, period, Family.PARENT)
    explicit_bar = _flat_bool(members, "mftc_excluded_payment", period)
    veterans_bar = _flat_bool(members, "wff_veterans_payment", period)
    js_bar = _flat_float64(members, "jobseeker_support", period) > 0
    sps_bar = _flat_float64(members, "sole_parent_support", period) > 0
    slp_bar = _flat_float64(members, "supported_living_payment", period) > 0
    yp_bar = _flat_float64(members, "youth_payment", period) > 0
    ypp_bar = _flat_float64(members, "young_parent_payment", period) > 0
    partner_bar = _flat_bool(
        members, "jobseeker_support_ended_by_full_time_work", period
    ) & _flat_bool(members, "jobseeker_partner_has_main_benefit", period)
    return family_any(
        family,
        is_caregiver
        & (
            explicit_bar
            | veterans_bar
            | js_bar
            | sps_bar
            | slp_bar
            | yp_bar
            | ypp_bar
            | partner_bar
        ),
    )


def _family_care_day_mask(family, period):
    """Return (care_mask, care_period_starts) for each family.

    Marks a new statutory entitlement period (s MC 8(1)(c)-(d)) whenever any
    dependent child enters or leaves care so partial weeks from separate
    entitlement periods never combine into a payable week.
    """
    year_start, year_end = tax_year(period)
    n_days = int((year_end - year_start).astype(int))
    day = np.arange(n_days)
    caregiver_first = entity_values(family, "wff_caregiver_first_day", period)
    qualifies = day >= caregiver_first[:, None]
    members = family.members
    care_payment = care_payment_children(members, period)
    dependent = child_counts(family, period, n_days, exclude=care_payment)
    start = entity_values(members, "wff_child_start_day", period)
    end = entity_values(members, "wff_child_end_day", period)
    child_starts = first_days(
        family.members_entity_id,
        family.count,
        start,
        np.where(care_payment, start, end),
        n_days,
    )
    care_starts = entitlement_periods(
        child_starts,
        changes(dependent, lambda count: count),
    )
    return qualifies & (dependent > 0), care_starts


def _family_work_day_info(family, period, parameters):
    """Return (date_mask, dated, meets_or_person_override, rel_weeks_derived)."""
    year_start, year_end = tax_year(period)
    n_days = int((year_end - year_start).astype(int))
    day = np.arange(n_days)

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
    has_partner_flag = family_any(
        family, is_caregiver & _flat_bool(members, "has_partner", period)
    )
    is_couple = (caregiver_count >= 2) | has_partner_flag

    hours_p = parameters(
        period
    ).gov.ird.working_for_families.minimum_family_tax_credit.full_time_hours
    required_hours = np.where(is_couple, float(hours_p.couple), float(hours_p.single))
    meets_hours = (caregiver_count >= 1) & (family_hours >= required_hours)

    first, last = _known_work_days(family, period)
    dated = ~np.isnat(first) | ~np.isnat(last)
    work_start = np.where(np.isnat(first), 0, offsets(first, year_start, n_days))
    work_end = np.where(
        np.isnat(last),
        n_days,
        offsets(last + np.timedelta64(1, "D"), year_start, n_days),
    )
    date_mask = (day >= work_start[:, None]) & (day < work_end[:, None])

    date_weeks = np.array(
        [len(_run_week_end_indices(date_mask[i])) for i in range(family.count)],
        dtype=np.float64,
    )
    hours_based_weeks = np.where(
        dated,
        np.where(meets_hours, date_weeks, 0.0),
        np.where(meets_hours, float(WEEKS_IN_YEAR), 0.0),
    )
    rel_weeks = np.where(
        family_has_person_override, person_override_weeks, hours_based_weeks
    )
    return date_mask, dated, meets_hours | family_has_person_override, rel_weeks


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
        "work_hours_per_week only when employment_income > 0 (and is zeroed "
        "if mftc_excluded_paye_employment is True). Under s MA 7(2)(a), "
        "spread pay periods longer than a week evenly over their days."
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
        "payments). Sentinel -1 derives whole weeks from mftc_work_first_day "
        "/ mftc_work_last_day (or 52 for an undated full year) when qualifying "
        "weekly hours meet the s MA 7(1) threshold (20 single, 30 couple) and "
        "0 otherwise."
    )
    reference = (ACT + "DLM1518419.html", PART_M_ME + "#DLM1518571")


class mftc_work_first_day(Variable):
    value_type = str
    entity = Family
    definition_period = YEAR
    label = "First day the family meets the MFTC full-time work test"
    documentation = (
        "ISO date such as 2024-07-31, or empty. Set this date, "
        "mftc_work_last_day, or both when the family meets the full-time "
        "earner hours test for one unbroken spell of the tax year. Only whole "
        "7-day weeks inside each statutory entitlement period overlapping with "
        "dependent-child care days qualify for MFTC, and each qualifying week "
        "is priced at the prescribed amount in force on that week's last day "
        "(separated qualifying spells across a mid-year rate change are not "
        "modelled separately; when an explicit week count is smaller than the "
        "dated span, the earliest qualifying weeks in the span are priced)."
    )
    reference = (ACT + "DLM1518419.html", PART_M_ME + "#DLM1518571")


class mftc_work_last_day(Variable):
    value_type = str
    entity = Family
    definition_period = YEAR
    label = "Last day the family meets the MFTC full-time work test"
    documentation = "ISO date such as 2024-07-30, or empty. See mftc_work_first_day."
    reference = (ACT + "DLM1518419.html", PART_M_ME + "#DLM1518571")


class mftc_is_principal_caregiver(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    default_value = False
    label = "Is a principal caregiver for s MB 11 child passive income"
    documentation = (
        "Whether this parent-role caregiver is a principal caregiver of the "
        "family's dependent children for allocating section MB 11 child "
        "passive income excess in MFTC net family scheme income. When one or "
        "more caregivers in the family are marked True, child passive income "
        "excess is divided equally among the marked caregivers (100% to a "
        "sole marked caregiver, invariant to adult ordering). When no "
        "caregiver in the family is marked True, it is divided equally across "
        "all parent-role caregivers in the family."
    )
    reference = (
        ACT + "DLM3661995.html",
        ACT + "DLM1518494.html",
    )


class mftc_full_time_weeks_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    label = "Family scheme income attributable to full-time weeks"
    documentation = (
        "Person's total family scheme income attributable to their full-time "
        "weeks in the relationship period, excluding section MB 1(2) and (3) "
        "amounts (s ME 3(3)(a)(i)). When explicitly set (not -1), overrides "
        "all derived wage, non-wage, NZ Superannuation, and child passive "
        "income attribution for that person so attributable income is not "
        "double-counted. Sentinel -1 derives full-time-week income by "
        "attributing annual employment_income proportionally (weeks / 52) "
        "and spreading annual non-wage family scheme income (self-employment, "
        "investment, nz_superannuation, and the person's share of the "
        "family's s MB 11 dependent child passive income excess allocated to "
        "marked mftc_is_principal_caregiver caregivers, or equally across all "
        "parent-role caregivers when none is marked) evenly across the tax "
        "year under s MB 1(1)(c) (7 * weeks / days in the year for part-year "
        "claims, 100% for 52 full-time weeks)."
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
        "certain exempt salaries through 2026-27; maintenance payments only "
        "from 2027-28 under the 2026 amendment)."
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
        "Whether the person receives a main benefit that the model doesn't "
        "check directly, a "
        "parent's allowance, or a children's pension during the relationship "
        "period (section MC 6(b)). The model checks the amounts of "
        "jobseeker_support, sole_parent_support, supported_living_payment, "
        "youth_payment and young_parent_payment directly. It calculates the "
        "last three from 1 April 2026, so they no longer need to be entered here from then on. "
        "NZ Superannuation does not bar MFTC."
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
        "Sentinel -1 derives the count from caregivers' mftc_full_time_weeks, "
        "mftc_work_first_day/mftc_work_last_day, or weekly qualifying hours."
    )
    reference = (ACT + "DLM1518419.html", PART_M_ME + "#DLM1518575")

    def formula(family, period, parameters):
        _check_modeled_period(period)
        _, _, _, rel_weeks = _family_work_day_info(family, period, parameters)
        return rel_weeks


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
        "and is a full-time earner (s ME 1(3)(c)). Sentinel -1 counts whole "
        "7-day weeks inside unbroken runs where both dependent-child care "
        "and full-time work overlap, capped at mftc_relationship_full_time_weeks."
    )
    reference = (
        PART_M_ME + "#DLM1518571",
        ACT + "DLM1518488.html",
        ACT + "DLM1518490.html",
    )

    def formula(family, period, parameters):
        _check_modeled_period(period)
        date_mask, dated, work_qualified, derived_rel = _family_work_day_info(
            family, period, parameters
        )
        raw_rel = _flat_float64(family, "mftc_relationship_full_time_weeks", period)
        has_rel_override = raw_rel != -1.0
        rel_weeks = np.where(has_rel_override, raw_rel, derived_rel)
        _validate_weeks(rel_weeks, "mftc_relationship_full_time_weeks")
        care_mask, care_starts = _family_care_day_mask(family, period)
        work_active = np.where(
            dated[:, None],
            date_mask
            & (work_qualified | (has_rel_override & (rel_weeks > 0)))[:, None],
            (rel_weeks > 0)[:, None],
        )
        effective_mask = care_mask & work_active
        overlap_weeks = np.array(
            [
                len(_run_week_end_indices(effective_mask[i], care_starts[i]))
                for i in range(family.count)
            ],
            dtype=np.float64,
        )
        return np.minimum(rel_weeks, overlap_weeks)


class mftc_net_family_scheme_income(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Net family scheme income for MFTC"
    documentation = (
        "Annual net family scheme income under sections ME 1(3)(b) and ME 3 "
        "for one relationship period covering the tax year. For each "
        "caregiver, uses explicit mftc_full_time_weeks_income directly when "
        "set (not -1), or otherwise attributes annual employment_income "
        "proportionally (weeks / 52) and spreads annual non-wage family "
        "scheme income (self-employment, investment, nz_superannuation, and "
        "the caregiver's share of the family's s MB 11 dependent child passive "
        "income excess allocated to marked mftc_is_principal_caregiver "
        "caregivers, or equally across all parent-role caregivers when none is "
        "marked) evenly over the "
        "tax year under s MB 1(1)(c); annualises the combined full-time-week "
        "income by 52 / full-time weeks (s ME 3(3)(a)(i)), subtracts "
        "Schedule 1 income tax on that adjusted income (s ME 3(3)(c)(i)), "
        "adds s MB 1(2) amounts received, and subtracts s MB 1(3) amounts "
        "paid, then sums across caregivers."
    )
    reference = (PART_M_ME + "#DLM1518571", PART_M_ME + "#DLM1518575")
    unit = NZD

    def formula(family, period, parameters):
        _check_modeled_period(period)
        year_start, year_end = tax_year(period)
        n_days = float(int((year_end - year_start).astype(int)))

        _, _, _, derived_rel = _family_work_day_info(family, period, parameters)
        raw_rel = _flat_float64(family, "mftc_relationship_full_time_weeks", period)
        rel_weeks = np.where(raw_rel == -1.0, derived_rel, raw_rel)
        _validate_weeks(rel_weeks, "mftc_relationship_full_time_weeks")

        members = family.members
        is_caregiver = caregivers(family, period, Family.PARENT)
        person_weeks = rel_weeks[family.members_entity_id]

        raw_ft_income = _calc_float64(members, "mftc_full_time_weeks_income", period)
        fsi = _calc_float64(members, "family_scheme_income", period)
        wages = _calc_float64(members, "employment_income", period)

        child_passive_family = (
            np.asarray(
                child_passive_cents(family, period, parameters, care_payment=False),
                dtype=np.float64,
            )
            / 100.0
        )
        marked_principal = is_caregiver & _flat_bool(
            members, "mftc_is_principal_caregiver", period
        )
        has_marked = family_any(family, marked_principal)
        passive_recipient = np.where(
            has_marked[family.members_entity_id], marked_principal, is_caregiver
        )
        n_recipients = np.zeros(family.count, dtype=np.int64)
        np.add.at(
            n_recipients,
            family.members_entity_id,
            passive_recipient.astype(np.int64),
        )
        recipient_count = n_recipients[family.members_entity_id]
        with np.errstate(divide="ignore", invalid="ignore"):
            child_passive_person = np.where(
                passive_recipient & (recipient_count > 0),
                child_passive_family[family.members_entity_id] / recipient_count,
                0.0,
            )

        annual_non_wage = (fsi - wages) + child_passive_person
        non_wage_share = np.where(
            person_weeks >= float(WEEKS_IN_YEAR),
            1.0,
            (7.0 * person_weeks) / n_days,
        )
        derived_ft_income = (
            wages * (person_weeks / float(WEEKS_IN_YEAR))
            + annual_non_wage * non_wage_share
        )
        ft_income = np.where(
            raw_ft_income == -1.0,
            derived_ft_income,
            raw_ft_income,
        )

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


def _cent_gap(prescribed, net_fsi):
    """Return max(prescribed - net_fsi, 0) in float64 without cent subtraction drift."""
    with np.errstate(invalid="ignore"):
        p_cent = (
            np.isfinite(prescribed)
            & (np.abs(prescribed) <= 1e13)
            & (np.round(prescribed, 2) == prescribed)
        )
        n_cent = (
            np.isfinite(net_fsi)
            & (np.abs(net_fsi) <= 1e13)
            & (np.round(net_fsi, 2) == net_fsi)
        )
        both_cent = p_cent & n_cent
        diff = np.where(
            both_cent,
            (np.round(prescribed * 100.0) - np.round(net_fsi * 100.0)) / 100.0,
            prescribed - net_fsi,
        )
        return np.where(np.isfinite(diff), np.maximum(diff, 0.0), 0.0)


class minimum_family_tax_credit(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Minimum Family Tax Credit"
    documentation = (
        "Annual Minimum Family Tax Credit under sections ME 1 to ME 3 of the "
        "Income Tax Act 2007: sum over qualifying whole weeks in the "
        "entitlement period of max(prescribed amount - net family scheme "
        "income, 0) / 52 (s MA 4 zero floor), where each qualifying whole "
        "week uses the prescribed amount in force on its last day (capturing "
        "split-year changes such as the 31 July 2024 increase in 2024-25). "
        "Bare year N refers to the tax year ending on 31 March N (matching "
        "income_tax and Working for Families); modeled from period 2023 "
        "(the 2022-23 tax year, starting 1 April 2022) onwards, matching "
        "nz_superannuation and jobseeker_support. Assumes one relationship "
        "period covering the tax year and NZ residence (s MC 5). Bars "
        "families where any caregiver receives Jobseeker Support, Sole Parent "
        "Support, Supported Living Payment, Youth Payment, Young Parent "
        "Payment, another "
        "main benefit (mftc_excluded_payment), or wff_veterans_payment "
        "(s MC 6(b)); NZ Superannuation does not bar MFTC."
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

        date_mask, dated, work_qualified, derived_rel = _family_work_day_info(
            family, period, parameters
        )
        raw_rel = _flat_float64(family, "mftc_relationship_full_time_weeks", period)
        has_rel_override = raw_rel != -1.0
        rel_weeks = np.where(has_rel_override, raw_rel, derived_rel)
        _validate_weeks(rel_weeks, "mftc_relationship_full_time_weeks")

        care_mask, care_starts = _family_care_day_mask(family, period)
        work_active = np.where(
            dated[:, None],
            date_mask
            & (work_qualified | (has_rel_override & (rel_weeks > 0)))[:, None],
            (rel_weeks > 0)[:, None],
        )
        effective_mask = care_mask & work_active

        raw_ent = _flat_float64(family, "mftc_entitlement_weeks", period)
        has_ent_override = raw_ent != -1.0
        if np.any(has_ent_override):
            _validate_weeks(raw_ent[has_ent_override], "mftc_entitlement_weeks")

        barred = _family_has_barred_payment(family, period)
        days = tax_year_days(period)
        prescribed_by_day = np.asarray(
            daily_values(
                parameters.gov.ird.working_for_families.minimum_family_tax_credit.prescribed_amount,
                days,
            ),
            dtype=np.float64,
        )
        net_fsi = _calc_float64(family, "mftc_net_family_scheme_income", period)

        results = np.zeros(family.count, dtype=np.float64)
        for i in range(family.count):
            if barred[i] or rel_weeks[i] <= 0 or not np.isfinite(net_fsi[i]):
                continue
            week_ends = _run_week_end_indices(effective_mask[i], care_starts[i])
            max_weeks = min(len(week_ends), int(rel_weeks[i]))
            if has_ent_override[i]:
                n_weeks = min(int(raw_ent[i]), max_weeks)
            else:
                n_weeks = max_weeks
            if n_weeks <= 0:
                continue
            prescribed_weeks = prescribed_by_day[week_ends[:n_weeks]]
            gaps = _cent_gap(prescribed_weeks, np.full(n_weeks, net_fsi[i]))
            results[i] = float(np.sum(gaps)) / float(WEEKS_IN_YEAR)
        return results

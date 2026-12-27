"""New Zealand Superannuation payment calculation."""

from policyengine_core.taxscales import MarginalRateTaxScale
from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.ird.income_tax.taxable_income import (
    sum_currency_float64,
)
from policyengine_nz.variables.gov.msd.jobseeker.jobseeker_support_tax import (
    grossed_up_tax,
)
from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
    independent_from_16,
)
from policyengine_nz.working_for_families import entity_values

NZS_ACT = "https://www.legislation.govt.nz/act/public/2001/0084/latest/"
DEPENDENT_CHILD_AGE_LIMIT = 18


class receiving_nz_super(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving NZ Superannuation"
    documentation = (
        "Whether the person receives NZ Super based on their assessed entitlement"
    )
    reference = NZS_ACT + "DLM113993.html"


class living_alone(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Living alone"
    documentation = "Whether the person qualifies as living alone under section 4A"
    reference = "https://www.legislation.govt.nz/act/public/2001/84/en/latest/sections/DLM5578822/"


class nz_super_partner_in_long_term_residential_care(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner is in long-term residential care (NZ Super ss 17-18)"
    documentation = (
        "Whether the person's spouse or partner is in long-term residential "
        "care in a hospital or rest home while this person lives outside care "
        "(sections 17 and 18). Pays the single living-alone or sharing rate."
    )
    reference = (NZS_ACT + "DLM114003.html", NZS_ACT + "DLM114004.html")


class nz_super_in_long_term_residential_care(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Person is in long-term residential care (NZ Super s 17)"
    documentation = (
        "Whether the person is themselves in long-term residential care in a "
        "hospital or rest home. Section 17(1) pays the single rate only to a "
        "partner living outside care."
    )
    reference = NZS_ACT + "DLM114003.html"


class nz_super_hospital_weeks(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Continuous weeks in a Health NZ hospital (NZ Super s 19)"
    documentation = (
        "Continuous weeks as a patient in a hospital operated by Health New "
        "Zealand, including a psychiatric security institution (section 19(1)). "
        "More than 13 continuous weeks triggers the reduced Schedule 1 Part 1 "
        "clause 3 rate unless exempt under section 19(2) or (5)."
    )
    reference = NZS_ACT + "DLM114006.html"


class nz_super_hospital_prior_reduction(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "NZ Super already reduced under s 19(4) before temporary absence"
    documentation = (
        "Whether the person's NZ Super rate had already been reduced under "
        "section 19(4) prior to a temporary absence from hospital (section 19(8))."
    )
    reference = NZS_ACT + "DLM114006.html"


class nz_super_hospital_absence_days(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Days of temporary absence from hospital before return (s 19(8))"
    documentation = (
        "Days absent from hospital before returning. When the rate was already "
        "reduced under section 19(4), returning after 28 days or less keeps "
        "the reduced clause 3 rate (section 19(8)); a longer absence or no "
        "prior reduction restarts the 13-week threshold."
    )
    reference = NZS_ACT + "DLM114006.html"


class nz_super_hospital_funded_contracted_care(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "In funded contracted residential care (NZ Super s 19(5))"
    documentation = (
        "Whether the person is a resident assessed as requiring care whose "
        "contracted care services are paid for by a funder, exempting them "
        "from the section 19(4) hospital reduction under section 19(5)."
    )
    reference = NZS_ACT + "DLM114006.html"


class nz_super_hospital_has_dependent_child(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partnered hospital patient has a dependent child (s 19(2))"
    documentation = (
        "Whether a partnered patient has a dependent child, which exempts them "
        "from section 19(2). Also inferred automatically when the person's "
        "benefit unit includes a child under 18, unless the child is 16 or 17 "
        "and financially independent: marked is_financially_independent, or "
        "with an own Youth Payment or Young Parent Payment above $0 that covers "
        "more than half of the year's days at those ages."
    )
    reference = NZS_ACT + "DLM114006.html"


class nz_super_hospital_approved_weekly_rate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    quantity_type = QuantityType.STOCK
    label = "Chief executive approved weekly gross hospital rate (s 19(4A))"
    documentation = (
        "Gross weekly NZ Super rate approved by the chief executive under "
        "section 19(4A) having regard to personal financial circumstances. "
        "Sentinel -1 applies the statutory Schedule 1 Part 1 clause 3 rate."
    )
    reference = NZS_ACT + "DLM114006.html"
    unit = NZD


class nz_super_partner_hospital_reduced(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Partner is on a reduced s 19(4) hospital rate (s 19(7))"
    documentation = (
        "Optional override indicating the person's spouse or partner is a "
        "section 19(4) hospitalised patient with no dependent children when "
        "the partner is not modelled in the same benefit unit. Automatically "
        "inferred for linked partners in a two-adult benefit unit."
    )
    reference = NZS_ACT + "DLM114006.html"


class nz_super_saved_couple_rate_eligible(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Holds a saved non-qualifying-partner election (Sch 1AA cl 7)"
    documentation = (
        "Whether the person had a non-standard couple rate election in effect "
        "immediately before 9 November 2020 that has not been barred under "
        "Schedule 1AA clause 7(2). Automatically barred if the partner is "
        "entitled to NZ Super or a veteran's pension (clause 7(2)(a))."
    )
    reference = NZS_ACT + "DLM115004.html"


class nz_super_partner_entitled_to_super(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "Partner is entitled to NZ Super or a veteran's pension (Sch 1AA cl 7(2)(a))"
    )
    documentation = (
        "Whether the person's partner is entitled to NZ Superannuation or a "
        "veteran's pension, which bars the Schedule 1 Part 2 saved couple rate "
        "under Schedule 1AA clause 7(2)(a). Automatically inferred when a "
        "linked partner in the benefit unit receives NZ Super."
    )
    reference = NZS_ACT + "DLM115004.html"


class nz_super_saved_couple_pre_1991(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Had alternative couple rate before 1 October 1991 (Sch 1 Pt 2 cl 1(a))"
    documentation = (
        "Whether a Schedule 1AA clause 7 saved-rate recipient had the "
        "alternative rate before 1 October 1991, selecting the greater of the "
        "Schedule 1 Part 2 clause 1(a) and clause 1(b) gross weekly rates."
    )
    reference = NZS_ACT + "DLM115004.html"


class nz_super_saved_couple_weekly_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    default_value = -1.0
    quantity_type = QuantityType.STOCK
    label = "Couple weekly total income for saved-rate Income Test 3"
    documentation = (
        "Couple's weekly total income (excluding NZ Super itself under SSA "
        "Schedule 3 clause 8(1)(a)) assessed under Income Test 3 for Schedule 1 "
        "Part 2 saved couple rates. Sentinel -1 sums annual employment, "
        "self-employment, and investment income across the person and any "
        "linked partner in the benefit unit and divides by 52."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6784556.html"
    )
    unit = NZD


def _hospital_reduced_mask(person, period, parameters):
    """Return (eligible, has_partner, with_partner, partner_sum, hospital_reduced, over_13_weeks)."""
    receiving_super = np.asarray(
        entity_values(person, "receiving_nz_super", period), dtype=bool
    )
    age = np.asarray(entity_values(person, "age", period), dtype=np.float64)
    has_partner = np.asarray(entity_values(person, "has_partner", period), dtype=bool)
    p = parameters(period).gov.msd.superannuation.payment_rates
    sr = parameters(period).gov.msd.superannuation.special_rates

    with np.errstate(invalid="ignore"):
        eligible = receiving_super & (age >= float(p.eligibility.age_threshold))

    unit = person.benefit_unit
    adult = person.has_role(BenefitUnit.ADULT)
    household = person.household.members_entity_id

    def partner_sum(values):
        return unit.sum(values, role=BenefitUnit.ADULT) - values

    # Link partners only in a two-adult benefit unit where both are partnered
    # and in the same household (matching jobseeker_support; omitting
    # benefit_units puts unrelated households into one default benefit unit).
    with_partner = (
        adult
        & (unit.sum(adult, role=BenefitUnit.ADULT) == 2)
        & (unit.sum(has_partner, role=BenefitUnit.ADULT) == 2)
        & (partner_sum(household) == household)
    )

    with np.errstate(invalid="ignore"):
        unit_has_child = (
            unit.sum(
                (age < DEPENDENT_CHILD_AGE_LIMIT)
                & ~independent_from_16(person, period),
                role=BenefitUnit.CHILD,
            )
            > 0
        )
    has_dependent_child = np.asarray(
        entity_values(person, "nz_super_hospital_has_dependent_child", period),
        dtype=bool,
    ) | (adult & unit_has_child)

    funded_care = np.asarray(
        entity_values(person, "nz_super_hospital_funded_contracted_care", period),
        dtype=bool,
    )
    hospital_weeks = np.asarray(
        entity_values(person, "nz_super_hospital_weeks", period), dtype=np.float64
    )
    prior_reduction = np.asarray(
        entity_values(person, "nz_super_hospital_prior_reduction", period),
        dtype=bool,
    )
    absence_days = np.asarray(
        entity_values(person, "nz_super_hospital_absence_days", period),
        dtype=np.float64,
    )

    unaffected_weeks = float(sr.hospital.unaffected_weeks)
    continuity_days = float(sr.hospital.absence_continuity_days)

    with np.errstate(invalid="ignore"):
        over_threshold = hospital_weeks > unaffected_weeks
        returned_short_absence = (
            prior_reduction & (hospital_weeks > 0.0) & (absence_days <= continuity_days)
        )
    hospital_reduced = (
        eligible
        & (~has_partner | ~has_dependent_child)
        & ~funded_care
        & (over_threshold | returned_short_absence)
    )
    return (
        eligible,
        has_partner,
        with_partner,
        partner_sum,
        hospital_reduced,
        over_threshold,
    )


class nz_superannuation_hospital_net(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Annual after-tax NZ Super hospital rate (Sch 1 Pt 1 cl 3)"
    documentation = (
        "Annual after-tax amount (52 times the Schedule 1 Part 1 clause 3 "
        "after-tax weekly rate under tax code M) for a recipient whose NZ "
        "Super is reduced to the statutory hospital rate under section 19(4) "
        "without a section 19(4A) override."
    )
    reference = (NZS_ACT + "DLM114006.html", NZS_ACT + "DLM115004.html")
    unit = NZD

    def formula(person, period, parameters):
        _, _, _, _, hospital_reduced, _ = _hospital_reduced_mask(
            person, period, parameters
        )
        approved = np.asarray(
            entity_values(person, "nz_super_hospital_approved_weekly_rate", period),
            dtype=np.float64,
        )
        sr = parameters(period).gov.msd.superannuation.special_rates
        net_annual = float(sr.hospital.reduced_weekly_net_rate) * WEEKS_IN_YEAR
        with np.errstate(invalid="ignore"):
            has_approved = hospital_reduced & np.isfinite(approved) & (approved >= 0.0)
            on_statutory_cl3 = hospital_reduced & ~has_approved
        return where(on_statutory_cl3, net_annual, 0.0)


def saved_couple_status(person, period, hospital_status):
    """Return the care and saved award masks in statutory priority order."""
    eligible, has_partner, with_partner, partner_sum, hospital_reduced, _ = (
        hospital_status
    )
    # 2. Sections 17-18 partner in long-term residential care.
    partner_in_care = np.asarray(
        entity_values(person, "nz_super_partner_in_long_term_residential_care", period),
        dtype=bool,
    )
    in_care = np.asarray(
        entity_values(person, "nz_super_in_long_term_residential_care", period),
        dtype=bool,
    )
    care_partner = (
        eligible & ~hospital_reduced & has_partner & partner_in_care & ~in_care
    )

    # 3. Schedule 1 Part 2 clause 1 saved couple rate (Sch 1AA cl 7).
    saved_eligible = np.asarray(
        entity_values(person, "nz_super_saved_couple_rate_eligible", period),
        dtype=bool,
    )
    receiving_vp = np.asarray(
        entity_values(person, "receiving_veterans_pension", period), dtype=bool
    )
    partner_entitled = np.asarray(
        entity_values(person, "nz_super_partner_entitled_to_super", period),
        dtype=bool,
    ) | (with_partner & (partner_sum(eligible | receiving_vp) > 0))
    saved_active = (
        eligible
        & ~hospital_reduced
        & ~care_partner
        & has_partner
        & saved_eligible
        & ~partner_entitled
    )
    return care_partner, saved_active


class nz_superannuation(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "New Zealand Superannuation"
    documentation = (
        "Annualised gross rate for a full-year NZ Super recipient: 52 "
        "times the weekly rate in force on the period's start date. A bare year "
        "N starts on 1 January N and stands for the tax year ending on 31 March "
        "N. A period such as year:2025-04 starts on the date it names, so one "
        "that spans 1 April keeps the earlier rate. Rates change on 1 April, so "
        "with the same inputs 2026 and year:2025-04 give the same amount, unless "
        "a reform gives a rate or the age threshold different values on those "
        "two start dates. The rates start on 1 April 2022, so the first bare "
        "year is 2023. A period that starts before 1 April 2022 raises an error. "
        "Applies section 19 hospital rates first (grossing up the Schedule 1 "
        "Part 1 clause 3 after-tax weekly amount on the annual personal income "
        "tax schedule so after-tax income equals the statutory net rate, while "
        "exposing the net amount in nz_superannuation_hospital_net; capping "
        "payments under section 19(9) by reducing any section 19(4A) award "
        "first and then the partner's section 19(7) increase), then sections "
        "17-18 long-term residential care partner rates, then Schedule 1 Part "
        "2 saved couple rates after Income Test 3 (split 50/50 between the "
        "qualifying recipient and linked partner under Social Security "
        "Regulations 2018 regulation 191), then ordinary Schedule 1 Part 1 "
        "clause 1 rates."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2001/84/en/latest/sections/DLM115004/",
        NZS_ACT + "DLM114003.html",
        NZS_ACT + "DLM114004.html",
        NZS_ACT + "DLM114006.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        hospital_status = _hospital_reduced_mask(person, period, parameters)
        (
            eligible,
            has_partner,
            with_partner,
            partner_sum,
            hospital_reduced,
            over_13_weeks,
        ) = hospital_status
        living_alone = np.asarray(
            entity_values(person, "living_alone", period), dtype=bool
        )
        p = parameters(period).gov.msd.superannuation.payment_rates
        sr = parameters(period).gov.msd.superannuation.special_rates

        single_rate = where(
            living_alone,
            float(p.rates.single_living_alone),
            float(p.rates.single_sharing),
        )
        couple_each = float(p.rates.couple_each)
        ordinary_rate = where(has_partner, couple_each, single_rate)

        # 1. Section 19 hospital rate (takes precedence over ss 17-18 per s 17(4)).
        approved_weekly = np.asarray(
            entity_values(person, "nz_super_hospital_approved_weekly_rate", period),
            dtype=np.float64,
        )
        with np.errstate(invalid="ignore"):
            has_approved = (
                hospital_reduced
                & np.isfinite(approved_weekly)
                & (approved_weekly >= 0.0)
            )

        cl3_gross_weekly = 0.0
        if np.any(hospital_reduced):
            schedule = parameters(period).gov.ird.income_tax.schedule
            if not isinstance(schedule, MarginalRateTaxScale):
                raise TypeError(
                    "The clause 3 hospital gross-up requires a marginal-rate "
                    f"income tax schedule, got {type(schedule).__name__}."
                )
            net_annual = float(sr.hospital.reduced_weekly_net_rate) * WEEKS_IN_YEAR
            gross_annual = net_annual + float(
                grossed_up_tax(np.array([net_annual]), schedule)[0]
            )
            cl3_gross_weekly = gross_annual / WEEKS_IN_YEAR

        hospital_weekly = where(has_approved, approved_weekly, cl3_gross_weekly)

        care_partner, saved_active = saved_couple_status(
            person, period, hospital_status
        )
        saved_weekly = np.zeros(person.count, dtype=np.float64)
        if np.any(saved_active):
            pre_1991 = np.asarray(
                entity_values(person, "nz_super_saved_couple_pre_1991", period),
                dtype=bool,
            )
            cl1a = float(sr.saved_couple.pre_1991_alternative)
            cl1b = float(sr.saved_couple.other)
            saved_gross = where(pre_1991, max(cl1a, cl1b), cl1b)

            raw_income = np.asarray(
                entity_values(person, "nz_super_saved_couple_weekly_income", period),
                dtype=np.float64,
            )
            with np.errstate(invalid="ignore"):
                has_explicit_income = np.isfinite(raw_income) & (raw_income >= 0.0)
            if np.all(has_explicit_income[saved_active]):
                derived_weekly = np.zeros(person.count, dtype=np.float64)
            else:
                own_annual = sum_currency_float64(
                    person,
                    (
                        "employment_income",
                        "self_employment_income",
                        "investment_income",
                    ),
                    period,
                )
                with np.errstate(invalid="ignore"):
                    derived_weekly = (
                        own_annual + where(with_partner, partner_sum(own_annual), 0.0)
                    ) / WEEKS_IN_YEAR
            with np.errstate(invalid="ignore"):
                couple_weekly_income = where(
                    has_explicit_income, raw_income, derived_weekly
                )
                floored_income = np.floor(np.maximum(0.0, couple_weekly_income))
            reduction = sr.saved_couple.income_test_3.calc(floored_income)
            saved_weekly = np.fmax(0.0, saved_gross - reduction)

        # 4. Section 19(7)-(7C) partner increase while spouse is hospitalised >13w.
        # Section 19(7C) bars the increase whenever the partner has also been in
        # hospital for more than 13 weeks (even if exempt under s 19(5)).
        partner_hospital_reduced = np.asarray(
            entity_values(person, "nz_super_partner_hospital_reduced", period),
            dtype=bool,
        ) | (with_partner & (partner_sum(hospital_reduced) > 0))
        partner_increase_eligible = (
            eligible
            & has_partner
            & ~hospital_reduced
            & ~over_13_weeks
            & ~care_partner
            & ~saved_active
            & partner_hospital_reduced
        )
        partner_increase = float(p.rates.single_living_alone) - couple_each

        # Under Social Security Regulations 2018 reg 191, a Schedule 1 Part 2
        # saved couple award is paid half to the qualifying recipient and half
        # to their partner (each taxable in the recipient's own hands).
        saved_partner_share = where(saved_active, saved_weekly / 2.0, 0.0)
        saved_from_partner = where(
            with_partner & ~eligible, partner_sum(saved_partner_share), 0.0
        )

        weekly = where(
            hospital_reduced,
            hospital_weekly,
            where(
                care_partner,
                single_rate,
                where(
                    saved_active,
                    saved_weekly - saved_partner_share,
                    where(
                        partner_increase_eligible,
                        couple_each + partner_increase,
                        ordinary_rate,
                    ),
                ),
            ),
        )
        weekly = where(eligible, weekly, 0.0) + saved_from_partner

        # 5. Section 19(9) cap: hospitalisation cannot leave a single person or
        # couple with more than they would otherwise get.
        partner_any_hosp = with_partner & (partner_sum(hospital_reduced) > 0)
        unlinked_hosp = hospital_reduced & ~with_partner
        weekly = where(
            unlinked_hosp,
            np.minimum(weekly, ordinary_rate),
            weekly,
        )
        couple_hosp_link = with_partner & (hospital_reduced | partner_any_hosp)
        if np.any(couple_hosp_link):
            combined = weekly + partner_sum(weekly)
            ordinary_combined = where(eligible, ordinary_rate, 0.0) + partner_sum(
                where(eligible, ordinary_rate, 0.0)
            )
            excess = np.fmax(0.0, combined - ordinary_combined)
            both_hosp = hospital_reduced & partner_any_hosp
            patient_headroom = np.fmax(0.0, weekly - cl3_gross_weekly)
            total_headroom = patient_headroom + partner_sum(patient_headroom)
            with np.errstate(divide="ignore", invalid="ignore"):
                both_trim = where(
                    total_headroom > 0.0,
                    excess * (patient_headroom / total_headroom),
                    0.0,
                )
            single_patient_trim = np.minimum(excess, patient_headroom)
            patient_trim = where(both_hosp, both_trim, single_patient_trim)
            partner_trim = np.fmax(0.0, excess - partner_sum(patient_trim))
            weekly = where(
                couple_hosp_link & hospital_reduced,
                weekly - patient_trim,
                where(
                    couple_hosp_link & partner_increase_eligible,
                    np.fmax(ordinary_rate, weekly - partner_trim),
                    weekly,
                ),
            )

        return weekly * WEEKS_IN_YEAR

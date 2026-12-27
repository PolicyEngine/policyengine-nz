"""Regulation 17 base rates for Accommodation Supplement."""

from datetime import date

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import (
    NZD,
    WEEKS_IN_YEAR,
    YEAR,
    BenefitUnit,
    Enum,
    Person,
    Variable,
    np,
    where,
)
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    dependent_child_age_and_status,
    has_explicit_input,
    partner_jobseeker_awards,
    partner_value,
    partnered_jobseeker_rates,
    regulation_community_spouse,
    schedule_4_child_counts,
)
from policyengine_nz.variables.gov.msd.superannuation.nz_superannuation import (
    _hospital_reduced_mask,
    saved_couple_status,
)
from policyengine_nz.working_for_families import entity_values


class AccommodationSupplementBeneficiaryStatus(Enum):
    AUTOMATIC = "Determined from modelled benefit payments"
    BENEFICIARY = "Paid a qualifying benefit"
    NON_BENEFICIARY = "Not paid a qualifying benefit"


class accommodation_supplement_beneficiary_status(Variable):
    value_type = Enum
    possible_values = AccommodationSupplementBeneficiaryStatus
    default_value = AccommodationSupplementBeneficiaryStatus.AUTOMATIC
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Override for whether the applicant is being paid a benefit"
    documentation = (
        "Set for an unmodelled main benefit (such as an emergency benefit) or "
        "to override status per person in a mixed population. AUTOMATIC infers "
        "status from modelled benefits, including Sole Parent Support, "
        "Supported Living Payment, Youth Payment and Young Parent Payment."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/sections/LMS96264/"


class accommodation_supplement_is_beneficiary(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = (
        "Applicant is being paid a benefit under Accommodation Supplement regulation 17"
    )
    documentation = (
        "Uses accommodation_supplement_beneficiary_status when set, and "
        "otherwise counts a positive Jobseeker Support, Sole Parent Support, "
        "Supported Living Payment, Youth Payment, Young Parent Payment or NZ "
        "Super payment, or receipt of a "
        "veteran's pension. For Jobseeker Support, set "
        "jobseeker_weekly_assessable_income on the benefit unit to assess the "
        "actual payment after its own income test. Supply "
        "accommodation_supplement_beneficiary_status and "
        "accommodation_supplement_assessed_weekly_base_rate for an unmodelled "
        "main benefit (or set this flag and "
        "accommodation_supplement_weekly_base_rate directly for an entire run)."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/sections/LMS96264/"

    def formula(person, period, parameters):
        status = entity_values(
            person, "accommodation_supplement_beneficiary_status", period
        )
        options = status.possible_values
        return status == options.BENEFICIARY

    def formula_2022_04_01(person, period, parameters):
        status = entity_values(
            person, "accommodation_supplement_beneficiary_status", period
        )
        options = status.possible_values
        automatic = (
            (entity_values(person, "jobseeker_support", period) > 0)
            | (entity_values(person, "sole_parent_support", period) > 0)
            | (entity_values(person, "supported_living_payment", period) > 0)
            | (entity_values(person, "youth_payment", period) > 0)
            | (entity_values(person, "young_parent_payment", period) > 0)
            | (entity_values(person, "nz_superannuation", period) > 0)
            | entity_values(person, "receiving_veterans_pension", period)
        )
        return where(
            status == options.AUTOMATIC,
            automatic,
            status == options.BENEFICIARY,
        )


class accommodation_supplement_assessed_weekly_base_rate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1
    unit = NZD
    label = "Assessed weekly base rate override under regulation 17"
    documentation = (
        "Supply for an individual when mixing assessed base rates and "
        "modelled base rates in the same simulation, or for dates before "
        "April 2022. Leave at -1 to calculate the base rate from the "
        "model's benefit rules."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/sections/LMS96264/"


class accommodation_supplement_weekly_base_rate(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    default_value = -1
    unit = NZD
    label = "Applicant's assessed weekly base rate under regulation 17"
    documentation = (
        "Uses accommodation_supplement_assessed_weekly_base_rate when at least "
        "0, and otherwise uses the maximum Jobseeker Support, Sole Parent "
        "Support or after-tax NZ Super rates from April 2022, or Supported Living "
        "Payment, Youth Payment or Young Parent Payment rates from April 2026, "
        "plus the maximum annual eldest-child "
        "Family Tax Credit divided by 52 where applicable. A single Jobseeker "
        "beneficiary "
        "under 25 uses the rate at age 25, while a single non-beneficiary uses "
        "the appropriate Jobseeker rate including clause 1(a) under age 20 "
        "with a parent. A single person on a Youth Payment also uses the "
        "Jobseeker rate at age 25 (paragraph (a)), because nobody of 25 can have "
        "a Youth Payment. Keeping the $324.50 of the Youth Payment instead "
        "would add $8.41 a week for a renter in 2026-27, before rounding. For a "
        "Young Parent Payment, link the child or count it in "
        "accommodation_supplement_dependent_children, so that the Family Tax "
        "Credit counts too. Paragraphs (b), (f) and (h)(ii) omit the words 'if "
        "any' and always include the under-16 eldest-child Family Tax Credit "
        "benchmark rate for an applicant with a dependent child; paragraph "
        "(d)(ii) adds it for a partnered beneficiary only if the benefit unit "
        "has an under-16 eldest dependent child (or, if only a child count is "
        "supplied, assumes a child under 16). Link partners as adults in one "
        "benefit unit and supply child ages through its child role. Supply "
        "accommodation_supplement_assessed_weekly_base_rate (or set this "
        "variable directly for an entire run) for earlier dates, veteran's "
        "pension, other unmodelled benefits, a partner whose rate must be "
        "assessed under regulation 17(2)(e), or circumstances the model "
        "cannot infer. An unassessed (-1) amount gives a supplement of zero, as "
        "does a NaN amount, which only a calculation can supply since Core "
        "refuses NaN in a numeric input. "
        "Regulation 17 says before any abatement or deduction. Counting tax "
        "as a deduction implies the gross Schedule 1 rate. We read deduction "
        "as other deductions and use code M after tax, like the net main "
        "benefits under section 350. Only this matches Work and Income's "
        "rent thresholds, including $139 for someone living alone with wages. "
        "From 1 April 2026 through 31 March 2027, maximum weekly increases "
        "before rounding (rent, homeowner) are $16.14 and $19.37 living "
        "alone, $14.55 and $17.46 sharing, $22.79 and $27.34 for two "
        "recipients, and $30.14 and $36.17 for a saved couple since October "
        "1991. With no linked partner, counting the full saved award instead "
        "of one gross share can reduce rent support by $55.99 or $63.34 "
        "for the pre-1991 alternative."
    )
    reference = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2018/202/en/latest/sections/LMS96264/"

    def formula(person, period, parameters):
        return entity_values(
            person, "accommodation_supplement_assessed_weekly_base_rate", period
        )

    def formula_2022_04_01(person, period, parameters):
        p = parameters(period).gov
        jobseeker = p.msd.jobseeker.payment_rates.rates
        super_rates = p.msd.superannuation.after_tax_rates
        status = entity_values(
            person, "accommodation_supplement_beneficiary_status", period
        )
        beneficiary = entity_values(
            person, "accommodation_supplement_is_beneficiary", period
        )
        direct_non_beneficiary = (
            ~beneficiary
            if has_explicit_input(
                person, "accommodation_supplement_is_beneficiary", period
            )
            else False
        )
        explicit_non_beneficiary = (
            status == status.possible_values.NON_BENEFICIARY
        ) | direct_non_beneficiary
        jobseeker_paid = (
            entity_values(person, "jobseeker_support", period) > 0
        ) & beneficiary
        sps_paid = (
            entity_values(person, "sole_parent_support", period) > 0
        ) & beneficiary
        slp_paid = (
            entity_values(person, "supported_living_payment", period) > 0
        ) & beneficiary
        youth_paid = (
            (entity_values(person, "youth_payment", period) > 0)
            | (entity_values(person, "young_parent_payment", period) > 0)
        ) & beneficiary
        super_paid = (
            entity_values(person, "nz_superannuation", period) > 0
        ) & beneficiary
        partnered = entity_values(
            person, "accommodation_supplement_is_partnered", period
        )
        partnered_for_rate = partnered & ~regulation_community_spouse(
            person, period, parameters
        )
        partnered_beneficiary = partnered_for_rate & beneficiary
        sole_parent = entity_values(person, "is_sole_parent", period)
        included, excluded = schedule_4_child_counts(
            person, period, partnered_beneficiary
        )
        has_children = included > 0
        youngest_14 = entity_values(
            person, "jobseeker_youngest_child_14_or_over", period
        )
        sole_parent_rate = where(
            youngest_14,
            jobseeker.single_youngest_child_14_or_over,
            jobseeker.sole_parent,
        )

        # Regulation 17(2)(a) substitutes the age-25 rate for single beneficiaries,
        # whereas 17(2)(f) uses the actual Jobseeker rate including clause 1(a).
        ages = entity_values(person, "age", period)
        transfer = (
            entity_values(person, "jobseeker_2013_transfer", period) & jobseeker_paid
        )
        under_20_with_parent = (
            ~beneficiary
            & (ages < 20)
            & entity_values(person, "jobseeker_lives_with_parent", period)
        )
        non_beneficiary_parent_rate = where(
            under_20_with_parent & ~youngest_14,
            jobseeker.single_under_20_living_with_parent,
            sole_parent_rate,
        )
        single_jobseeker = where(
            has_children,
            where(beneficiary, sole_parent_rate, non_beneficiary_parent_rate),
            where(transfer, jobseeker.single_2013_transfer, jobseeker.single_25_plus),
        )
        living_alone = entity_values(person, "living_alone", period)
        single_super = where(
            living_alone, super_rates.single_living_alone, super_rates.single_sharing
        )
        sps_weekly = float(p.msd.sole_parent_support.payment_rates.rates.weekly)
        if period.start.date >= date(2026, 4, 1) and (
            np.any(slp_paid) or np.any(partner_value(person, slp_paid.astype(int)) > 0)
        ):
            from policyengine_nz.variables.gov.msd.supported_living_payment.supported_living_payment import (
                slp_regulation_17_weekly_rate,
            )

            slp_weekly = slp_regulation_17_weekly_rate(person, period, parameters)
        else:
            slp_weekly = np.zeros(person.count, dtype=np.float64)
        if period.start.date >= date(2026, 4, 1) and np.any(youth_paid):
            from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
                youth_payment_regulation_17_weekly_rate,
            )

            youth_weekly = youth_payment_regulation_17_weekly_rate(
                person, period, parameters, partnered_for_rate
            )
        else:
            youth_weekly = np.zeros(person.count, dtype=np.float64)
        # Nobody has two main benefits (section 18), so one amount carries
        # these three.
        scheduled_weekly = where(
            slp_paid & (slp_weekly > 0),
            slp_weekly,
            where(youth_paid, youth_weekly, 0.0),
        )
        scheduled_paid = scheduled_weekly > 0
        single_rate = where(
            super_paid,
            single_super,
            where(
                scheduled_paid,
                scheduled_weekly,
                where(sps_paid, sps_weekly, single_jobseeker),
            ),
        )

        # Clauses 1(g) and (h) are individual rates, while 1(j) covers both
        # shares of one award. Regulation 17(2)(h) assumes Jobseeker rates.
        partner_main, partner_super = partner_jobseeker_awards(
            person, period, parameters
        )
        clause_g, clause_h, clause_j = partnered_jobseeker_rates(
            jobseeker, has_children
        )
        partner_jobseeker_paid = partner_value(person, jobseeker_paid.astype(int)) > 0
        partner_sps_paid = partner_value(person, sps_paid.astype(int)) > 0
        partner_scheduled_paid = partner_value(person, scheduled_paid.astype(int)) > 0
        partner_scheduled_rate = partner_value(person, scheduled_weekly)
        partner_super_paid = partner_value(person, super_paid.astype(int)) > 0
        # Clause 6 changes only that adult's rate. Regulation 17(2)(d)
        # includes each paid partner's own maximum before abatement.
        clause_6 = sole_parent & has_children
        individual_jobseeker_rate = where(
            clause_6,
            sole_parent_rate,
            where(partner_super & ~partner_main, clause_h, clause_g),
        )
        partner_jobseeker_paid_rate = partner_value(
            person, where(jobseeker_paid, individual_jobseeker_rate, 0.0)
        )
        partnered_jobseeker = where(
            partner_main,
            clause_g
            + partner_jobseeker_paid_rate
            + sps_weekly * partner_sps_paid
            + partner_scheduled_rate,
            where(
                partner_super,
                clause_h + super_rates.couple_each * partner_super_paid,
                where(
                    partner_sps_paid,
                    clause_g + sps_weekly,
                    clause_j,
                ),
            ),
        )
        partnered_jobseeker = where(
            clause_6,
            sole_parent_rate
            + partner_jobseeker_paid_rate
            + sps_weekly * partner_sps_paid
            + partner_scheduled_rate
            + super_rates.couple_each * partner_super_paid,
            partnered_jobseeker,
        )
        partnered_sps = (
            sps_weekly * (1 + partner_sps_paid)
            + partner_jobseeker_paid_rate
            + partner_scheduled_rate
            + super_rates.couple_each * partner_super_paid
        )
        partnered_scheduled = (
            scheduled_weekly
            + partner_scheduled_rate
            + partner_jobseeker_paid_rate
            + sps_weekly * partner_sps_paid
            + super_rates.couple_each * partner_super_paid
        )
        # Regulation 191 splits one saved award between the adults. Count
        # its full maximum once, including when only the grantee is modelled.
        _, saved_active = saved_couple_status(
            person, period, _hospital_reduced_mask(person, period, parameters)
        )
        pre_1991 = entity_values(person, "nz_super_saved_couple_pre_1991", period)
        saved_total = where(
            saved_active & pre_1991,
            max(super_rates.saved_couple_pre_1991, super_rates.saved_couple),
            super_rates.saved_couple,
        )
        saved_total = where(saved_active, saved_total, 0.0)
        saved_total = saved_total + partner_value(person, saved_total)
        partnered_super = (
            where(
                saved_total > 0,
                saved_total,
                super_rates.couple_each * (1 + partner_super_paid),
            )
            + partner_jobseeker_paid_rate
            + sps_weekly * partner_sps_paid
            + partner_scheduled_rate
        )
        couple_rate = where(
            super_paid,
            partnered_super,
            where(
                scheduled_paid,
                partnered_scheduled,
                where(
                    sps_paid,
                    partnered_sps,
                    where(jobseeker_paid, partnered_jobseeker, clause_j),
                ),
            ),
        )
        base_rate = where(partnered_for_rate, couple_rate, single_rate)

        # Regulation 17(2)(d)(ii) qualifies the eldest under-16 child with
        # "if any", unlike paragraphs (b), (f) and (h)(ii), which add the
        # under-16 Family Tax Credit benchmark whenever there is a child. With
        # only a child count, assume a child under 16.
        unit = person.benefit_unit
        dependent = dependent_child_age_and_status(person, period)
        linked_under_18 = unit.sum(dependent, role=BenefitUnit.CHILD)
        included_16_to_17 = (ages >= 16) & dependent & (excluded == 0)
        has_child_16_to_17 = (
            unit.sum(included_16_to_17, role=BenefitUnit.CHILD) > 0
        ) & (linked_under_18 > excluded)
        add_ftc = has_children & ~(partnered_beneficiary & has_child_16_to_17)
        ftc = p.ird.working_for_families.family_tax_credit_rates.rates.eldest_child

        # An assessed override can supply rates outside the model's coverage.
        # When a partner is explicitly marked NON_BENEFICIARY (or supplied as
        # not a beneficiary), their addend is known to be zero rather than unknown.
        sps_min_age = float(
            p.msd.sole_parent_support.payment_rates.eligibility.minimum_age
        )
        partner_sps_grant = (
            partner_value(
                person,
                (
                    entity_values(person, "receiving_sole_parent_support", period)
                    & (ages >= sps_min_age)
                ).astype(int),
            )
            > 0
        )
        partner_on_other_benefit = (
            (partner_value(person, beneficiary.astype(int)) > 0)
            & ~partner_jobseeker_paid
            & ~partner_sps_paid
            & ~partner_scheduled_paid
            & ~partner_super_paid
        )
        partner_explicit_non_beneficiary = (
            partner_value(person, explicit_non_beneficiary.astype(int)) > 0
        )
        unknown_benefit = beneficiary & ~(
            jobseeker_paid | sps_paid | scheduled_paid | super_paid
        )
        unknown_partner_rate = (
            partnered_for_rate
            & beneficiary
            & (
                partner_on_other_benefit
                | (
                    jobseeker_paid
                    & partner_main
                    & ~partner_jobseeker_paid
                    & ~partner_sps_paid
                    & ~partner_scheduled_paid
                    & ~partner_sps_grant
                    & ~partner_explicit_non_beneficiary
                )
                | (
                    jobseeker_paid
                    & partner_super
                    & ~partner_main
                    & ~partner_super_paid
                    & ~partner_explicit_non_beneficiary
                )
            )
        )
        assessed = entity_values(
            person, "accommodation_supplement_assessed_weekly_base_rate", period
        )
        calculated = where(
            unknown_benefit | unknown_partner_rate,
            -1,
            base_rate + where(add_ftc, ftc / WEEKS_IN_YEAR, 0),
        )
        return where(assessed >= 0, assessed, calculated)

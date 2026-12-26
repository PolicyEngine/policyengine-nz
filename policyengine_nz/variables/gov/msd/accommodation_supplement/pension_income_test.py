"""Social Security Act 2018 section 67(e) Accommodation Supplement exclusion."""

from policyengine_core.variables import QuantityType

from policyengine_nz.model_api import YEAR, Person, Variable, max_, np, select
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    jobseeker_child_override,
    regulation_community_spouse,
    relevant_weekly_income,
    total_dependent_children,
)
from policyengine_nz.working_for_families import entity_values


class receiving_veterans_pension(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Person receives a veteran's pension"
    documentation = (
        "Set for the person receiving their own veteran's pension. The model "
        "uses receipt for regulations 17 and 18 and section 67(e). Supply the "
        "assessed Accommodation Supplement base rate for the pension."
    )
    reference = "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6783256/"


class accommodation_supplement_is_excluded_by_pension_income(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    quantity_type = QuantityType.STOCK
    label = "Applicant is excluded by the Accommodation Supplement pension income limit"
    documentation = (
        "Section 67(e) excludes an applicant who receives NZ Super or a "
        "veteran's pension if their relevant weekly income exceeds their "
        "Schedule 5 Part 2 limit. The applicant's own "
        "income and single-person limit apply to a community spouse under "
        "clause 9A, subject to the 2022 transitional rules. The model supplies "
        "limits from April 2025. Supply the assessed exclusion for earlier dates."
    )
    reference = [
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6783256/",
        "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/DLM6784893/",
    ]

    def formula_2025_04_01(person, period, parameters):
        limits = parameters(
            period
        ).gov.msd.accommodation_supplement.pension_income_limits
        partnered = entity_values(
            person, "accommodation_supplement_is_partnered", period
        )
        community_spouse = regulation_community_spouse(person, period, parameters)
        outside = entity_values(
            person, "accommodation_supplement_outside_2022_amendment", period
        )
        partnered_for_limit = partnered & ~(community_spouse & ~outside)
        children = max_(
            total_dependent_children(person, period),
            (
                entity_values(person, "is_sole_parent", period)
                | jobseeker_child_override(person, period)
            ).astype(int),
        )
        age = entity_values(person, "age", period)
        limit = select(
            [
                partnered_for_limit,
                children > 1,
                children == 1,
                (age == 16) | (age == 17),
            ],
            [
                limits.partnered,
                limits.sole_parent_multiple_children,
                limits.sole_parent_one_child,
                limits.single_16_or_17,
            ],
            default=limits.single,
        )
        pension = (
            entity_values(person, "nz_superannuation", period) > 0
        ) | entity_values(person, "receiving_veterans_pension", period)
        income = relevant_weekly_income(person, period, partnered_for_limit)
        # Allow only float64 conversion error at equality (annual / 52), so any
        # distinguishable float32 increment above the limit still excludes.
        at_limit = np.isclose(income, limit, rtol=1e-12, atol=0)
        return pension & (income > limit) & ~at_limit

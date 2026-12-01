"""Number of Working for Families children in a family."""

from policyengine_nz.model_api import *

from policyengine_nz.working_for_families import entity_values, family_sum


class num_children(Variable):
    value_type = int
    entity = Family
    definition_period = YEAR
    label = "Number of children"
    documentation = (
        "Number of family members who count as a Working for Families child "
        "on at least one day of the tax year, including children for whom a "
        "care payment is made. No credit reads it: the credits count children "
        "by day from each person's role, age, dates and statuses, so setting "
        "num_children or is_child changes no credit."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html"
    )

    def formula(family, period, parameters):
        start = entity_values(family.members, "wff_child_start_day", period)
        end = entity_values(family.members, "wff_child_end_day", period)
        return family_sum(family, end > start)

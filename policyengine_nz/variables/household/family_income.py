"""Family scheme income for the Working for Families income tests."""

from policyengine_nz.model_api import *

from policyengine_nz.working_for_families import caregivers, daily_values, tax_year_days


class family_scheme_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Family scheme income from modelled sources"
    documentation = (
        "Employment income, plus self-employment and investment income each "
        "floored at zero. Section MB 3(2) ignores an activity that makes a "
        "net loss, and the model treats each modelled source as one activity, "
        "so a loss cannot offset other income or a partner's income. Main "
        "benefits, NZ Superannuation and other family scheme income are not "
        "yet included."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518454.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518463.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        return (
            person("employment_income", period)
            + max_(0, person("self_employment_income", period))
            + max_(0, person("investment_income", period))
        )


class family_income(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Family income"
    documentation = (
        "Family scheme income of the caregivers (members in the parent role "
        "who are not counted as children), plus, for each child, the child's "
        "investment income over the section MB 11 exemption. The model "
        "assumes each child has one principal caregiver."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518553.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM3661995.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        members = family.members
        caregiver = caregivers(family, period, Family.PARENT)
        own = family.sum(where(caregiver, members("family_scheme_income", period), 0))
        p = parameters.gov.ird.working_for_families.family_scheme_income
        exemption = daily_values(
            p.child_passive_income_exemption, tax_year_days(period)[:1]
        )[0]
        is_child = members("wff_child_end_day", period) > members(
            "wff_child_start_day", period
        )
        child_amount = max_(0, members("investment_income", period) - exemption)
        return own + family.sum(where(is_child, child_amount, 0))

"""Family scheme income for the Working for Families income tests."""

from policyengine_nz.model_api import *

from policyengine_nz.working_for_families import (
    caregivers,
    cents,
    daily_values,
    tax_year_days,
)


class self_employment_activity_losses(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Net losses of separate businesses deducted in self-employment income"
    documentation = (
        "Section MB 3(2) ignores each separate business that makes a net loss. "
        "When self_employment_income nets such a loss against another "
        "business, give the total of those losses here, as a positive amount, "
        "and family scheme income adds it back."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518463.html"
    )
    unit = NZD


class investment_activity_losses(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Net losses of separate investments deducted in investment income"
    documentation = (
        "Section MB 3(2) ignores each separate investment activity that makes "
        "a net loss. When investment_income nets such a loss against another "
        "activity, give the total of those losses here, as a positive amount, "
        "and family scheme income adds it back."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518463.html"
    )
    unit = NZD


class family_scheme_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Family scheme income from modelled sources"
    documentation = (
        "Employment income, plus self-employment and investment income each "
        "floored at zero, each rounded to cents. Section MB 3(2) ignores an "
        "activity that makes a net loss, so a loss cannot offset other income "
        "or a partner's income. The model treats a person's self-employment as "
        "one activity and their investments as another, unless "
        "self_employment_activity_losses or investment_activity_losses gives "
        "the losses of separate activities. Main benefits, NZ Superannuation "
        "and other family scheme income are not yet included."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518454.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518463.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        def amount(name):
            return cents(person(name, period))

        business = amount("self_employment_income") + max_(
            0, amount("self_employment_activity_losses")
        )
        investment = amount("investment_income") + max_(
            0, amount("investment_activity_losses")
        )
        return amount("employment_income") + max_(0, business) + max_(0, investment)


class family_income(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Family income"
    documentation = (
        "Family scheme income of the caregivers (members in the parent role "
        "who are not counted as children), plus, for each child, the child's "
        "investment income over the section MB 11 exemption. The model "
        "assumes each child has one principal caregiver, and a child's income "
        "does not count in a family with no caregiver. Amounts add in cents. "
        "A stored 32-bit amount keeps its cents below $131,072; above that, "
        "the total can be a few cents out, which can move the abatement by one "
        "complete dollar."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518553.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM3661995.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        members = family.members
        caregiver = caregivers(family, period, Family.PARENT)
        scheme_income = cents(members("family_scheme_income", period))
        own = family.sum(where(caregiver, scheme_income, 0))
        p = parameters.gov.ird.working_for_families.family_scheme_income
        exemption = daily_values(
            p.child_passive_income_exemption, tax_year_days(period)[:1]
        )[0]
        is_child = members("wff_child_end_day", period) > members(
            "wff_child_start_day", period
        )
        child_amount = max_(0, cents(members("investment_income", period)) - exemption)
        children = family.sum(where(is_child, child_amount, 0))
        return own + where(family.any(caregiver), children, 0)

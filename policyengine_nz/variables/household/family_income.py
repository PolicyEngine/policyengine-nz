"""Family scheme income for the Working for Families income tests."""

from policyengine_nz.model_api import *

from policyengine_nz.working_for_families import (
    caregivers,
    cents,
    daily_values,
    family_any,
    family_sum,
    tax_year_days,
)

MB_11 = "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM3661995.html"


def child_passive_income(family, period, parameters, care_payment):
    """Section MB 11: each child's investment income over the exemption.

    Count the children with a care payment (care_payment=True) or the others,
    in a family with a caregiver.
    """
    members = family.members
    p = parameters.gov.ird.working_for_families.family_scheme_income
    exemption = daily_values(
        p.child_passive_income_exemption, tax_year_days(period)[:1]
    )[0]
    is_child = members("wff_child_end_day", period) > members(
        "wff_child_start_day", period
    )
    counted = is_child & (members("wff_care_payment_child", period) == care_payment)
    amount = max_(0, cents(members("investment_income", period)) - exemption)
    has_caregiver = family_any(family, caregivers(family, period, Family.PARENT))
    total = family_sum(family, where(counted, amount, 0))
    return where(has_caregiver, total, 0)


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
        "investment income over the section MB 11 exemption. A child for whom "
        "a care payment is made is not a dependent child for the Family Tax "
        "Credit and In-Work Tax Credit (section YA 1), so their income counts "
        "only in best_start_family_income. The model assumes each child has "
        "one principal caregiver, and a child's income does not count in a "
        "family with no caregiver. Amounts add in cents. Every input "
        "and every person's or family's total is stored in 32 bits, which keeps "
        "a whole number of cents between -$131,072 and $131,072. A larger input "
        "or total can be out by a cent or more, and the error grows with the "
        "amount, to $2 or more above $33,554,432, even where larger inputs "
        "cancel to a small total. The abatement can then count one or more "
        "complete dollars too many or too few, and a $1 rise can change it by "
        "none or by several."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518553.html",
        MB_11,
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        caregiver = caregivers(family, period, Family.PARENT)
        scheme_income = cents(family.members("family_scheme_income", period))
        own = family_sum(family, where(caregiver, scheme_income, 0))
        return own + child_passive_income(
            family, period, parameters, care_payment=False
        )


class best_start_family_income(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Family income for the Best Start abatement"
    documentation = (
        "family_income, plus the investment income over the section MB 11 "
        "exemption of each child for whom a care payment is made "
        "(wff_care_payment_child). Section YA 1 includes such a child in the "
        "definition of dependent child for Best Start only, and section MB 11 "
        "counts a dependent child's income."
    )
    reference = (
        MB_11,
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        return cents(family("family_income", period)) + child_passive_income(
            family, period, parameters, care_payment=True
        )

"""Family scheme income for the Working for Families income tests."""

from datetime import date

from policyengine_nz.model_api import *

from policyengine_nz.variables.gov.ird.income_tax.taxable_income import (
    benefit_recipients,
    missing_slp_payment,
)
from policyengine_nz.working_for_families import (
    care_payment_children,
    add_cents,
    caregivers,
    cents_by_family,
    daily_values,
    entity_values,
    family_any,
    parameter_cents,
    positive,
    stored,
    tax_year_days,
    whole_cents,
)

MB_11 = "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM3661995.html"


def investment_cents(person, period):
    """Investment income in whole cents, with separate activities' losses added back."""
    losses = positive(
        whole_cents(entity_values(person, "investment_activity_losses", period))
    )
    return add_cents(
        whole_cents(entity_values(person, "investment_income", period)), losses
    )


def child_passive_cents(family, period, parameters, care_payment):
    """Section MB 11: each family's children's investment income over the exemption.

    Count the children with a care payment (care_payment=True) or the others,
    in a family with a caregiver, in whole cents.
    """
    members = family.members
    p = parameters.gov.ird.working_for_families.family_scheme_income
    exemption = parameter_cents(
        daily_values(p.child_passive_income_exemption, tax_year_days(period)[:1])[0]
    )
    is_child = entity_values(members, "wff_child_end_day", period) > entity_values(
        members, "wff_child_start_day", period
    )
    counted = is_child & (care_payment_children(members, period) == care_payment)
    over = positive(positive(investment_cents(members, period)) - exemption)
    has_caregiver = family_any(family, caregivers(family, period, Family.PARENT))
    total = cents_by_family(family, where(counted, over, 0))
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
        "and family scheme income adds it back. For a child, the section MB 11 "
        "amount adds it back too, so it counts the investments that made money."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518463.html",
        MB_11,
    )
    unit = NZD


class family_scheme_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Family scheme income from modelled sources"
    documentation = (
        "Employment income, plus self-employment and investment income each "
        "floored at zero, plus (from 1 April 2022) NZ Superannuation (section "
        "CF 1(1)(e)), Jobseeker Support, Sole Parent Support, Supported Living "
        "Payment, Youth Payment and Young Parent Payment (section CF 1(1)(c)), "
        "each together with the income tax the model assumes MSD pays on it: "
        "jobseeker_support_tax, sole_parent_support_tax, "
        "supported_living_payment_tax, youth_payment_tax and "
        "young_parent_payment_tax (Social Security Act 2018 section "
        "351(b)(iv)). "
        "Each amount is rounded to the nearest cent and added in whole cents. Section "
        "MB 3(2) ignores an activity that makes a net loss, so a loss cannot "
        "offset other income or a partner's income. The model treats a "
        "person's self-employment as one activity and their investments as "
        "another, unless self_employment_activity_losses or "
        "investment_activity_losses gives the losses of separate activities. "
        "Before 1 April 2022 the model excludes benefits and raises for "
        "people that the inputs of NZ Superannuation, Jobseeker Support, Sole "
        "Parent Support and Supported Living Payment mark as recipients. From "
        "then until 1 April 2026 each flagged "
        "Supported Living Payment recipient needs a positive entered payment. "
        "A flag for the Youth Payment or Young Parent Payment raises nothing: "
        "before 1 April 2026 it pays $0 unless an amount is entered. "
        "Protected months (sections MD 14 and MG 4) "
        "are not modelled. Other unmodelled main benefits and section MB "
        "adjustments are not yet included."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518454.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518463.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1512819.html",
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6783844.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        if np.any(benefit_recipients(person, period)):
            raise ValueError(
                "NZ Superannuation, Jobseeker Support, and Sole Parent Support "
                f"are modelled from 1 April 2022, so family scheme income for "
                f"period {period} cannot include them. Use a period that starts "
                "on or after 1 April 2022, such as 2023."
            )

        def amount(name):
            return whole_cents(entity_values(person, name, period))

        business = add_cents(
            amount("self_employment_income"),
            positive(amount("self_employment_activity_losses")),
        )
        investment = investment_cents(person, period)
        employment = amount("employment_income")
        return stored(
            add_cents(employment, positive(business), positive(investment)), 100
        )

    def formula_2022_04_01(person, period, parameters):
        if period.start.date < date(2026, 4, 1):
            if np.any(missing_slp_payment(person, period)):
                raise ValueError(
                    "Before 1 April 2026, supply a positive supported_living_payment "
                    "for each recipient or remove their receiving_supported_living_payment flag."
                )

        def amount(name):
            return whole_cents(entity_values(person, name, period))

        business = add_cents(
            amount("self_employment_income"),
            positive(amount("self_employment_activity_losses")),
        )
        investment = investment_cents(person, period)
        employment = amount("employment_income")
        nz_super = amount("nz_superannuation")
        jobseeker = amount("jobseeker_support")
        jobseeker_tax = amount("jobseeker_support_tax")
        sole_parent = amount("sole_parent_support")
        sole_parent_tax = amount("sole_parent_support_tax")
        slp = amount("supported_living_payment")
        slp_tax = amount("supported_living_payment_tax")
        youth = amount("youth_payment")
        youth_tax = amount("youth_payment_tax")
        young_parent = amount("young_parent_payment")
        young_parent_tax = amount("young_parent_payment_tax")
        return stored(
            add_cents(
                employment,
                positive(business),
                positive(investment),
                nz_super,
                jobseeker,
                jobseeker_tax,
                sole_parent,
                sole_parent_tax,
                slp,
                slp_tax,
                youth,
                youth_tax,
                young_parent,
                young_parent_tax,
            ),
            100,
        )


class family_income(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Family income"
    documentation = (
        "Family scheme income of the caregivers (members in the parent role "
        "who are not counted as children), plus, for each child, the child's "
        "investment income over the section MB 11 exemption, with the losses "
        "in investment_activity_losses added back. Under section YA 1, a child "
        "for whom a care payment is made is a dependent child only for Best "
        "Start, so their income counts only in best_start_family_income. Such "
        "a child still counts for the In-Work Tax Credit (section MD 6(2)). The model assumes each child has "
        "one principal caregiver, and a child's income does not count in a "
        "family with no caregiver. Amounts add in whole cents, so the total "
        "does not depend on the order of the members. Every input "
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
        scheme_income = whole_cents(
            entity_values(family.members, "family_scheme_income", period)
        )
        own = cents_by_family(family, where(caregiver, scheme_income, 0))
        children = child_passive_cents(family, period, parameters, care_payment=False)
        return stored(add_cents(own, children), 100)


class best_start_family_income(Variable):
    value_type = float
    entity = Family
    definition_period = YEAR
    label = "Family income for the Best Start abatement"
    documentation = (
        "family_income, plus the investment income over the section MB 11 "
        "exemption of each child for whom a care payment is made "
        "(modelled or supplied via wff_care_payment_child). Section YA 1 "
        "includes such a child in the "
        "definition of dependent child for Best Start only, and section MB 11 "
        "counts a dependent child's income. family_income is rounded to the "
        "nearest cent first, and the sum is in whole cents."
    )
    reference = (
        MB_11,
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html",
    )
    unit = NZD

    def formula(family, period, parameters):
        own = whole_cents(entity_values(family, "family_income", period))
        children = child_passive_cents(family, period, parameters, care_payment=True)
        return stored(add_cents(own, children), 100)

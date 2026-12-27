"""Income tax that the model assumes MSD pays on the Youth and Young Parent Payments."""

from policyengine_core.taxscales import MarginalRateTaxScale
from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    entered_amounts,
)
from policyengine_nz.variables.gov.msd.jobseeker.jobseeker_support_tax import (
    grossed_up_tax,
)
from policyengine_nz.working_for_families import entity_values

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"
REFERENCE = (
    SSA + "DLM6783836.html",
    SSA + "DLM6783843.html",
    SSA + "DLM6783844.html",
    "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1519963.html",
)
NOTES = (
    " instead of deducting it from the payments, as section 350(2) of the "
    "Social Security Act 2018 allows. Section 351(b)(iv) makes that tax the "
    "person's income under the Income Tax Act 2007. Following "
    "jobseeker_support_tax, the model grosses up the year's payment on the "
    "personal income tax schedule, apart from the person's other income. For "
    "part of a year that can be too low, because MSD works out the tax on each "
    "payment: 26 weeks at $521.52 give $1,590.78, and MSD's weekly rate before "
    "tax, $606.69, gives $2,214.42. An amount entered for a period that starts "
    "from 1 April 2022 is grossed up too. A period that starts earlier gives 0. "
    "An entered tax amount, 0 included, replaces only that person's tax."
)


def _tax_on(person, payment, period, parameters):
    benefit = entity_values(person, payment, period)
    schedule = parameters(period).gov.ird.income_tax.schedule
    if not isinstance(schedule, MarginalRateTaxScale):
        raise TypeError(
            "The gross-up inverts a marginal-rate income tax schedule, and "
            f"the schedule for period {period} is a {type(schedule).__name__}."
        )
    entered, amounts = entered_amounts(person, f"{payment}_tax", period)
    return np.where(entered, amounts, grossed_up_tax(benefit, schedule))


class youth_payment_tax_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for youth_payment_tax"
    unit = NZD


class youth_payment_tax_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether youth_payment_tax has a partial per-person override"


class young_parent_payment_tax_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for young_parent_payment_tax"
    unit = NZD


class young_parent_payment_tax_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether young_parent_payment_tax has a partial per-person override"


class youth_payment_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax the model assumes MSD pays on the Youth Payment"
    documentation = (
        "The income tax that the model assumes MSD pays to Inland Revenue on "
        "the person's youth_payment" + NOTES
    )
    reference = REFERENCE
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        return _tax_on(person, "youth_payment", period, parameters)

    formula_2022_04_01._supports_partial_override_relocation = True


class young_parent_payment_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax the model assumes MSD pays on the Young Parent Payment"
    documentation = (
        "The income tax that the model assumes MSD pays to Inland Revenue on "
        "the person's young_parent_payment" + NOTES
    )
    reference = REFERENCE
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        return _tax_on(person, "young_parent_payment", period, parameters)

    formula_2022_04_01._supports_partial_override_relocation = True

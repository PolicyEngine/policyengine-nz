"""Income tax that the model assumes MSD pays on Sole Parent Support."""

from policyengine_core.taxscales import MarginalRateTaxScale
from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.jobseeker.jobseeker_support_tax import (
    grossed_up_tax,
)

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"


class sole_parent_support_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax the model assumes MSD pays on Sole Parent Support"
    documentation = (
        "The income tax that the model assumes MSD pays to Inland Revenue on "
        "the person's sole_parent_support instead of deducting it from the "
        "payments, as section 350(2) of the Social Security Act 2018 allows. "
        "Section 350(3) uses the Commissioner-determined withholding on each "
        "payment, and section 351(b)(iv) makes that tax the person's income "
        "under the Income Tax Act 2007. Following jobseeker_support_tax, the "
        "model approximates periodic PAYE withholding by inverting the annual "
        "personal income tax schedule for the tax year on sole_parent_support "
        "alone (which differs slightly from mid-year periodic PAYE tables in "
        "transitional tax years such as 2024-25). Rates start on 1 April 2022, "
        "and a period that starts earlier gives 0."
    )
    reference = (
        SSA + "DLM6783836.html",
        SSA + "DLM6783843.html",
        SSA + "DLM6783844.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1519963.html",
    )
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        benefit = person("sole_parent_support", period)
        schedule = parameters(period).gov.ird.income_tax.schedule
        if not isinstance(schedule, MarginalRateTaxScale):
            raise TypeError(
                "The gross-up inverts a marginal-rate income tax schedule, and "
                f"the schedule for period {period} is a "
                f"{type(schedule).__name__}."
            )
        return grossed_up_tax(benefit, schedule)

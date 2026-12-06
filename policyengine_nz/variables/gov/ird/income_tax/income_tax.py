"""Income tax calculation for New Zealand residents."""

from policyengine_nz.model_api import *
from policyengine_nz.working_for_families import entity_values


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"
    documentation = (
        "Annual personal income tax at basic rates before credits, the year's "
        "liability on taxable_income. Bare year labels refer to the tax year "
        "ending on 31 March of that year. Provide the income totals for that "
        "tax year. For a Jobseeker Support recipient, jobseeker_support_tax is "
        "a separate estimate of the tax that the model assumes MSD pays to "
        "Inland Revenue on the benefit, as section 350(2) of the Social "
        "Security Act 2018 allows. income_tax less jobseeker_support_tax is the "
        "balance after that payment, and it is negative when a loss brings the "
        "liability below the payment. In 2026-27, $19,372.60 of Jobseeker "
        "Support beside a $40,000 self-employment loss gives $2,785.70 of "
        "jobseeker_support_tax and no income tax. The schedule starts with the "
        "2021-22 tax year (period 2022), and an earlier period raises an "
        "error."
    )
    reference = [
        # Part B, ss BC 4 to BC 6: net income, taxable income and tax liability
        "https://www.legislation.govt.nz/act/public/2007/97/en/latest/parts/DLM1512313/",
        # Schedule 1: basic tax rates
        "https://www.legislation.govt.nz/act/public/2007/97/en/latest/parts/DLM1523173/#DLM1523192",
        # s YE 1: references to tax years
        "https://www.legislation.govt.nz/act/public/2007/97/en/latest/parts/DLM1520573/#DLM1523164",
    ]
    unit = NZD

    def formula(person, period, parameters):
        taxable_income = entity_values(person, "taxable_income", period)
        schedule = parameters(period).gov.ird.income_tax.schedule
        if len(schedule.thresholds) == 0:
            raise ValueError(
                "gov.ird.income_tax.schedule has no brackets for period "
                f"{period}. Income tax is modeled from the 2021-22 tax year "
                "(period 2022) onwards."
            )
        return schedule.calc(taxable_income)

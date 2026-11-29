"""Taxable income calculation for New Zealand residents."""

from policyengine_nz.model_api import *


class taxable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Taxable income"
    documentation = (
        "Approximate annual taxable income from the modeled income sources, "
        "assuming no additional deductions or available tax losses."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/97/en/latest/parts/DLM1512313/"
    )
    unit = NZD

    def formula(person, period, parameters):
        income = (
            person("employment_income", period)
            + person("self_employment_income", period)
            + person("investment_income", period)
        )
        return max_(income, 0)

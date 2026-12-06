"""Personal income tax after non-refundable tax credits (Income Tax Act 2007, s LA 2)."""

from policyengine_nz.model_api import *

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


class income_tax_after_credits(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax after credits"
    documentation = (
        "Annual personal income tax liability after subtracting modelled "
        "non-refundable tax credits (currently independent_earner_tax_credit), "
        "floored at zero under section LA 2 of the Income Tax Act 2007."
    )
    reference = (ACT + "DLM1517034.html",)
    unit = NZD

    def formula(person, period, parameters):
        return max_(
            person("income_tax", period)
            - person("independent_earner_tax_credit", period),
            0,
        )

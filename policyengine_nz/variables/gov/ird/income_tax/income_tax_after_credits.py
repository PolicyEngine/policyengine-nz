"""Personal income tax after non-refundable tax credits (Income Tax Act 2007, s LA 2)."""

from policyengine_nz.model_api import NZD, YEAR, Person, Variable, np
from policyengine_nz.working_for_families import entity_values

PART_L = (
    "https://www.legislation.govt.nz/act/public/2007/97/en/latest/parts/DLM1517891/"
)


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
    reference = (PART_L,)
    unit = NZD

    def formula(person, period, parameters):
        tax = np.asarray(entity_values(person, "income_tax", period), dtype=np.float64)
        credit = np.asarray(
            entity_values(person, "independent_earner_tax_credit", period),
            dtype=np.float64,
        )
        return np.maximum(tax - credit, 0.0)

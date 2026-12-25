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
        "Subtract independent_earner_tax_credit and payroll_donation_credit "
        "from annual income tax under section LA 4(1). Unused credits expire "
        "under section LA 5(2), leaving at least zero tax. The refundable "
        "donation_tax_credit is not subtracted (LD 1(5))."
    )
    reference = (
        PART_L,
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1517899.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1517901.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        tax = np.asarray(entity_values(person, "income_tax", period), dtype=np.float64)
        ietc = np.asarray(
            entity_values(person, "independent_earner_tax_credit", period),
            dtype=np.float64,
        )
        payroll = np.asarray(
            entity_values(person, "payroll_donation_credit", period), dtype=np.float64
        )
        return np.maximum(tax - ietc - payroll, 0.0)

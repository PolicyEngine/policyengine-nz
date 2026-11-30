"""Birth date input used by the Working for Families credits."""

from policyengine_nz.model_api import *


class child_birth_date(Variable):
    value_type = str
    entity = Person
    definition_period = ETERNITY
    label = "Child birth date"
    documentation = (
        "Date of birth as an ISO date such as 2023-04-01, or empty. When it is empty, "
        "the Working for Families credits take 1 October of the birth year "
        "implied by age at 31 March. It sets the days a child counts for the "
        "Family Tax Credit, In-Work Tax Credit and Best Start."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html"
    )

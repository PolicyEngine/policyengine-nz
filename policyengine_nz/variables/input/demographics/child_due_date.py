"""Expected birth date input used by Best Start."""

from policyengine_nz.model_api import *


class child_due_date(Variable):
    value_type = str
    entity = Person
    definition_period = ETERNITY
    label = "Child's expected due date"
    documentation = (
        "Expected date of birth as an ISO date such as 2018-07-01, or empty. "
        "Section MG 1(1)(d)(ii) pays Best Start for a child born before 1 July "
        "2018 whose expected due date is on or after it, so this input matters "
        "only for a child born before that date."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/LMS63782.html"
    )

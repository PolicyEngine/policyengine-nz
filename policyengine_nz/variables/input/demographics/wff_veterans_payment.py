"""Veterans' payments that bar Working for Families credits."""

from policyengine_nz.model_api import *


class wff_veterans_payment(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "Receives a parent's allowance or children's pension under the "
        "Veterans' Support Act 2014"
    )
    documentation = (
        "Whether the person receives a parent's allowance continued by "
        "clause 3 of Schedule 1 of the Veterans' Support Act 2014, or a "
        "children's pension under section 72 or 75 of that Act. Under section "
        "MC 6(a) a caregiver who receives one does not qualify for the Family "
        "Tax Credit, In-Work Tax Credit or Best Start. Their partner can still "
        "qualify for the Family Tax Credit and Best Start, and section MD 8(c) "
        "bars the couple from the In-Work Tax Credit."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518484.html"
    )

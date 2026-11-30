"""Children for whom a care payment is made, for Working for Families."""

from policyengine_nz.model_api import *


class wff_care_payment_child(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "Child for whom an Oranga Tamariki section 363 payment, orphan's "
        "benefit or unsupported child's benefit is paid"
    )
    documentation = (
        "Section YA 1 leaves such a child out of the definition of dependent "
        "child for the Family Tax Credit, so the model does not count them "
        "for it. Section MD 6(2) treats the child as financially dependent "
        "for the In-Work Tax Credit, and the YA 1 definition includes them "
        "for Best Start, so both credits count them."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518526.html",
    )

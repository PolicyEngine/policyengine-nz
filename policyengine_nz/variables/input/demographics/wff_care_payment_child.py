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
        "child for the Family Tax Credit and Minimum Family Tax Credit. Set this "
        "only for a section 363 payment or a benefit the model does not pay. "
        "A false value cannot cancel a modelled payment. "
        "Jobseeker Support and the Accommodation Supplement do not read this "
        "input: set jobseeker_dependent_child_status and "
        "accommodation_supplement_excluded_children for them. "
        "Leave this false for a child whom paragraph (c) of that "
        "definition includes despite a section 363 payment: one to whom section "
        "361 of the Oranga Tamariki Act 1989 applies and whom section 362 "
        "places in the charge of a parent. Section MD 6(2) treats the child as "
        "financially dependent for the In-Work Tax Credit, and the YA 1 "
        "definition includes them for Best Start, so both credits count them. "
        "The child's investment income over the section MB 11 exemption counts "
        "toward the Best Start abatement only (best_start_family_income)."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518526.html",
    )

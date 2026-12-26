"""Financial independence of a 16- or 17-year-old."""

from policyengine_nz.model_api import *


class is_financially_independent(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Financially independent (Income Tax Act 2007, section YA 1)"
    documentation = (
        "Whether the person is financially independent as section YA 1 "
        "defines it, for example by working 30 or more hours a week, or by "
        "receiving a benefit or a student grant. A financially "
        "independent person stops counting as a Working for Families child "
        "on their 16th birthday. For a person of 16 or 17 the status also ends "
        "the child's place in Supported Living Payment, the Winter Energy "
        "Payment, the Orphan's Benefit, the Unsupported Child's Benefit, the "
        "Accommodation Supplement and the youth payments (Social Security Act "
        "2018, Schedule 2 'child'). It changes nothing in them for a person of "
        "15 or younger. Jobseeker Support and the NZ Superannuation hospital "
        "rate don't read it. A person's own Youth Payment or Young Parent "
        "Payment counts without it. The model treats the status as holding for "
        "the whole tax year."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html"
    )

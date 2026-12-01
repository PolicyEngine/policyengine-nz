"""Financial independence of a 16- or 17-year-old for Working for Families."""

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
        "on their 16th birthday. The model treats the status as holding for "
        "the whole tax year."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html"
    )

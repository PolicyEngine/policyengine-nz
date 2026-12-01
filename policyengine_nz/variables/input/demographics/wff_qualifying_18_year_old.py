"""Section MC 9 status of an 18-year-old for Working for Families."""

from policyengine_nz.model_api import *


class wff_qualifying_18_year_old(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = (
        "18-year-old at school or tertiary study and not financially "
        "independent (Income Tax Act 2007, section MC 9(1))"
    )
    documentation = (
        "Whether the caregiver is entitled to the Family Tax Credit and "
        "In-Work Tax Credit for this person after their 18th birthday. The "
        "model counts the person until 31 December of the calendar year in "
        "which they turn 18. Section MC 9(3) ends the period the Commissioner "
        "determines on or before the first instalment day of the next "
        "calendar year, so 31 December is a modelling choice at or just "
        "before that limit. Give wff_child_last_day when the determined period "
        "ends earlier."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518490.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html",
    )

"""Known last day as a child, for Working for Families."""

from policyengine_nz.model_api import *


class wff_child_last_day(Variable):
    value_type = str
    entity = Person
    definition_period = ETERNITY
    label = "Last day the person is a Working for Families child, when known"
    documentation = (
        "ISO date such as 2026-09-30, or empty. Give the date when a person "
        "stops being a dependent child before the model would end their days: "
        "on becoming financially independent or entering a relationship, on "
        "leaving the caregiver's care, or at the end of the period that the "
        "Commissioner determines for an 18-year-old under section MC 9(2). It "
        "takes the place of has_partner and is_financially_independent for "
        "this purpose, and never extends the days past the 18th birthday, or "
        "past 31 December of that year when wff_qualifying_18_year_old is set."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518490.html",
    )

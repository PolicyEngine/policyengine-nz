"""Employee earnings liable for ACC Earners' Levy."""

from policyengine_nz.model_api import *


class acc_liable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "ACC liable income"
    documentation = (
        "Annual employee earnings for the ACC Earners' Levy. Where it is not "
        "supplied, it is employment_income between zero and the cap, and assumes "
        "employment_income contains only levy-liable earnings. A supplied amount "
        "is kept as given, even below zero or above the cap, and acc_earners_levy "
        "bounds it between zero and the cap."
    )
    reference = [
        "https://www.legislation.govt.nz/act/public/2001/49/en/latest/#DLM100608",
        "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2022/30/en/latest/#LMS642109",
        "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2025/18/en/latest/#LMS1019195",
    ]
    unit = NZD

    def formula(person, period, parameters):
        employment_income = person("employment_income", period)
        income_cap = parameters(period).gov.ird.acc.earners_levy_cap
        return min_(max_(employment_income, 0), income_cap)

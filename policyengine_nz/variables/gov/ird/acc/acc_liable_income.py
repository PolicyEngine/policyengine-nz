"""Employee earnings liable for ACC Earners' Levy."""

from policyengine_nz.model_api import *


class acc_liable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "ACC liable income"
    documentation = (
        "Capped annual employee earnings for ACC. The default assumes "
        "employment_income contains only levy-liable earnings."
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

"""ACC Earner's Levy calculation for New Zealand employees."""

from policyengine_nz.model_api import *


class acc_earners_levy(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "ACC Earner's Levy"
    documentation = (
        "Annual employee ACC Earners' Levy including GST, using Inland "
        "Revenue's published rate and annual maximum for the tax year."
    )
    reference = [
        "https://www.legislation.govt.nz/act/public/2001/49/en/latest/sections/DLM105479/",
        "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2022/30/en/latest/#LMS642118",
        "https://www.legislation.govt.nz/secondary-legislation/pco-drafted/2025/18/en/latest/#LMS1019204",
        "https://www.ird.govt.nz/income-tax/income-tax-for-individuals/acc-clients-and-carers/acc-earners-levy-rates",
    ]
    unit = NZD

    def formula(person, period, parameters):
        liable_income = person("acc_liable_income", period)
        acc = parameters(period).gov.ird.acc
        income_cap = acc.earners_levy_cap
        levy_base = min_(max_(liable_income, 0), income_cap)
        return where(
            levy_base == income_cap,
            acc.earners_levy_maximum,
            levy_base * acc.earners_levy_rate,
        )

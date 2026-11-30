"""ACC Earner's Levy calculation for New Zealand employees."""

from policyengine_nz.model_api import *


class acc_earners_levy(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "ACC Earner's Levy"
    documentation = (
        "Annual employee ACC Earners' Levy including GST, at Inland Revenue's "
        "published rate for the tax year. The levy at the earnings cap is the "
        "rate times the cap in whole cents, which equals Inland Revenue's "
        "published annual maximum. No levy exceeds it."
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
        rate = acc.earners_levy_rate
        income_cap = acc.earners_levy_cap
        levy_base = min_(max_(liable_income, 0), income_cap)
        # Six decimals of a cent clear the floating-point noise in the product.
        cents = round_(rate * income_cap * 100, 6)
        rounding = 0 if acc.earners_levy_maximum_truncated else 0.5
        maximum = floor_(cents + rounding) / 100
        # fmin skips the undefined maximum of a zero rate with no cap.
        levy_below_cap = np.fmin(levy_base * rate, maximum)
        return where(levy_base == income_cap, maximum, levy_below_cap)

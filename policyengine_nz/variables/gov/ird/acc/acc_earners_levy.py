"""ACC Earner's Levy calculation for New Zealand employees."""

from policyengine_nz.model_api import *


class acc_earners_levy(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "ACC Earner's Levy"
    documentation = (
        "Annual estimate of the employee ACC Earners' Levy including GST: the "
        "rate Inland Revenue publishes for the tax year times liable earnings "
        "between zero and the cap, without rounding. The Accident Compensation "
        "Act 2001 sets what a person owes in one of two ways. Schedule 4 clause "
        "16 charges the prescribed rate on the year's earnings up to the "
        "maximum. Inland Revenue's rate is that rate plus 15% GST, rounded to "
        "two decimal places of a percent, so the two can differ: on $100,000 in "
        "2026/27 this estimate is $1,750 and the prescribed rate plus GST gives "
        "$1,748. Under clause 19, a qualifying individual's levy equals the "
        "total of the levy deductions that the employer or a PAYE intermediary "
        "must make from those earnings under section 221, which this variable "
        "does not compute. At the cap, the estimate differs by less than one "
        "cent from the annual maximum that Inland Revenue publishes."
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
        # Bound a supplied base the same way as the default one.
        base = min_(max_(liable_income, 0), acc.earners_levy_cap)
        return base * acc.earners_levy_rate

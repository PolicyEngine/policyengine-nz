"""ACC Earner's Levy calculation for New Zealand employees."""

from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal, localcontext

from policyengine_nz.model_api import *


def annual_maximum(rate, cap, truncated):
    """Return the rate times the cap in whole cents, or infinity without a cap.

    Decimal arithmetic on the parameters as written decides the cent, which a
    floating-point product can miss.
    """
    if rate == 0 or cap == 0:
        return 0.0
    if not np.isfinite(rate * cap):
        return np.inf
    with localcontext() as context:
        # Enough digits for any finite product, to the cent.
        context.prec = 700
        product = Decimal(str(rate)) * Decimal(str(cap))
        rounding = ROUND_DOWN if truncated else ROUND_HALF_UP
        return float(product.quantize(Decimal("0.01"), rounding))


class acc_earners_levy(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "ACC Earner's Levy"
    documentation = (
        "Annual employee ACC Earners' Levy including GST, at Inland Revenue's "
        "published rate for the tax year. The levy at the earnings cap is the "
        "rate times the cap in whole cents, which equals Inland Revenue's "
        "published annual maximum. No levy exceeds it. Missing (NaN) earnings "
        "give a missing levy."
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
        maximum = annual_maximum(rate, income_cap, acc.earners_levy_maximum_truncated)
        # Multiply in 64 bits, because a 32-bit product can overflow.
        earnings = max_(liable_income.astype(float), 0)
        levy = where(earnings == 0, 0, earnings * rate)
        # Compare with the cap at the precision of the stored earnings.
        at_cap = liable_income.astype(np.float32) >= np.float32(income_cap)
        return where(at_cap, maximum, min_(levy, maximum))

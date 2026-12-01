"""Income tax that the model assumes MSD pays on Jobseeker Support."""

from policyengine_core.taxscales import MarginalRateTaxScale
from policyengine_nz.model_api import *

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"


def grossed_up_tax(net, schedule):
    """Tax on the gross amount that the schedule's tax reduces to net.

    The schedule's tax rises by each bracket's rate, below 1, so the amount left
    after tax rises with the gross amount, and each net amount has one gross
    amount. The function adds up, bracket by bracket, the tax on each full
    bracket and the amount it leaves after tax. It finds the bracket whose net
    amounts hold the net amount, and adds the tax at the bracket's threshold to
    the net amount's excess over the bracket's lowest net amount, times the
    bracket's rate over one minus that rate. A net amount at or below zero
    gives no tax, and a NaN gives NaN. Each sum adds positive amounts, so the
    net amounts at the thresholds rise and stay finite.

    The function reads the schedule's thresholds and rates as arrays of 64-bit
    floats, as NumPy converts them, and checks the converted arrays. For a
    schedule built from a Core parameter scale, these are the brackets that
    Core builds for the instant. It raises a ValueError when the tax on a
    finite net amount is too large for a 64-bit float.
    """
    thresholds = np.asarray(schedule.thresholds, dtype=float)
    rates = np.asarray(schedule.rates, dtype=float)
    valid = (
        thresholds.ndim == 1
        and rates.shape == thresholds.shape
        and len(thresholds) > 0
        and np.all(np.isfinite(thresholds))
        and thresholds[0] == 0
        and np.all(np.diff(thresholds) > 0)
        and np.all((rates >= 0) & (rates < 1))
    )
    if not valid:
        raise ValueError(
            "The gross-up needs a schedule of finite thresholds, with one rate "
            "for each, whose first threshold is 0, whose thresholds rise and "
            "whose rates lie in [0, 1)."
        )
    widths = np.diff(thresholds)
    tax_at = np.concatenate([[0.0], np.cumsum(rates[:-1] * widths)])
    net_at = np.concatenate([[0.0], np.cumsum((1 - rates[:-1]) * widths)])
    net = np.asarray(net, dtype=float)
    positive = net > 0
    amount = np.where(positive, net, 0)
    bracket = np.searchsorted(net_at, amount, side="right") - 1
    rate = rates[bracket]
    excess = amount - net_at[bracket]
    with np.errstate(over="ignore", invalid="ignore"):
        above = np.where(rate == 0, 0, excess * (rate / (1 - rate)))
        tax = tax_at[bracket] + above
    tax = np.where(positive, tax, np.where(np.isnan(net), np.nan, 0))
    if np.any(np.isfinite(net) & ~np.isfinite(tax)):
        raise ValueError("The tax on a net amount is too large for a 64-bit float.")
    return tax


class jobseeker_support_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax the model assumes MSD pays on Jobseeker Support"
    documentation = (
        "The income tax that the model assumes MSD pays to Inland Revenue on "
        "the person's jobseeker_support instead of deducting it from the "
        "payments, as section 350(2) of the Social Security Act 2018 allows. "
        "Section 350(3) grosses each payment up so that what remains after tax "
        "equals the payment, and section 351(b)(iv) makes the tax the person's "
        "income under the Income Tax Act 2007. The model grosses up the "
        "year's jobseeker_support, apart from the person's other income, on the "
        "personal income tax schedule for the tax year. Section 350(3) uses the "
        "rate that the Commissioner determines for each payment, in consultation "
        "with MSD's chief executive, under section RD 11(3) of the Income Tax Act "
        "2007, so the tax on each payment can differ from this annual figure. "
        "The model grosses up each partner's share of a couple rate "
        "separately. The benefit rates start on 1 April 2022, and a "
        "period that starts earlier gives 0. A reform that makes the income "
        "tax schedule anything other than a marginal-rate scale raises an "
        "error."
    )
    reference = (
        SSA + "DLM6783836.html",
        SSA + "DLM6783843.html",
        SSA + "DLM6783844.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1519963.html",
    )
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        benefit = person("jobseeker_support", period)
        schedule = parameters(period).gov.ird.income_tax.schedule
        if not isinstance(schedule, MarginalRateTaxScale):
            raise TypeError(
                "The gross-up inverts a marginal-rate income tax schedule, and "
                f"the schedule for period {period} is a "
                f"{type(schedule).__name__}."
            )
        return grossed_up_tax(benefit, schedule)

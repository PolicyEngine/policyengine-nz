"""Income tax that MSD pays on Jobseeker Support under section 350."""

from policyengine_nz.model_api import *

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"


def grossed_up_tax(net, schedule):
    """Tax on the gross amount that the schedule's tax reduces to net.

    The schedule's tax rises by each bracket's rate, below 1, so the amount left
    after tax rises with the gross amount, and each net amount has one gross
    amount. A net amount at or below zero gives no tax.
    """
    thresholds = np.asarray(schedule.thresholds, dtype=float)
    rates = np.asarray(schedule.rates, dtype=float)
    if (
        len(thresholds) == 0
        or thresholds[0] != 0
        or np.any(np.diff(thresholds) <= 0)
        or np.any(rates < 0)
        or np.any(rates >= 1)
    ):
        raise ValueError(
            "The gross-up needs a schedule whose first threshold is 0, whose "
            "thresholds rise and whose rates lie in [0, 1)."
        )
    tax_at = np.concatenate([[0.0], np.cumsum(rates[:-1] * np.diff(thresholds))])
    net_at = thresholds - tax_at
    net = np.maximum(np.asarray(net, dtype=float), 0)
    bracket = np.searchsorted(net_at, net, side="right") - 1
    gross = thresholds[bracket] + (net - net_at[bracket]) / (1 - rates[bracket])
    return gross - net


class jobseeker_support_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax MSD pays on Jobseeker Support"
    documentation = (
        "The income tax MSD pays to Inland Revenue on the person's "
        "jobseeker_support instead of deducting it from the payments "
        "(Social Security Act 2018, section 350(2)). Section 350(3) grosses each "
        "payment up so that what remains after tax equals the payment, and "
        "section 351(b)(iv) makes the tax the person's income under the Income "
        "Tax Act 2007. The model assumes MSD uses that power. It grosses up the "
        "year's jobseeker_support, apart from the person's other income, on the "
        "personal income tax schedule for the tax year. Section 350(3) uses the "
        "rate that the Commissioner determines for each payment, in consultation "
        "with MSD's chief executive, under section RD 11(3) of the Income Tax Act "
        "2007, so the tax on each payment can differ from this annual figure. "
        "A partner's share of a couple rate is "
        "grossed up on its own. The benefit rates start on 1 April 2022, and a "
        "period that starts earlier gives 0."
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
        return grossed_up_tax(benefit, schedule)

"""Taxable income calculation for New Zealand residents."""

from policyengine_nz.model_api import *

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


def _other_income(person, period):
    return (
        person("employment_income", period)
        + person("self_employment_income", period)
        + person("investment_income", period)
    )


def benefit_recipients(person, period):
    """Who receives NZ Superannuation or Jobseeker Support, by flag.

    A person counts when receiving_nz_super or receiving_jobseeker_support
    marks them as a recipient. The function reads only the flags, so neither
    benefit's formula runs. Both formulas raise for a period that starts
    before their rates do on 1 April 2022.
    """
    return person("receiving_nz_super", period) | person(
        "receiving_jobseeker_support", period
    )


class taxable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Taxable income"
    documentation = (
        "Net income from the modelled sources, floored at zero (sections BC 4 "
        "and BC 5). The sources are employment, self-employment and "
        "investment income, NZ Superannuation (section CF 1(1)(e)), and "
        "Jobseeker Support (section CF 1(1)(c)) together with "
        "jobseeker_support_tax, the income tax that the model assumes MSD "
        "pays on it, which section 351(b)(iv) of the Social Security Act 2018 "
        "makes the person's income. The model offsets a loss "
        "in one modelled source against the others, and assumes no other "
        "income, no further deductions and no available tax losses. The "
        "benefit rates start on 1 April 2022, and for a period that starts "
        "earlier taxable income leaves out both benefits. It raises an error, "
        "for every person in the calculation, when receiving_nz_super or "
        "receiving_jobseeker_support marks anyone as a recipient, and leaves "
        "out an amount of either benefit given without one of those flags."
    )
    reference = (
        ACT + "DLM1512339.html",
        ACT + "DLM1512344.html",
        ACT + "DLM1512819.html",
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6783844.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        if np.any(benefit_recipients(person, period)):
            raise ValueError(
                "NZ Superannuation and Jobseeker Support are modelled from 1 April "
                f"2022, so taxable income for period {period} cannot include them. "
                "Use a period that starts on or after 1 April 2022, such as 2023."
            )
        return max_(_other_income(person, period), 0)

    def formula_2022_04_01(person, period, parameters):
        income = (
            _other_income(person, period)
            + person("nz_superannuation", period)
            + person("jobseeker_support", period)
            + person("jobseeker_support_tax", period)
        )
        return max_(income, 0)

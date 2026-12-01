"""Taxable income calculation for New Zealand residents."""

from policyengine_nz.model_api import *

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


def _other_income(person, period):
    return (
        person("employment_income", period)
        + person("self_employment_income", period)
        + person("investment_income", period)
    )


def _supplied(person, name, period):
    """Whether each person was given a nonzero amount of the variable."""
    values = person.simulation.get_holder(name).get_array(period)
    if values is None:
        return np.zeros(person.count, dtype=bool)
    return values != 0


class taxable_income(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Taxable income"
    documentation = (
        "Net income from the modelled sources, floored at zero (sections BC 4 "
        "and BC 5): employment, self-employment and investment income, NZ "
        "Superannuation (section CF 1(1)(e)), and Jobseeker Support "
        "(section CF 1(1)(c)) together with the income tax MSD pays on it, "
        "jobseeker_support_tax, which section 351(b)(iv) of the Social "
        "Security Act 2018 makes the person's income. A loss in one source "
        "reduces the others. The model assumes no other income, deductions or "
        "available tax losses. The benefit rates start on 1 April 2022, and "
        "for a period that starts earlier nz_superannuation and "
        "jobseeker_support raise an error unless an amount is given. For such "
        "a period, taxable income raises an error for a person whom "
        "receiving_nz_super or receiving_jobseeker_support marks as a "
        "recipient, or who is given a nonzero amount of either benefit."
    )
    reference = (
        ACT + "DLM1512339.html",
        ACT + "DLM1512344.html",
        ACT + "DLM1512819.html",
        "https://www.legislation.govt.nz/act/public/2018/0032/latest/DLM6783844.html",
    )
    unit = NZD

    def formula(person, period, parameters):
        recipient = (
            person("receiving_nz_super", period)
            | person("receiving_jobseeker_support", period)
            | _supplied(person, "nz_superannuation", period)
            | _supplied(person, "jobseeker_support", period)
        )
        if np.any(recipient):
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

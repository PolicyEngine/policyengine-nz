"""Taxable income calculation for New Zealand residents."""

from policyengine_core import periods

from policyengine_nz.model_api import *

ACT = "https://www.legislation.govt.nz/act/public/2007/0097/latest/"


def _other_income(person, period):
    return (
        person("employment_income", period)
        + person("self_employment_income", period)
        + person("investment_income", period)
    )


def _given(person, name, period):
    """The amount of the variable stored for the period, or None.

    It reads the stored amounts in the order Core's own lookup does, without
    running the variable's formula: the amount stored for the simulation's
    branch, else the first one stored for the period on another branch, which
    a branch inherits from the simulation it was made from, else one stored on
    disk. Core's lookup reads each storage key's period by splitting the key at
    every colon, which fails when any key holds a year that starts in a month
    other than January, such as year:2025-04, so this compares each key's
    whole period instead. Core 3.20's lookup also recurses without end on an
    amount stored only on disk, which this reads directly. Core ignores an
    input to a neutralized variable, so no amount is stored for one.
    """
    simulation = person.simulation
    holder = simulation.get_holder(name)
    key = str(periods.period(period))
    stored = holder._memory_storage._arrays
    value = stored.get(f"{simulation.branch_name}:{key}")
    if value is None:
        value = next(
            (array for k, array in stored.items() if k.partition(":")[2] == key),
            None,
        )
    if value is None and holder._disk_storage is not None:
        value = holder._disk_storage.get(period, simulation.branch_name)
    return value


def benefit_recipients(person, period):
    """Who receives NZ Superannuation or Jobseeker Support, by flag or amount.

    A person counts when receiving_nz_super or receiving_jobseeker_support
    marks them as a recipient, or when either benefit has a nonzero amount
    stored for them for the period. Reading the stored amounts never runs the
    benefits' formulas, which raise for a period that starts before their
    rates do on 1 April 2022.
    """
    recipients = person("receiving_nz_super", period) | person(
        "receiving_jobseeker_support", period
    )
    for name in ("nz_superannuation", "jobseeker_support"):
        given = _given(person, name, period)
        if given is not None:
            recipients = recipients | (given != 0)
    return recipients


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
        "Security Act 2018 makes the person's income. The model offsets a loss "
        "in one modelled source against the others, and assumes no other "
        "income, no further deductions and no available tax losses. The "
        "benefit rates start on 1 April 2022, and "
        "for a period that starts earlier nz_superannuation and "
        "jobseeker_support raise an error unless an amount is given. For such "
        "a period, taxable income raises an error for a person whom "
        "receiving_nz_super or receiving_jobseeker_support marks as a "
        "recipient, or who is given a nonzero amount of either benefit for "
        "that period on the simulation's branch, or on the simulation it was "
        "made from."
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

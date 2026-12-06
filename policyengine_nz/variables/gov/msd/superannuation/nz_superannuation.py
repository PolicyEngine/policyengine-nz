"""New Zealand Superannuation payment calculation."""

from policyengine_nz.model_api import *
from policyengine_nz.working_for_families import entity_values


class receiving_nz_super(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Receiving NZ Superannuation"
    documentation = (
        "Whether the person receives NZ Super based on their assessed entitlement"
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2001/0084/latest/DLM113993.html"
    )


class living_alone(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Living alone"
    documentation = "Whether the person qualifies as living alone under section 4A"
    reference = "https://www.legislation.govt.nz/act/public/2001/84/en/latest/sections/DLM5578822/"


class nz_superannuation(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "New Zealand Superannuation"
    documentation = (
        "Annualised gross standard rate for a full-year NZ Super recipient: 52 "
        "times the weekly rate in force on the period's start date. A bare year "
        "N starts on 1 January N and stands for the tax year ending on 31 March "
        "N. A period such as year:2025-04 starts on the date it names, so one "
        "that spans 1 April keeps the earlier rate. Rates change on 1 April, so "
        "with the same inputs 2026 and year:2025-04 give the same amount, unless "
        "a reform gives a rate or the age threshold different values on those "
        "two start dates. The rates start on 1 April 2022, so the first bare "
        "year is 2023. A period that starts before 1 April 2022 raises an error."
    )
    reference = "https://www.legislation.govt.nz/act/public/2001/84/en/latest/sections/DLM115004/"
    unit = NZD

    def formula(person, period, parameters):
        receiving_super = np.asarray(
            entity_values(person, "receiving_nz_super", period), dtype=bool
        )
        age = entity_values(person, "age", period)
        has_partner = np.asarray(
            entity_values(person, "has_partner", period), dtype=bool
        )
        living_alone = np.asarray(
            entity_values(person, "living_alone", period), dtype=bool
        )
        p = parameters(period).gov.msd.superannuation.payment_rates

        rate = where(
            has_partner,
            p.rates.couple_each,
            where(living_alone, p.rates.single_living_alone, p.rates.single_sharing),
        )
        eligible = receiving_super & (age >= p.eligibility.age_threshold)
        return where(eligible, rate * WEEKS_IN_YEAR, 0)

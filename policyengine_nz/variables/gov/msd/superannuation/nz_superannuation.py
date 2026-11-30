"""New Zealand Superannuation payment calculation."""

from policyengine_nz.model_api import *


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
        "Annualised gross standard rate for a full-year NZ Super recipient. "
        "Bare year labels refer to the tax year ending on 31 March of that "
        "year. The amount is 52 times the weekly rate in force on the period's "
        "first day, so a period that spans 1 April keeps the earlier rate. The "
        "rates start with the 2022-23 tax year (period 2023); earlier periods "
        "raise an error."
    )
    reference = "https://www.legislation.govt.nz/act/public/2001/84/en/latest/sections/DLM115004/"
    unit = NZD

    def formula(person, period, parameters):
        receiving_super = person("receiving_nz_super", period)
        age = person("age", period)
        has_partner = person("has_partner", period)
        living_alone = person("living_alone", period)
        p = parameters(period).gov.msd.superannuation.payment_rates

        rate = where(
            has_partner,
            p.rates.couple_each,
            where(living_alone, p.rates.single_living_alone, p.rates.single_sharing),
        )
        eligible = receiving_super & (age >= p.eligibility.age_threshold)
        return where(eligible, rate * WEEKS_IN_YEAR, 0)

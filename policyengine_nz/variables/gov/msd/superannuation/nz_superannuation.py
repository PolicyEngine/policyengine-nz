"""New Zealand Superannuation payment calculation."""

from datetime import date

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
    documentation = "Annualised gross standard rate for a full-year NZ Super recipient"
    reference = "https://www.legislation.govt.nz/act/public/2001/84/en/latest/sections/DLM115004/"
    unit = NZD

    def formula(person, period, parameters):
        receiving_super = person("receiving_nz_super", period)
        age = person("age", period)
        has_partner = person("has_partner", period)
        living_alone = person("living_alone", period)
        p = parameters(period).gov.msd.superannuation.payment_rates

        def weekly_rate(rates):
            return where(
                has_partner,
                rates.couple_each,
                where(living_alone, rates.single_living_alone, rates.single_sharing),
            )

        rate = weekly_rate(p.rates)
        start = period.start.date
        april_year = start.year + (start.month >= 4)
        next_adjustment = date(april_year, 4, 1)
        if next_adjustment <= period.stop.date:
            # Weight each rate by the share of the period for which it applies.
            fraction_before = (next_adjustment - start).days / period.days
            new_rates = parameters(
                next_adjustment.isoformat()
            ).gov.msd.superannuation.payment_rates.rates
            rate = rate * fraction_before + weekly_rate(new_rates) * (
                1 - fraction_before
            )

        eligible = receiving_super & (age >= p.eligibility.age_threshold)
        return where(eligible, rate * WEEKS_IN_YEAR, 0)

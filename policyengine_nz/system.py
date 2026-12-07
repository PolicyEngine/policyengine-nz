"""
New Zealand tax and benefit system implementation.

This module defines the main tax-benefit system class that loads all
parameters and variables for New Zealand's social and fiscal policies.
"""

from pathlib import Path

from policyengine_core import periods
from policyengine_core.errors import SituationParsingError
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

from policyengine_nz.entities import entities


COUNTRY_DIR = Path(__file__).parent


class NewZealandTaxBenefitSystem(TaxBenefitSystem):
    """
    The New Zealand tax and benefit system.

    This class holds the model's rules: income tax, the ACC Earners' Levy,
    the Working for Families credits, Jobseeker Support, NZ Superannuation
    and the Accommodation Supplement, with the GST and KiwiSaver values as
    parameters that no formula uses yet.
    """

    entities = entities
    parameters_dir = COUNTRY_DIR / "parameters"
    variables_dir = COUNTRY_DIR / "variables"
    auto_carry_over_input_variables = True
    basic_inputs = [
        "age",
        "employment_income",
        "self_employment_income",
        "investment_income",
        "rental_income",
        "benefit_income",
        "is_disabled",
        "is_carer",
        "is_student",
        "rent",
        "region",
        "accommodation_costs",
    ]

    def __init__(self, reform=None):
        """
        Initialize the New Zealand tax-benefit system.

        Args:
            reform: Optional reform to apply to the baseline system
        """
        super().__init__(entities)

        # Apply reform if provided
        if reform is not None:
            self.apply_reform(reform)

    def preprocess_situation(self, situation: dict, default_period=None) -> dict:
        """Reject non-eternal annual or monthly inputs whose period loses its start day."""
        # Core can invoke this hook with a Reform as self.
        situation = TaxBenefitSystem.preprocess_situation(
            self, situation, default_period
        )
        for entity in self.entities:
            instances = situation.get(entity.plural)
            if not isinstance(instances, dict):
                continue
            for entity_id, inputs in instances.items():
                if not isinstance(inputs, dict):
                    continue
                for name, values in inputs.items():
                    variable = self.variables.get(name)
                    if (
                        variable is None
                        or variable.entity.key != entity.key
                        or variable.definition_period == periods.ETERNITY
                    ):
                        continue
                    if not isinstance(values, dict):
                        if default_period is None:
                            continue
                        values = {default_period: values}
                    for key, value in values.items():
                        if value is None:
                            continue
                        try:
                            period = periods.period(key)
                        except ValueError:
                            continue
                        if (
                            period.unit in (periods.YEAR, periods.MONTH)
                            and period.start.day != 1
                        ):
                            raise SituationParsingError(
                                [entity.plural, entity_id, name, str(key)],
                                "Annual and monthly input periods must start on the first day of a month.",
                            )
        if (
            "benefit_unit_is_explicit" in self.variables
            and isinstance(situation.get("people"), dict)
            and situation["people"]
            and situation.get("benefit_units") is None
            and situation.get("benefit_unit") is None
        ):
            situation = dict(situation)
            people = {}
            for person_id, person_inputs in situation["people"].items():
                if isinstance(person_inputs, dict):
                    updated = dict(person_inputs)
                    updated.setdefault("benefit_unit_is_explicit", {"ETERNITY": False})
                    people[person_id] = updated
                else:
                    people[person_id] = person_inputs
            situation["people"] = people
        return situation


# Alias for consistency with other PolicyEngine countries
CountryTaxBenefitSystem = NewZealandTaxBenefitSystem

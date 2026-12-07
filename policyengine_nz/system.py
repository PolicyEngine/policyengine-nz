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
                    updated["benefit_unit_is_explicit"] = {"ETERNITY": False}
                    people[person_id] = updated
                else:
                    people[person_id] = person_inputs
            situation["people"] = people
        if (
            "taxable_income_is_explicit" in self.variables
            and isinstance(situation.get("people"), dict)
            and situation["people"]
        ):
            people_dict = situation["people"]
            explicit_by_person: dict[str, dict[str, bool]] = {}
            for person_id, person_inputs in people_dict.items():
                if not isinstance(person_inputs, dict):
                    continue
                if "taxable_income" not in person_inputs:
                    continue
                ti_vals = person_inputs["taxable_income"]
                if ti_vals is None:
                    continue
                if not isinstance(ti_vals, dict):
                    if default_period is not None:
                        p_key = str(periods.period(default_period))
                        explicit_by_person.setdefault(person_id, {})[p_key] = True
                else:
                    for p_str, val in ti_vals.items():
                        if val is None:
                            continue
                        try:
                            p_key = str(periods.period(p_str))
                        except ValueError:
                            continue
                        explicit_by_person.setdefault(person_id, {})[p_key] = True

            axes = situation.get("axes")
            new_axes = None
            if isinstance(axes, list):
                axes_changed = False
                built_axes = []
                for parallel_axes in axes:
                    if not isinstance(parallel_axes, list):
                        built_axes.append(parallel_axes)
                        continue
                    built_group = list(parallel_axes)
                    for axis in parallel_axes:
                        if not isinstance(axis, dict):
                            continue
                        if axis.get("name") != "taxable_income":
                            continue
                        axis_period_raw = axis.get("period") or default_period
                        if axis_period_raw is None:
                            continue
                        try:
                            p_key = str(periods.period(axis_period_raw))
                        except ValueError:
                            continue
                        axis_idx = int(axis.get("index", 0))
                        built_group.append(
                            {
                                "name": "taxable_income_is_explicit",
                                "count": axis["count"],
                                "min": 1,
                                "max": 1,
                                "period": p_key,
                                "index": axis_idx,
                            }
                        )
                        axes_changed = True
                    built_axes.append(built_group)
                if axes_changed:
                    new_axes = built_axes

            if explicit_by_person or new_axes is not None:
                situation = dict(situation)
                people = {}
                for person_id, person_inputs in people_dict.items():
                    if isinstance(person_inputs, dict):
                        updated = dict(person_inputs)
                        updated.pop("taxable_income_is_explicit", None)
                        if person_id in explicit_by_person:
                            updated["taxable_income_is_explicit"] = dict(
                                explicit_by_person[person_id]
                            )
                        people[person_id] = updated
                    else:
                        people[person_id] = person_inputs
                situation["people"] = people
                if new_axes is not None:
                    situation["axes"] = new_axes
        return situation


# Alias for consistency with other PolicyEngine countries
CountryTaxBenefitSystem = NewZealandTaxBenefitSystem

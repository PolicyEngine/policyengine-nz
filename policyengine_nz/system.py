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
        if isinstance(situation.get("people"), dict) and situation["people"]:
            situation = self._mark_omitted_partial_inputs(
                situation, default_period, ("taxable_income",)
            )
        return situation

    def _mark_omitted_partial_inputs(
        self, situation: dict, default_period, variable_names: tuple[str, ...]
    ) -> dict:
        """Mark omitted per-person slots with IEEE -0.0 when another person supplies a period.

        PolicyEngine Core distinguishes -0.0 from +0.0 via ``numpy.signbit`` in
        both storage and ``Holder._input_unchanged``, so omitted slots remain
        distinguishable from explicit ``0`` across ``Simulation``,
        ``SimulationBuilder.build_from_dict``, YAML tests, ``axes``,
        ``apply_reform``, ``drop_computed_arrays``, and warm-branch
        ``set_input`` cache invalidation.
        """
        people_dict = situation["people"]
        person_ids = list(people_dict.keys())
        axes = situation.get("axes")

        for var_name in variable_names:
            if var_name not in self.variables:
                continue
            # Map canonical period key -> set of explicit person_ids
            explicit_by_period: dict[str, set[str]] = {}

            def _canon_key(raw_key):
                p = periods.period(raw_key)
                if p.unit == periods.MONTH and p.size == 12 and p.start.day == 1:
                    return str(periods.Period((periods.YEAR, p.start, 1)))
                return str(p)

            for person_id, person_inputs in people_dict.items():
                if not isinstance(person_inputs, dict) or var_name not in person_inputs:
                    continue
                vals = person_inputs[var_name]
                if vals is None:
                    continue
                if not isinstance(vals, dict):
                    if default_period is not None:
                        try:
                            ckey = _canon_key(default_period)
                        except ValueError:
                            continue
                        explicit_by_period.setdefault(ckey, set()).add(person_id)
                else:
                    for p_str, val in vals.items():
                        if val is None:
                            continue
                        try:
                            ckey = _canon_key(p_str)
                        except ValueError:
                            continue
                        explicit_by_period.setdefault(ckey, set()).add(person_id)

            if isinstance(axes, list):
                for parallel_axes in axes:
                    if not isinstance(parallel_axes, list):
                        continue
                    for axis in parallel_axes:
                        if not isinstance(axis, dict) or axis.get("name") != var_name:
                            continue
                        axis_period_raw = axis.get("period") or default_period
                        if axis_period_raw is None:
                            continue
                        try:
                            ckey = _canon_key(axis_period_raw)
                        except ValueError:
                            continue
                        axis_idx = int(axis.get("index", 0))
                        if 0 <= axis_idx < len(person_ids):
                            explicit_by_period.setdefault(ckey, set()).add(
                                person_ids[axis_idx]
                            )

            partial_periods = {
                ckey: explicit_ids
                for ckey, explicit_ids in explicit_by_period.items()
                if 0 < len(explicit_ids) < len(person_ids)
            }
            if not partial_periods:
                continue

            situation = dict(situation)
            people = {}
            for person_id, person_inputs in situation["people"].items():
                if not isinstance(person_inputs, dict):
                    people[person_id] = person_inputs
                    continue
                updated = dict(person_inputs)
                raw_vals = updated.get(var_name)
                if raw_vals is None:
                    new_vals = {}
                elif isinstance(raw_vals, dict):
                    new_vals = {}
                    for k, v in raw_vals.items():
                        if v is None:
                            continue
                        if (
                            isinstance(v, (int, float))
                            and not isinstance(v, bool)
                            and v == 0
                        ):
                            v = 0.0
                        try:
                            ckey = _canon_key(k)
                        except ValueError:
                            new_vals[k] = v
                            continue
                        target_k = ckey if ckey in partial_periods else k
                        new_vals[target_k] = v
                else:
                    v = raw_vals
                    if (
                        isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and v == 0
                    ):
                        v = 0.0
                    ckey = _canon_key(default_period)
                    new_vals = {
                        ckey if ckey in partial_periods else str(default_period): v
                    }

                for ckey, explicit_ids in partial_periods.items():
                    if person_id not in explicit_ids:
                        new_vals[ckey] = -0.0

                updated[var_name] = new_vals
                people[person_id] = updated
            situation["people"] = people
            people_dict = people
        return situation


# Alias for consistency with other PolicyEngine countries
CountryTaxBenefitSystem = NewZealandTaxBenefitSystem

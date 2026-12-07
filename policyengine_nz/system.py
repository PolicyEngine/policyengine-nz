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
            situation = self._canonicalize_annual_period_aliases(
                situation, default_period
            )
            situation = self._relocate_partial_formula_overrides(
                situation, default_period, ("taxable_income",)
            )
        return situation

    @staticmethod
    def _canonical_annual_alias(raw_key) -> str | None:
        """Return canonical annual period string if ``raw_key`` is a 12-month first-of-month alias."""
        try:
            p = periods.period(raw_key)
        except ValueError:
            return None
        if p.unit == periods.MONTH and p.size == 12 and p.start.day == 1:
            return str(periods.Period((periods.YEAR, p.start, 1)))
        return None

    def _canonicalize_annual_period_aliases(
        self, situation: dict, default_period
    ) -> dict:
        """Canonicalize 12-month first-of-month aliases on YEAR variables and axes.

        Prevents Core's ``set_input_divide_by_period`` from overwriting an
        annual ``"2027"`` entry when another person or axis supplies the
        equivalent ``"month:2027-01:12"`` alias.
        """
        default_alias = (
            self._canonical_annual_alias(default_period)
            if default_period is not None
            else None
        )
        changed = False
        people = {}
        for person_id, person_inputs in situation["people"].items():
            if not isinstance(person_inputs, dict):
                people[person_id] = person_inputs
                continue
            updated = None
            for name, vals in person_inputs.items():
                var = self.variables.get(name)
                if (
                    var is None
                    or var.entity.key != "person"
                    or var.definition_period != periods.YEAR
                    or vals is None
                ):
                    continue
                if isinstance(vals, dict):
                    has_alias = any(
                        self._canonical_annual_alias(k) is not None for k in vals
                    )
                    if not has_alias:
                        continue
                    new_vals = {}
                    for k, v in vals.items():
                        ckey = self._canonical_annual_alias(k)
                        new_vals[ckey if ckey is not None else k] = v
                    if updated is None:
                        updated = dict(person_inputs)
                    updated[name] = new_vals
                    changed = True
                elif default_alias is not None:
                    if updated is None:
                        updated = dict(person_inputs)
                    updated[name] = {default_alias: vals}
                    changed = True
            people[person_id] = updated if updated is not None else person_inputs

        axes = situation.get("axes")
        new_axes = None
        if isinstance(axes, list):
            axes_changed = False
            rebuilt_axes = []
            for parallel_axes in axes:
                if not isinstance(parallel_axes, list):
                    rebuilt_axes.append(parallel_axes)
                    continue
                rebuilt_group = []
                for axis in parallel_axes:
                    if not isinstance(axis, dict):
                        rebuilt_group.append(axis)
                        continue
                    var = self.variables.get(axis.get("name"))
                    if (
                        var is not None
                        and var.entity.key == "person"
                        and var.definition_period == periods.YEAR
                    ):
                        raw_p = axis.get("period")
                        ckey = (
                            self._canonical_annual_alias(raw_p)
                            if raw_p is not None
                            else default_alias
                        )
                        if ckey is not None:
                            new_axis = dict(axis)
                            new_axis["period"] = ckey
                            rebuilt_group.append(new_axis)
                            axes_changed = True
                            continue
                    rebuilt_group.append(axis)
                rebuilt_axes.append(rebuilt_group)
            if axes_changed:
                new_axes = rebuilt_axes
                changed = True

        if not changed:
            return situation
        situation = dict(situation)
        situation["people"] = people
        if new_axes is not None:
            situation["axes"] = new_axes
        return situation

    def _relocate_partial_formula_overrides(
        self, situation: dict, default_period, variable_names: tuple[str, ...]
    ) -> dict:
        """Move partial multi-person formula overrides to companion carrier variables.

        When only a subset of people supplies an input for a formula variable
        like ``taxable_income`` at a period, moving those entries to
        ``<var>_partial_override`` and ``<var>_has_partial_override`` leaves
        ``<var>`` unset as an input for that period. Omitted people therefore
        keep Core's full formula, ``defined_for``, and reformed default-value
        evaluation, explicit ``-0.0`` or ``"-0.0"`` overrides never collide
        with a sentinel, and a subsequent ``set_input`` on a warm branch always
        invalidates cached values.
        """
        people_dict = situation["people"]
        person_ids = list(people_dict.keys())
        axes = situation.get("axes")

        for var_name in variable_names:
            override_var = f"{var_name}_partial_override"
            mask_var = f"{var_name}_has_partial_override"
            if (
                var_name not in self.variables
                or override_var not in self.variables
                or mask_var not in self.variables
            ):
                continue

            explicit_by_period: dict[str, set[str]] = {}
            for person_id, person_inputs in people_dict.items():
                if not isinstance(person_inputs, dict) or var_name not in person_inputs:
                    continue
                vals = person_inputs[var_name]
                if vals is None:
                    continue
                if not isinstance(vals, dict):
                    if default_period is not None:
                        try:
                            ckey = str(periods.period(default_period))
                        except ValueError:
                            continue
                        explicit_by_period.setdefault(ckey, set()).add(person_id)
                else:
                    for p_str, val in vals.items():
                        if val is None:
                            continue
                        try:
                            ckey = str(periods.period(p_str))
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
                            ckey = str(periods.period(axis_period_raw))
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
                kept_vals = {}
                moved_vals = {}
                if isinstance(raw_vals, dict):
                    for k, v in raw_vals.items():
                        if v is None:
                            continue
                        try:
                            ckey = str(periods.period(k))
                        except ValueError:
                            kept_vals[k] = v
                            continue
                        if ckey in partial_periods:
                            moved_vals[ckey] = v
                        else:
                            kept_vals[k] = v
                elif raw_vals is not None and default_period is not None:
                    ckey = str(periods.period(default_period))
                    if ckey in partial_periods:
                        moved_vals[ckey] = raw_vals
                    else:
                        kept_vals[str(default_period)] = raw_vals

                if kept_vals:
                    updated[var_name] = kept_vals
                else:
                    updated.pop(var_name, None)

                if moved_vals:
                    existing_ov = updated.get(override_var)
                    if isinstance(existing_ov, dict):
                        merged_ov = dict(existing_ov)
                        merged_ov.update(moved_vals)
                        updated[override_var] = merged_ov
                    else:
                        updated[override_var] = moved_vals

                existing_mask = updated.get(mask_var)
                mask_vals = (
                    dict(existing_mask) if isinstance(existing_mask, dict) else {}
                )
                for ckey, explicit_ids in partial_periods.items():
                    mask_vals[ckey] = person_id in explicit_ids
                updated[mask_var] = mask_vals
                people[person_id] = updated

            situation["people"] = people
            people_dict = people

            if isinstance(axes, list):
                rebuilt_axes = []
                for parallel_axes in axes:
                    if not isinstance(parallel_axes, list):
                        rebuilt_axes.append(parallel_axes)
                        continue
                    rebuilt_group = []
                    for axis in parallel_axes:
                        if isinstance(axis, dict) and axis.get("name") == var_name:
                            axis_period_raw = axis.get("period") or default_period
                            if axis_period_raw is not None:
                                try:
                                    ckey = str(periods.period(axis_period_raw))
                                except ValueError:
                                    ckey = None
                                if ckey in partial_periods:
                                    new_axis = dict(axis)
                                    new_axis["name"] = override_var
                                    new_axis["period"] = ckey
                                    rebuilt_group.append(new_axis)
                                    continue
                        rebuilt_group.append(axis)
                    rebuilt_axes.append(rebuilt_group)
                situation["axes"] = rebuilt_axes
                axes = rebuilt_axes

        return situation


# Alias for consistency with other PolicyEngine countries
CountryTaxBenefitSystem = NewZealandTaxBenefitSystem

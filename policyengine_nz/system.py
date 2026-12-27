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
    Its rules include Disability Allowance and Child Disability Allowance.

    This class holds the model's rules: income tax, the independent earner
    tax credit, FamilyBoost, student loan repayments, the ACC Earners' Levy,
    KiwiSaver contributions, the Working for Families credits, Jobseeker
    Support, Sole Parent Support, Supported Living Payment, Youth Payment,
    Young Parent Payment, NZ Superannuation, the Accommodation Supplement and
    the Winter Energy Payment, with the GST rate as a parameter that no
    formula uses yet.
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
            situation = NewZealandTaxBenefitSystem._canonicalize_annual_period_aliases(
                self, situation, default_period
            )
            situation = NewZealandTaxBenefitSystem._relocate_partial_formula_overrides(
                self,
                situation,
                default_period,
                (
                    "taxable_income",
                    "kiwisaver_employee_contribution",
                    "kiwisaver_member",
                    "kiwisaver_pre_2009_member",
                    "kiwisaver_on_savings_suspension",
                    "supported_living_payment",
                    "supported_living_payment_tax",
                    "youth_payment",
                    "youth_payment_tax",
                    "young_parent_payment",
                    "young_parent_payment_tax",
                    "paid_parental_leave",
                    "paid_parental_leave_weekly_rate",
                    "orphans_benefit",
                    "unsupported_childs_benefit",
                    "disability_allowance",
                    "child_disability_allowance",
                ),
            )
            situation = NewZealandTaxBenefitSystem._mark_partial_explicit_flags(
                self,
                situation,
                default_period,
                (
                    "employment_income",
                    "kiwisaver_gross_salary_or_wages",
                    "kiwisaver_employee_rate",
                    "kiwisaver_has_rate_reduction",
                ),
            )
        return situation

    @staticmethod
    def _canonical_annual_alias(raw_key) -> str | None:
        """Return canonical annual period string for YEAR or 12-month first-of-month keys."""
        try:
            p = periods.period(raw_key)
        except ValueError:
            return None
        if p.unit == periods.YEAR and p.size == 1 and p.start.day == 1:
            return str(p)
        if p.unit == periods.MONTH and p.size == 12 and p.start.day == 1:
            return str(periods.Period((periods.YEAR, p.start, 1)))
        return None

    def _canonicalize_annual_period_aliases(
        self, situation: dict, default_period
    ) -> dict:
        """Canonicalize equivalent annual period keys on YEAR variables and axes.

        Unifies ``2027``, ``"2027"``, ``"year:2027"``, and ``"month:2027-01:12"``
        so Core loads all records for the same annual period together, and drops
        null aliases so trailing ``None`` entries never erase non-null values.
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
                    needs_norm = any(
                        (ckey := self._canonical_annual_alias(k)) is not None
                        and (ckey != k or v is None)
                        for k, v in vals.items()
                    )
                    if not needs_norm:
                        continue
                    new_vals = {}
                    for k, v in vals.items():
                        if v is None:
                            continue
                        ckey = self._canonical_annual_alias(k)
                        new_vals[ckey if ckey is not None else k] = v
                    if updated is None:
                        updated = dict(person_inputs)
                    updated[name] = new_vals
                    changed = True
                elif default_alias is not None and default_alias != default_period:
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
                        if ckey is not None and ckey != raw_p:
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
        """Preserve per-person partial overrides on formula variables.

        - When the variable's active formula for a partial period supports
          partial-override relocation (baseline NZ formulas), moves that
          period's inputs into ``<var>_partial_override`` and
          ``<var>_has_partial_override`` so omitted people keep formula
          evaluation and warm-branch ``set_input`` always invalidates caches.
        - When the variable is neutralized or ended for that period, leaves
          Core's native handling intact.
        - When a reform replaces the variable with a formula-free default,
          fills omitted slots directly with ``var.default_value`` so both
          ``calculate(var)`` and downstream formulas see the reformed default
          for omitted rows and the explicit override for supplied rows.
        - When a reform replaces the variable with a custom formula, keeps
          explicit inputs on ``<var>`` (preserving ``calculate(var)`` /
          ``income_tax`` on overridden rows) and records
          ``<var>_has_partial_override`` so downstream NZ formulas can evaluate
          the reformed formula for omitted rows.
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
            var = self.variables[var_name]
            if getattr(var, "is_neutralized", False):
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
                # The youth payments' formulas also check the grants of people
                # with an entered amount, so they run when everybody has one.
                if (
                    len(explicit_ids) < len(person_ids)
                    or var_name.startswith(("youth_payment", "young_parent_payment"))
                )
                and (
                    getattr(var, "end", None) is None
                    or periods.period(ckey).start.date <= var.end
                )
            }
            if not partial_periods:
                continue

            relocate_periods: dict[str, set[str]] = {}
            fill_default_periods: dict[str, set[str]] = {}
            custom_formula_periods: dict[str, set[str]] = {}
            has_declarative = bool(
                getattr(var, "adds", None) or getattr(var, "subtracts", None)
            )
            has_defined_for = getattr(var, "defined_for", None) is not None
            for ckey, explicit_ids in partial_periods.items():
                formula_fn = var.get_formula(periods.period(ckey))
                if (
                    formula_fn is not None
                    and getattr(
                        formula_fn, "_supports_partial_override_relocation", False
                    )
                    and not has_defined_for
                    and not has_declarative
                ):
                    relocate_periods[ckey] = explicit_ids
                elif formula_fn is None and not has_declarative:
                    if var.default_value != 0:
                        fill_default_periods[ckey] = explicit_ids
                else:
                    custom_formula_periods[ckey] = explicit_ids

            if (
                not relocate_periods
                and not fill_default_periods
                and not custom_formula_periods
            ):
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
                        if ckey in relocate_periods:
                            moved_vals[ckey] = v
                        else:
                            kept_vals[ckey] = v
                elif raw_vals is not None and default_period is not None:
                    ckey = str(periods.period(default_period))
                    if ckey in relocate_periods:
                        moved_vals[ckey] = raw_vals
                    else:
                        kept_vals[ckey] = raw_vals

                for ckey, explicit_ids in fill_default_periods.items():
                    if person_id not in explicit_ids:
                        kept_vals[ckey] = var.default_value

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

                masked_periods = {**relocate_periods, **custom_formula_periods}
                if masked_periods:
                    existing_mask = updated.get(mask_var)
                    mask_vals = (
                        dict(existing_mask) if isinstance(existing_mask, dict) else {}
                    )
                    for ckey, explicit_ids in masked_periods.items():
                        mask_vals[ckey] = person_id in explicit_ids
                    updated[mask_var] = mask_vals
                people[person_id] = updated

            situation["people"] = people
            people_dict = people

            if relocate_periods and isinstance(axes, list):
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
                                if ckey in relocate_periods:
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

    def _collect_partial_explicit_periods(
        self, people_dict: dict, axes, default_period, var_name: str
    ) -> dict[str, set[str]]:
        """Return canonical period -> explicit person_id set for partial multi-person inputs."""
        person_ids = list(people_dict.keys())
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

        return {
            ckey: explicit_ids
            for ckey, explicit_ids in explicit_by_period.items()
            if 0 < len(explicit_ids) < len(person_ids)
        }

    def _mark_partial_explicit_flags(
        self, situation: dict, default_period, variable_names: tuple[str, ...]
    ) -> dict:
        """Record ``<var>_is_explicit`` masks for partial multi-person input periods."""
        people_dict = situation["people"]
        axes = situation.get("axes")
        for var_name in variable_names:
            flag_var = f"{var_name}_is_explicit"
            if var_name not in self.variables or flag_var not in self.variables:
                continue
            partial_periods = (
                NewZealandTaxBenefitSystem._collect_partial_explicit_periods(
                    self, people_dict, axes, default_period, var_name
                )
            )
            if not partial_periods:
                continue
            situation = dict(situation)
            people = {}
            for person_id, person_inputs in situation["people"].items():
                if not isinstance(person_inputs, dict):
                    people[person_id] = person_inputs
                    continue
                updated = dict(person_inputs)
                existing = updated.get(flag_var)
                flags = dict(existing) if isinstance(existing, dict) else {}
                for ckey, explicit_ids in partial_periods.items():
                    flags[ckey] = person_id in explicit_ids
                updated[flag_var] = flags
                people[person_id] = updated
            situation["people"] = people
            people_dict = people
        return situation


# Alias for consistency with other PolicyEngine countries
CountryTaxBenefitSystem = NewZealandTaxBenefitSystem

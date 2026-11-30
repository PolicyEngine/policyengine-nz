"""
New Zealand tax and benefit system implementation.

This module defines the main tax-benefit system class that loads all
parameters and variables for New Zealand's social and fiscal policies.
"""

from functools import cache
from pathlib import Path

from policyengine_core import periods
from policyengine_core.errors import PeriodMismatchError
from policyengine_core.holders import Holder
from policyengine_core.populations import GroupPopulation, Population
from policyengine_core.simulations import Microsimulation, Simulation
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

from policyengine_nz.entities import entities


COUNTRY_DIR = Path(__file__).parent
_ACCOMMODATION_SUPPLEMENT_PREFIX = "accommodation_supplement_"
_DAY_ONLY_OUTPUTS = frozenset(
    {
        "accommodation_supplement_weekly_rate_before_abatement",
        "accommodation_supplement_meets_cash_assets_test",
    }
)


def _is_single_day(period):
    return period is not None and period.unit == periods.DAY and period.size == 1


def _require_day_input(variable_name, period):
    if not _is_single_day(period):
        raise PeriodMismatchError(
            variable_name,
            period,
            periods.DAY,
            f"Set {variable_name} for a single day in the assessment week (got {period}).",
        )


@cache
def _simulation_with_period_checks(simulation_type):
    class SimulationWithPeriodChecks(simulation_type):
        __slots__ = ()
        _checks_accommodation_supplement_periods = True

        def _calculate(self, variable_name, period=None):
            if variable_name in _DAY_ONLY_OUTPUTS and not _is_single_day(period):
                raise ValueError(
                    f"{variable_name} returns a weekly amount or a Boolean for a day "
                    f"in the assessment week. Please evaluate it for a day (got {period})."
                )
            return super()._calculate(variable_name, period)

        def calculate_add(self, variable_name, *args, **kwargs):
            if variable_name in _DAY_ONLY_OUTPUTS:
                raise ValueError(
                    f"Aggregation is undefined for {variable_name}. "
                    "Use calculate for a day in the assessment week."
                )
            return super().calculate_add(variable_name, *args, **kwargs)

        def set_input(self, variable_name, period, value):
            if variable_name.startswith(_ACCOMMODATION_SUPPLEMENT_PREFIX):
                variable = self.tax_benefit_system.get_variable(
                    variable_name, check_existence=True
                )
                if variable.definition_period == periods.DAY:
                    period = periods.period(period)
                    _require_day_input(variable_name, period)
            return super().set_input(variable_name, period, value)

    class_name = f"_NewZealand{simulation_type.__name__}"
    SimulationWithPeriodChecks.__name__ = class_name
    SimulationWithPeriodChecks.__qualname__ = class_name
    return SimulationWithPeriodChecks


# Keep core's two simulation types importable by name for pickling.
_NewZealandSimulation = _simulation_with_period_checks(Simulation)
_NewZealandMicrosimulation = _simulation_with_period_checks(Microsimulation)


class _DayInputHolder(Holder):
    def set_input(self, period, array, branch_name="default"):
        period = periods.period(period)
        _require_day_input(self.variable.name, period)
        return super().set_input(period, array, branch_name)


class _NewZealandPersonPopulation(Population):
    def get_holder(self, variable_name):
        if not variable_name.startswith(_ACCOMMODATION_SUPPLEMENT_PREFIX):
            return super().get_holder(variable_name)

        self.entity.check_variable_defined_for_entity(variable_name)
        if variable_name not in self._holders:
            variable = self.entity.get_variable(variable_name)
            holder_type = (
                _DayInputHolder if variable.definition_period == periods.DAY else Holder
            )
            self._holders[variable_name] = holder_type(variable, self)
        return self._holders[variable_name]


class NewZealandTaxBenefitSystem(TaxBenefitSystem):
    """
    The New Zealand tax and benefit system.

    This class represents the complete New Zealand tax and benefit system,
    including income tax, GST, ACC, Working for Families, benefits,
    and other social assistance programs.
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

    @property
    def simulation(self):
        return self._simulation

    @simulation.setter
    def simulation(self, simulation):
        # Core registers the simulation here even when its builder constructs it.
        # Keep the checks on the instance's class so core clones inherit them.
        if simulation is not None and not getattr(
            simulation, "_checks_accommodation_supplement_periods", False
        ):
            simulation.__class__ = _simulation_with_period_checks(type(simulation))
        self._simulation = simulation

    def instantiate_entities(self):
        # The entity-based situation builder writes inputs directly to holders.
        person = _NewZealandPersonPopulation(self.person_entity)
        return {
            person.entity.key: person,
            **{
                entity.key: GroupPopulation(entity, person)
                for entity in self.group_entities
            },
        }

    # Entity properties are handled by parent class


# Alias for consistency with other PolicyEngine countries
CountryTaxBenefitSystem = NewZealandTaxBenefitSystem

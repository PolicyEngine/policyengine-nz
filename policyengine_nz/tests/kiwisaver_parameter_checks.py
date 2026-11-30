"""Test-only reform that exposes KiwiSaver parameters to the YAML tests.

The YAML runner checks variables, not parameters, so this reform adds two
test variables: one holds a dotted path under
``gov.ird.kiwisaver.contribution_rates.rates`` and the other returns that
parameter's value on each date. The baseline system never loads it; only
``policy/baseline/test_kiwisaver.yaml`` applies it through ``reforms:``.
"""

from functools import reduce

from policyengine_nz.model_api import DAY, ETERNITY, Person, Reform, Variable, np


class kiwisaver_parameter_path(Variable):
    label = "KiwiSaver parameter path"
    value_type = str
    entity = Person
    definition_period = ETERNITY


class kiwisaver_parameter_value(Variable):
    label = "KiwiSaver parameter value"
    value_type = float
    entity = Person
    definition_period = DAY

    def formula(person, period, parameters):
        rates = parameters(period).gov.ird.kiwisaver.contribution_rates.rates
        paths = person("kiwisaver_parameter_path", period)
        return np.array([reduce(getattr, path.split("."), rates) for path in paths])


class KiwiSaverParameterChecks(Reform):
    """Expose dated parameters to the YAML runner for these tests."""

    def apply(self):
        self.add_variables(kiwisaver_parameter_path, kiwisaver_parameter_value)

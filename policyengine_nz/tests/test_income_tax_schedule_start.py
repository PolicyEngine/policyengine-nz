"""The income tax schedule starts with the 2021-22 tax year (period 2022)."""

import pytest
from policyengine_core.simulations import Simulation
from policyengine_nz import NewZealandTaxBenefitSystem


def _income_tax(period):
    situation = {"people": {"person": {"taxable_income": {str(period): 50_000}}}}
    simulation = Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )
    return simulation.calculate("income_tax", period)[0]


def test_period_before_schedule_start_raises():
    with pytest.raises(ValueError, match=r"2021-22 tax year \(period 2022\)"):
        _income_tax(2021)


def test_first_modeled_period_has_a_schedule():
    assert _income_tax(2022) == pytest.approx(8_020, abs=0.01)

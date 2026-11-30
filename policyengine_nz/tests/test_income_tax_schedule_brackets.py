"""Check which income tax brackets are live in each tax year.

A bracket whose threshold is null is skipped, so a reform to it does nothing.
These tests pin the live brackets for each period and check that a rate
change on each live bracket moves tax, while one on a stopped bracket does not.
"""

import pytest
from policyengine_core.periods import instant
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem

# Period N is the tax year ending 31 March N.
LIVE_BRACKETS = {
    2022: [0, 1, 3, 5, 7],
    2024: [0, 1, 3, 5, 7],
    2025: [0, 1, 2, 3, 4, 5, 6, 7],
    2026: [0, 2, 4, 6, 7],
    2027: [0, 2, 4, 6, 7],
}
BASELINE = NewZealandTaxBenefitSystem()


def _brackets(period):
    return BASELINE.parameters.gov.ird.income_tax.schedule.brackets, f"{period}-01-01"


@pytest.mark.parametrize("period", sorted(LIVE_BRACKETS))
def test_live_brackets(period):
    brackets, at = _brackets(period)
    live = [i for i, b in enumerate(brackets) if b.threshold(at) is not None]
    assert live == LIVE_BRACKETS[period]


def _raise_rate(index, period, increase=0.05):
    start, stop = instant(f"{period - 1}-04-01"), instant(f"{period}-03-31")

    class RaiseRate(Reform):
        def apply(self):
            def modify(parameters):
                rate = parameters.gov.ird.income_tax.schedule.brackets[index].rate
                current = rate(f"{period}-01-01") or 0
                rate.update(start=start, stop=stop, value=current + increase)
                return parameters

            self.modify_parameters(modify)

    return RaiseRate


def _income_tax(system, period, taxable_income):
    situation = {
        "people": {"person": {"taxable_income": {str(period): taxable_income}}}
    }
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    return simulation.calculate("income_tax", period)[0]


@pytest.mark.parametrize("period", sorted(LIVE_BRACKETS))
@pytest.mark.parametrize("index", range(8))
def test_rate_reform_moves_tax_only_on_live_brackets(period, index):
    brackets, at = _brackets(period)
    # An income $1,000 above this bracket's threshold; for a bracket not live in
    # this period, its threshold in 2024-25, when all eight brackets apply.
    threshold = brackets[index].threshold(at)
    if threshold is None:
        threshold = brackets[index].threshold("2025-01-01")
    income = threshold + 1_000
    baseline = _income_tax(BASELINE, period, income)
    reformed = _income_tax(
        _raise_rate(index, period)(NewZealandTaxBenefitSystem()), period, income
    )
    if index in LIVE_BRACKETS[period]:
        assert reformed == pytest.approx(baseline + 0.05 * 1_000, abs=0.01)
    else:
        assert reformed == pytest.approx(baseline, abs=0.01)

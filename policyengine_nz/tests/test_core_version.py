"""The policyengine-core behaviour that the model relies on.

pyproject.toml requires policyengine-core 3.38.0 or later. Each test's comment
says how Core 3.20.0, the version the lock pinned before, behaved. The two
tests marked xfail check behaviour that Core 3.38.0 still lacks, which
policyengine-core#526 tracks. They fail as expected until Core changes, and
then pass, which strict xfail reports as a failure, so the marks come off.
"""

import numpy as np
import pytest
from policyengine_core import periods
from policyengine_core.errors import SituationParsingError
from policyengine_core.experimental import MemoryConfig
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.warnings import MemoryConfigWarning

from policyengine_nz import NewZealandTaxBenefitSystem


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _situation(inputs=None, period="2022"):
    person = {"age": {period: 40}, **(inputs or {})}
    return {
        "people": {"earner": person},
        "households": {"household": {"members": ["earner"]}},
    }


def _earner(system, period="2022", wages=50_000):
    simulation = Simulation(tax_benefit_system=system, situation=_situation())
    if wages is not None:
        simulation.set_input("employment_income", period, np.array([wages]))
    return simulation


def test_an_input_for_a_year_from_april_leaves_other_periods_working(system):
    # Core 3.20.0 split each storage key at every colon, so with wages stored
    # only for year:2025-04, a calculation for 2022, which finds no wages
    # stored for that year, raised. Core 3.30.3 parses the whole key.
    simulation = _earner(system, wages=None)
    simulation.set_input("employment_income", "year:2025-04", np.array([10_000]))
    assert simulation.calculate("income_tax", "2022").tolist() == [0]
    assert simulation.calculate("employment_income", "year:2025-04").tolist() == [
        10_000
    ]


def test_a_situation_dict_accepts_a_year_from_april(system):
    # Core 3.20.0 raised while it built this simulation.
    wages = {"2022": 50_000, "year:2025-04": 10_000}
    situation = _situation({"employment_income": wages})
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    assert simulation.calculate("employment_income", "year:2025-04").tolist() == [
        10_000
    ]
    assert simulation.calculate("income_tax", "2022").tolist() == [8_020]


def test_a_branch_made_after_a_calculation_reads_its_own_input(system):
    # In Core 3.20.0, a branch made after its parent calculated kept the
    # parent's results after a new input. Core 3.33.0 drops the values that
    # depend on an input the branch replaces. On $60,000 in 2026-27, tax is
    # 1,638 + 4,830.50 + 3,752 = $10,220.50.
    parent = _earner(system, "2027")
    assert parent.calculate("income_tax", "2027").tolist() == [7_658]
    branch = parent.get_branch("raise")
    branch.set_input("employment_income", "2027", np.array([60_000]))
    assert branch.calculate("taxable_income", "2027").tolist() == [60_000]
    assert branch.calculate("income_tax", "2027").tolist() == [10_220.5]
    assert parent.calculate("income_tax", "2027").tolist() == [7_658]


def test_a_branch_reads_its_nearest_ancestors_input_and_no_siblings(system):
    # A branch of a branch reads the input its parent holds, not the root
    # simulation's, and a branch never reads an input that only a sibling
    # holds. Core 3.20.0 gave the nested branch the root's $50,000, and so
    # $7,658 of tax.
    root = _earner(system, "2027")
    raised = root.get_branch("raised")
    raised.set_input("employment_income", "2027", np.array([60_000]))
    nested = raised.get_branch("nested")
    sibling = root.get_branch("sibling")
    assert nested.calculate("employment_income", "2027").tolist() == [60_000]
    assert nested.calculate("income_tax", "2027").tolist() == [10_220.5]
    assert sibling.calculate("employment_income", "2027").tolist() == [50_000]
    assert sibling.calculate("income_tax", "2027").tolist() == [7_658]


def test_a_value_kept_on_disk_gives_the_same_tax(system):
    # A memory limit set after the simulation is built keeps later inputs on
    # disk, apart from the variables it names, and Core reads them back from
    # there. On Core 3.20.0 the limit leaves the wages in memory, so this test
    # fails at the first check, before the calculation.
    simulation = _earner(system, wages=None)
    with pytest.warns(MemoryConfigWarning):
        simulation.memory_config = MemoryConfig(0.0, priority_variables=["age"])
    simulation.set_input("employment_income", "2022", np.array([50_000]))
    year = periods.period("2022")
    wages = simulation.get_holder("employment_income")
    assert wages._memory_storage.get(year) is None
    assert wages._disk_storage.get(year).tolist() == [50_000]
    age = simulation.get_holder("age")
    assert age._memory_storage.get(year).tolist() == [40]
    assert simulation.calculate("income_tax", "2022").tolist() == [8_020]


def test_an_earlier_input_carries_over_to_a_period_before_a_later_one(system):
    # The model carries an input over to later periods. With wages given for
    # 2022 and 2030, Core 3.20.0 gave 2027 no wages, since the latest input
    # came after it. Core 3.38.0 carries over the 2022 wages.
    wages = {"2022": 50_000, "2030": 80_000}
    situation = _situation({"employment_income": wages})
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    assert simulation.calculate("employment_income", "2027").tolist() == [50_000]
    assert simulation.calculate("income_tax", "2027").tolist() == [7_658]


RATE = "gov.ird.income_tax.schedule[0].rate"


def _tax_with_no_first_rate(key):
    # The first bracket runs to $15,600, so without its 10.5% rate the tax on
    # $50,000 falls by $1,638, from $7,658 to $6,020.
    reform = Reform.from_dict({RATE: {key: 0.0}}, country_id="nz")
    system = reform(NewZealandTaxBenefitSystem())
    wages = {"2027": 50_000, "2028": 50_000}
    situation = _situation({"employment_income": wages}, "2027")
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    return [simulation.calculate("income_tax", year)[0] for year in ("2027", "2028")]


def test_a_reform_keyed_by_a_range_ends_with_the_range():
    # The tax year 2026-27 runs from 1 April 2026 to 31 March 2027. Core
    # 3.20.0 gave the same result.
    assert _tax_with_no_first_rate("2026-04-01.2027-03-31") == [6_020, 7_658]


def test_a_reform_keyed_by_a_bare_year_applies_from_then_on():
    # From Core 3.29.2, Reform.from_dict applies a value keyed by a bare year
    # or date from that date onward. Core 3.20.0 applied it for that year
    # alone and gave 2028 the full $7,658.
    assert _tax_with_no_first_rate("2027") == [6_020, 6_020]


def test_core_refuses_nan_in_a_numeric_input(system):
    # From Core 3.26.6, for float and int variables. NaN reaches the numeric
    # formulas only from a calculation, and tests store it with
    # tests/calculated.py. Core 3.20.0 accepted the NaN.
    simulation = _earner(system, wages=None)
    with pytest.raises(ValueError, match="contains NaN"):
        simulation.set_input("employment_income", "2022", np.array([np.nan]))


def test_core_refuses_an_unknown_earner_status(system):
    # Core 3.20.0 stored an unknown status given through set_input as
    # AUTOMATIC.
    simulation = _earner(system, wages=None)
    with pytest.raises(ValueError, match="Invalid value"):
        simulation.set_input(
            "in_work_tax_credit_earner_status", "2027", np.array(["UNKNOWN"])
        )


def test_core_refuses_a_year_that_starts_mid_month(system):
    # From Core 3.30.3, Core refuses a year that starts on any day but the
    # first of a month, as an input and in a calculation that has to store
    # its result. Core 3.20.0 accepted both.
    simulation = _earner(system, wages=None)
    with pytest.raises(ValueError, match="anchored mid-month"):
        simulation.set_input("receiving_nz_super", "year:2025-03-31", np.array([True]))
    simulation = _earner(system, wages=None)
    with pytest.raises(ValueError, match="anchored mid-month"):
        simulation.calculate("jobseeker_support", "year:2026-03-31")


@pytest.mark.xfail(
    strict=True,
    reason="policyengine-core#526: Core 3.38.0 stores the wages for year:2026-03",
)
def test_a_situation_dict_refuses_a_year_that_starts_mid_month(system):
    # Core 3.20.0 raised here only because it split the key at its colon.
    situation = _situation({"employment_income": {"year:2026-03-31": 50_000}})
    with pytest.raises((ValueError, SituationParsingError)):
        Simulation(tax_benefit_system=system, situation=situation)


@pytest.mark.xfail(
    strict=True,
    reason="policyengine-core#526: Core returns the result for year:2026-03",
)
def test_a_calculation_refuses_a_year_from_31_march_after_one_from_1_march(
    system,
):
    # Core 3.20.0 also returned the 1 March result here.
    simulation = _earner(system, wages=None)
    simulation.calculate("jobseeker_support", "year:2026-03-01")
    with pytest.raises(ValueError, match="anchored mid-month"):
        simulation.calculate("jobseeker_support", "year:2026-03-31")

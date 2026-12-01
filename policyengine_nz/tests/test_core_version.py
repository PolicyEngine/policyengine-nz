"""The policyengine-core behaviour that the model relies on.

pyproject.toml requires policyengine-core 3.38.0 or later. Each test's comment
says how Core 3.20.0, the version the lock pinned before, behaved. The two
tests marked xfail check that Core keeps a year that starts mid-month apart
from the first of its month, which Core 3.38.0 does not do. policyengine-core#526
tracks the fix. Each test passes once Core either refuses such a year or keeps
it apart, and strict xfail then reports a failure, so the mark comes off.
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


def test_a_simulation_reads_no_input_stored_under_another_branch_name(system):
    # Core 3.20.0 read a value that a holder stored under any branch name when
    # the simulation's own branch had none, and so gave $60,000 of wages and
    # $10,220.50 of tax here.
    simulation = _earner(system, "2027", wages=None)
    wages = simulation.get_holder("employment_income")
    wages.set_input(periods.period("2027"), np.array([60_000]), branch_name="other")
    assert simulation.calculate("employment_income", "2027").tolist() == [0]
    assert simulation.calculate("income_tax", "2027").tolist() == [0]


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


def test_a_rate_updated_after_a_calculation_reaches_a_new_simulation():
    # Core 3.20.0 kept the rate it had already read, so the new simulation
    # still owed $7,658.
    system = NewZealandTaxBenefitSystem()
    situation = _situation({"employment_income": {"2027": 50_000}}, "2027")
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    assert simulation.calculate("income_tax", "2027").tolist() == [7_658]
    rate = system.parameters.gov.ird.income_tax.schedule.brackets[0].rate
    rate.update(start=periods.instant("2026-04-01"), value=0.0)
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    assert simulation.calculate("income_tax", "2027").tolist() == [6_020]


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
    raises=AssertionError,
    reason="policyengine-core#526: Core 3.38.0 stores the wages for year:2026-03",
)
def test_a_situation_dict_keeps_a_year_from_31_march_apart(system):
    # Core may refuse the year or keep it as given. Core 3.20.0 raised here only
    # because it split the key at its colon.
    situation = _situation({"employment_income": {"year:2026-03-31": 50_000}})
    try:
        simulation = Simulation(tax_benefit_system=system, situation=situation)
    except (ValueError, SituationParsingError):
        return
    known = simulation.get_holder("employment_income").get_known_periods()
    assert periods.period("year:2026-03") not in known


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="policyengine-core#526: Core returns the result for year:2026-03",
)
def test_a_year_from_31_march_after_one_from_1_march_reads_its_own_day():
    # The clause 1(d) rate is set to $500 a week on 31 March 2026 alone, so a
    # year from 31 March pays 52 * 500 = $26,000 and a year from 1 March pays
    # 52 * 361.32 = $18,788.64. Core may refuse the later year or calculate
    # it. Core 3.20.0 also returned the 1 March result here.
    system = NewZealandTaxBenefitSystem()
    rates = system.parameters.gov.msd.jobseeker.payment_rates.rates
    day = periods.instant("2026-03-31")
    rates.single_25_plus.update(start=day, stop=day, value=500)
    grant = {"receiving_jobseeker_support": {"2022": True}}
    situation = _situation(grant)
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    first = simulation.calculate("jobseeker_support", "year:2026-03-01")
    assert first.tolist() == pytest.approx([18_788.64], abs=0.01)
    try:
        later = simulation.calculate("jobseeker_support", "year:2026-03-31")
    except ValueError:
        return
    assert later.tolist() == pytest.approx([26_000], abs=0.01)

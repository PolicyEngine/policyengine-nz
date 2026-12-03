"""The policyengine-core behaviour that the model relies on.

pyproject.toml requires policyengine-core 3.38.0 or later. The lock previously
pinned 3.20.0. The strict xfail tracks the cached calculation that Core still
aliases to the first of the month. The test passes once Core refuses the
ambiguous period or returns distinct results for both dates
(policyengine-core#526).
"""

import numpy as np
import pytest
from policyengine_core import periods
from policyengine_core.errors import SituationParsingError
from policyengine_core.experimental import MemoryConfig
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.variables import Variable
from policyengine_core.warnings import MemoryConfigWarning

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.entities import Person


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
    assert simulation.calculate("employment_income", "2022").tolist() == [50_000]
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
    # The nested branch reads its nearest ancestor's input. Core 3.20.0 gave
    # it the root's $50,000, and so $7,658 of tax.
    root = _earner(system, "2027")
    raised = root.get_branch("raised")
    raised.set_input("employment_income", "2027", np.array([60_000]))
    nested = raised.get_branch("nested")
    sibling = root.get_branch("sibling")
    assert nested.calculate("employment_income", "2027").tolist() == [60_000]
    assert nested.calculate("income_tax", "2027").tolist() == [10_220.5]
    assert sibling.calculate("employment_income", "2027").tolist() == [50_000]
    assert sibling.calculate("income_tax", "2027").tolist() == [7_658]


def test_a_sibling_without_ancestor_wages_reads_zero(system):
    root = _earner(system, wages=None)
    raised = root.get_branch("raised")
    raised.set_input("employment_income", "2027", np.array([60_000]))
    sibling = root.get_branch("sibling")
    assert sibling.calculate("employment_income", "2027").tolist() == [0]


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
    # The test sets a memory limit after it builds the simulation, then
    # supplies wages and priority age. Core stores the wages on disk and
    # keeps age in memory. Core 3.20.0 kept the wages in memory.
    situation = _situation({"age": {}})
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    with pytest.warns(MemoryConfigWarning):
        simulation.memory_config = MemoryConfig(0.0, priority_variables=["age"])
    simulation.set_input("employment_income", "2022", np.array([50_000]))
    year = periods.period("2022")
    wages = simulation.get_holder("employment_income")
    assert wages._memory_storage.get(year) is None
    assert wages._disk_storage.get(year).tolist() == [50_000]
    assert "age" not in simulation.persons._holders
    simulation.set_input("age", "2022", np.array([40]))
    age_in_memory = simulation.get_holder("age")._memory_storage.get(year)
    assert age_in_memory is not None
    assert age_in_memory.tolist() == [40]
    assert simulation.calculate("income_tax", "2022").tolist() == [8_020]


def test_an_earlier_input_carries_over_to_a_period_before_a_later_one(system):
    # The model carries an input over to later periods. When a situation
    # supplies wages for 2022 and 2030, Core 3.20.0 gave 2027 no wages, since
    # the latest input came after it. Core 3.38.0 carries over the 2022 wages.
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


MARCH_1 = "year:2026-03-01"
MARCH_31 = "year:2026-03-31"
MONTHS_12_FIRST = "month:2026-03-01:12"
MONTHS_12_MID = "month:2026-03-31:12"


class _MonthlyControl(Variable):
    label = "Monthly control"
    value_type = float
    entity = Person
    definition_period = periods.MONTH


class _AddMonthlyControl(Reform):
    def apply(self):
        self.add_variable(_MonthlyControl)


@pytest.mark.parametrize(
    ("wages", "bad_key"),
    [
        pytest.param({MARCH_31: 50_000}, MARCH_31, id="31-march-alone"),
        pytest.param(
            {MARCH_1: 15_000, MARCH_31: 50_000}, MARCH_31, id="both-march-dates"
        ),
        pytest.param({MONTHS_12_MID: 50_000}, MONTHS_12_MID, id="12-month-mid-alone"),
        pytest.param(
            {MARCH_1: 15_000, MONTHS_12_MID: 50_000},
            MONTHS_12_MID,
            id="both-march-12-month",
        ),
    ],
)
def test_nz_rejects_a_year_from_31_march_in_a_situation(system, wages, bad_key):
    # Core 3.20.0 read 'year' from the stored branch and period key and
    # raised a ValueError. NZ now names the original input in its error.
    situation = _situation({"employment_income": wages})
    with pytest.raises(
        SituationParsingError,
        match="Annual and monthly input periods must start on the first day of a month",
    ) as error:
        Simulation(tax_benefit_system=system, situation=situation)
    assert bad_key in error.value.error["people"]["earner"]["employment_income"]


def test_nz_rejects_a_mid_month_monthly_input_and_allows_controls(system):
    # Core 3.38.0 drops the day from month:2026-03-31 and overwrites 2026-03.
    reform = _AddMonthlyControl(system)
    with pytest.raises(
        SituationParsingError,
        match="Annual and monthly input periods must start on the first day of a month",
    ) as error:
        Simulation(
            tax_benefit_system=reform,
            situation=_situation(
                {"_MonthlyControl": {"2026-03": 15_000, "month:2026-03-31": 50_000}}
            ),
        )
    assert (
        "month:2026-03-31" in error.value.error["people"]["earner"]["_MonthlyControl"]
    )

    aligned = Simulation(
        tax_benefit_system=system,
        situation=_situation({"employment_income": {MONTHS_12_FIRST: 15_000}}),
    )
    assert aligned.calculate("employment_income", MARCH_1).tolist() == [15_000]


@pytest.mark.parametrize("period_key", ["ETERNITY", MARCH_31])
def test_eternal_situation_inputs_keep_loading(system, period_key):
    simulation = Simulation(
        tax_benefit_system=system,
        situation=_situation({"child_birth_date": {period_key: "2000-01-02"}}),
    )
    assert simulation.calculate("child_birth_date", "ETERNITY").tolist() == [
        "2000-01-02"
    ]


@pytest.fixture
def march_jobseeker():
    # The test sets the clause 1(d) rate to $500 a week on 31 March 2026 alone.
    # A year from 31 March pays $26,000 and a year from 1 March pays $18,788.64.
    system = NewZealandTaxBenefitSystem()
    rates = system.parameters.gov.msd.jobseeker.payment_rates.rates
    day = periods.instant("2026-03-31")
    rates.single_25_plus.update(start=day, stop=day, value=500)
    grant = {"receiving_jobseeker_support": {"2022": True}}
    return Simulation(tax_benefit_system=system, situation=_situation(grant))


def _assert_mid_month_storage_error(error):
    message = str(error)
    assert message.startswith("Cannot cache period ")
    assert (
        "anchored mid-month (it starts on 2026-03-31): its string form is lossy"
        in message
    )


def test_core_rejects_or_preserves_a_mid_month_year(system, march_jobseeker):
    # Core 3.20.0 stored the direct input under 1 March. Its cold calculation
    # returned $26,000 for 31 March even though it stored the result under 1 March.
    simulation = _earner(system, wages=None)
    variable = "receiving_nz_super"
    try:
        simulation.set_input(variable, MARCH_31, np.array([True]))
    except ValueError as error:
        _assert_mid_month_storage_error(error)
    else:
        assert simulation.calculate(variable, MARCH_1).tolist() == [False]
        assert simulation.calculate(variable, MARCH_31).tolist() == [True]

    try:
        later = march_jobseeker.calculate("jobseeker_support", MARCH_31)
    except ValueError as error:
        _assert_mid_month_storage_error(error)
    else:
        assert later.tolist() == [26_000]


def _cache_first_march_jobseeker(simulation):
    first = simulation.calculate("jobseeker_support", MARCH_1).tolist()
    assert first == pytest.approx([18_788.64], abs=0.01)
    return first


class _CachedMarchCollision(AssertionError):
    pass


@pytest.mark.xfail(
    strict=True,
    raises=_CachedMarchCollision,
    reason="policyengine-core#526: Core returns the cached result for 1 March",
)
def test_a_year_from_31_march_after_one_from_1_march_reads_its_own_day(
    march_jobseeker,
):
    # Core 3.20.0 also returned the cached 1 March result.
    simulation = march_jobseeker
    first = _cache_first_march_jobseeker(simulation)
    try:
        later = simulation.calculate("jobseeker_support", MARCH_31).tolist()
    except ValueError as error:
        _assert_mid_month_storage_error(error)
        return
    if later == first:
        raise _CachedMarchCollision(f"31 March returned the 1 March amount {first}")
    assert later == [26_000]
    assert simulation.calculate("jobseeker_support", MARCH_1).tolist() == first

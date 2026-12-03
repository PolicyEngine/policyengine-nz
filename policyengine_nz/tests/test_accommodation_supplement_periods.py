"""Accommodation Supplement amounts and cash assets results by tax year.

Period N is the tax year ending 31 March N.
"""

import numpy as np
import pytest
from policyengine_core.periods import YEAR, instant
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import QuantityType

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.tests.calculated import store_as_calculated

AMOUNT = "accommodation_supplement_before_abatement"
ASSETS_TEST = "accommodation_supplement_meets_cash_assets_test"
INPUTS = {
    "accommodation_supplement_area": 1,
    "accommodation_supplement_is_partnered": True,
    "accommodation_supplement_is_community_spouse": True,
    "accommodation_supplement_outside_2022_amendment": True,
    "accommodation_supplement_dependent_children": 3,
    "accommodation_supplement_excluded_children": 2,
    "accommodation_supplement_is_homeowner": True,
    "accommodation_supplement_is_specified_person": True,
    "accommodation_supplement_weekly_base_rate": 400.0,
    "accommodation_supplement_weekly_costs": 250.0,
    "accommodation_supplement_cash_assets": 16200.0,
}
# A homeowner with a $400 base rate and $250 of weekly costs gets
# 0.7 x (250 - 120) = 91 a week at the 30% threshold and
# 0.7 x (250 - 160) = 63 at the 40% threshold.
ORDINARY = {
    **INPUTS,
    "accommodation_supplement_outside_2022_amendment": False,
    "accommodation_supplement_is_specified_person": False,
}


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _simulation(system, years, inputs=ORDINARY):
    simulation = SimulationBuilder().build_default_simulation(system, count=1)
    for year, changes in years.items():
        for variable, value in {**inputs, **changes}.items():
            simulation.set_input(variable, year, np.array([value]))
    return simulation


@pytest.mark.parametrize(
    ("year", "weekly_rate"),
    [
        ("2018", 0),
        ("2019", 91),
        ("2022", 91),
        ("2023", 91),
        ("2024", 91),
        ("2026", 91),
        ("2027", 91),
        ("2028", 63),
        ("2029", 63),
    ],
)
def test_amount_by_tax_year(system, year, weekly_rate):
    amount = _simulation(system, {year: {}}).calculate(AMOUNT, year)
    assert amount[0] == pytest.approx(52 * weekly_rate)


@pytest.mark.parametrize(
    ("year", "meets_test"),
    [
        ("2018", False),
        ("2019", True),
        ("2022", True),
        ("2023", True),
        ("2024", True),
        ("2028", True),
    ],
)
def test_cash_assets_result_by_tax_year(system, year, meets_test):
    result = _simulation(system, {year: {}}).calculate(ASSETS_TEST, year)
    assert result[0] == meets_test


RENTER = {
    "accommodation_supplement_area": 1,
    "accommodation_supplement_weekly_base_rate": 400.0,
    "accommodation_supplement_weekly_costs": 250.0,
    "accommodation_supplement_cash_assets": 8100.0,
}


# The Act's first snapshot is 1 January 2019. 0.7 x (250 - 100) = 105 a week.
@pytest.mark.parametrize("year", range(2019, 2031))
def test_single_renter_at_the_asset_limit_in_every_year(system, year):
    simulation = _simulation(system, {str(year): {}}, RENTER)
    assert simulation.calculate(AMOUNT, str(year))[0] == pytest.approx(5460)
    assert simulation.calculate(ASSETS_TEST, str(year)).tolist() == [True]


# Regulation 15(1): $8,100, or $16,200 for a person in a relationship or with
# a dependent child, inclusive.
@pytest.mark.parametrize("year", range(2019, 2031))
@pytest.mark.parametrize(
    ("partnered", "children", "limit"),
    [(False, 0, 8100), (True, 0, 16200), (False, 1, 16200), (True, 1, 16200)],
)
def test_asset_limits_to_the_cent(system, year, partnered, children, limit):
    for cents, meets_test in [(-1, True), (0, True), (1, False)]:
        inputs = {
            "accommodation_supplement_is_partnered": partnered,
            "accommodation_supplement_dependent_children": children,
            "accommodation_supplement_cash_assets": limit + cents / 100,
        }
        simulation = _simulation(system, {str(year): {}}, inputs)
        assert simulation.calculate(ASSETS_TEST, str(year)).tolist() == [meets_test]


# A community spouse or partner in Area 1 with costs above every cap. Clause 6A
# starts on 26 November 2022 for the groups in Schedule 1, clause 94, and covers
# every supplement from 1 April 2027 (clause 132). Before it applies the cap is
# 235 for a couple and 305 for a couple with a child. From then it is 165, or
# 235 with a child.
@pytest.mark.parametrize("children", [0, 1])
@pytest.mark.parametrize("year", range(2019, 2031))
@pytest.mark.parametrize("homeowner", [False, True])
@pytest.mark.parametrize("outside", [False, True])
def test_community_spouse_cap(system, year, outside, homeowner, children):
    inputs = {
        "accommodation_supplement_area": 1,
        "accommodation_supplement_is_partnered": True,
        "accommodation_supplement_is_community_spouse": True,
        "accommodation_supplement_outside_2022_amendment": outside,
        "accommodation_supplement_dependent_children": children,
        "accommodation_supplement_is_homeowner": homeowner,
        "accommodation_supplement_weekly_base_rate": 400.0,
        "accommodation_supplement_weekly_costs": 1000.0,
        "accommodation_supplement_cash_assets": 16200.0,
    }
    clause_6a = year >= 2028 or (year >= 2023 and not outside)
    cap = (165, 235)[children] if clause_6a else (235, 305)[children]
    simulation = _simulation(system, {str(year): {}}, inputs)
    assert simulation.calculate(AMOUNT, str(year))[0] == 52 * cap
    # The limit stays the one for a person in a relationship.
    assert simulation.calculate(ASSETS_TEST, str(year)).tolist() == [True]


@pytest.mark.parametrize("year", ["2022", "2026", "2028"])
@pytest.mark.parametrize("partnered", [False, True])
def test_outside_2022_amendment_changes_community_spouses_only(system, year, partnered):
    inputs = {
        "accommodation_supplement_area": 1,
        "accommodation_supplement_is_partnered": partnered,
        "accommodation_supplement_outside_2022_amendment": True,
        "accommodation_supplement_weekly_base_rate": 400.0,
        "accommodation_supplement_weekly_costs": 1000.0,
    }
    simulation = _simulation(system, {year: {}}, inputs)
    assert simulation.calculate(AMOUNT, year)[0] == 52 * (235 if partnered else 165)


# Some areas give equal caps to a couple and to a sole parent with one child,
# so give each of the 16 caps its own value.
def test_each_applicant_category_reads_its_own_cap():
    system = NewZealandTaxBenefitSystem()
    rates = system.parameters.gov.msd.accommodation_supplement.payment_rates.rates
    categories = {
        "single": (False, 0),
        "couple": (True, 0),
        "family_1_child": (False, 1),
        "family_2_plus_children": (True, 1),
    }
    for area in range(1, 5):
        for place, category in enumerate(categories):
            rates.children[f"area_{area}"].children[category].update(
                start=instant("2018-11-26"), value=100 * area + place
            )
    for area in range(1, 5):
        for place, (partnered, children) in enumerate(categories.values()):
            inputs = {
                "accommodation_supplement_area": area,
                "accommodation_supplement_is_partnered": partnered,
                "accommodation_supplement_dependent_children": children,
                "accommodation_supplement_weekly_base_rate": 400.0,
                "accommodation_supplement_weekly_costs": 10000.0,
            }
            amount = _simulation(system, {"2026": {}}, inputs).calculate(AMOUNT, "2026")
            assert amount[0] == 52 * (100 * area + place), (area, place)


@pytest.mark.parametrize("area", [-5, -4, -3, -2, -1, 0, 5, 6, 100])
def test_an_area_outside_1_to_4_gives_no_supplement(system, area):
    inputs = {**RENTER, "accommodation_supplement_area": area}
    assert _simulation(system, {"2026": {}}, inputs).calculate(AMOUNT, "2026")[0] == 0


@pytest.mark.parametrize(
    ("variable", "year", "expected"),
    [
        ("accommodation_supplement_weekly_base_rate", "2022", -1),
        ("accommodation_supplement_weekly_base_rate", "2026", 361.32),
        ("accommodation_supplement_cash_assets", "2026", -1),
    ],
)
def test_defaults_for_unassessed_base_rate_and_cash_assets(
    system, variable, year, expected
):
    simulation = SimulationBuilder().build_default_simulation(system, count=1)
    assert simulation.calculate(variable, year).tolist() == pytest.approx([expected])


# A renter in Area 1 pays $320 a week, has a base rate of $400 and lets a
# separately identifiable part of the home (20% of its area) to a person who
# lives elsewhere, and has a boarder who pays $100 a week for board and lodgings.
# To 1 March 2026 former section 65(2)(a) counts the $320 of rent payable:
# 0.7 x (320 - 100) = 154. From 2 March 2026 clause 7 counts
# 320 x (1 - 0.2) - 0.62 x 100 = 194: 0.7 x (194 - 100) = 65.8.
def test_each_cost_definition_gives_its_own_amount(system):
    old = {"accommodation_supplement_weekly_costs": 320.0}
    new = {"accommodation_supplement_weekly_costs": 320 * (1 - 0.2) - 0.62 * 100}
    simulation = _simulation(system, {"2026": old, "2027": new}, RENTER)
    assert simulation.calculate(AMOUNT, "2026")[0] == pytest.approx(52 * 154)
    assert simulation.calculate(AMOUNT, "2027")[0] == pytest.approx(52 * 65.8)


# Period 2026 is the tax year to 31 March 2026 and period 2027 the year to
# 31 March 2027. A month reads the period with its calendar year, so March and
# April 2026 both read period 2026, and January 2027 reads period 2027.
@pytest.mark.parametrize(
    ("month", "weekly_rate", "costs", "meets_test"),
    [
        ("2026-03", 91, 250, True),
        ("2026-04", 91, 250, True),
        ("2026-12", 91, 250, True),
        ("2027-01", 105, 270, False),
        ("2027-04", 105, 270, False),
    ],
)
def test_month_reads_the_period_with_its_calendar_year(
    system, month, weekly_rate, costs, meets_test
):
    later = {
        "accommodation_supplement_weekly_costs": 270.0,
        "accommodation_supplement_cash_assets": 16201.0,
    }
    simulation = _simulation(system, {"2026": {}, "2027": later})
    amount = simulation.calculate(AMOUNT, month)
    assert amount[0] == pytest.approx(52 * weekly_rate / 12)
    assert simulation.calculate("accommodation_supplement_weekly_costs", month)[0] == (
        costs
    )
    assert simulation.calculate(ASSETS_TEST, month).tolist() == [meets_test]


@pytest.mark.parametrize(("variable", "value"), INPUTS.items())
def test_month_gives_the_years_value_of_each_input(system, variable, value):
    simulation = _simulation(system, {"2026": {}}, INPUTS)
    month = simulation.calculate(variable, "2026-04")
    assert month.tolist() == [value]
    assert month.dtype == simulation.calculate(variable, "2026").dtype


def test_year_is_unchanged_after_month_and_aggregated_requests(system):
    simulation = _simulation(system, {"2026": {}})
    simulation.calculate(AMOUNT, "2026-04")
    assert simulation.calculate_divide(AMOUNT, "2026-04")[0] == pytest.approx(
        52 * 91 / 12
    )
    assert simulation.calculate_add(AMOUNT, "2026")[0] == pytest.approx(52 * 91)
    assert simulation.calculate(AMOUNT, "2026")[0] == pytest.approx(52 * 91)


@pytest.mark.parametrize("variable", [AMOUNT, ASSETS_TEST])
def test_day_raises(system, variable):
    with pytest.raises(ValueError, match="must be computed for a whole year"):
        _simulation(system, {"2026": {}}).calculate(variable, "2026-04-01")


# Area 1, one counted child: the cap is 235 a week.
@pytest.mark.parametrize(
    ("variable", "value", "weekly_rate", "meets_test"),
    [
        ("accommodation_supplement_weekly_costs", np.nan, 0, True),
        ("accommodation_supplement_weekly_costs", np.inf, 235, True),
        ("accommodation_supplement_weekly_costs", -np.inf, 0, True),
        ("accommodation_supplement_weekly_base_rate", np.nan, 0, True),
        ("accommodation_supplement_weekly_base_rate", np.inf, 0, True),
        ("accommodation_supplement_weekly_base_rate", -np.inf, 0, True),
        ("accommodation_supplement_cash_assets", np.nan, 91, False),
        ("accommodation_supplement_cash_assets", np.inf, 91, False),
        ("accommodation_supplement_cash_assets", -np.inf, 91, False),
    ],
)
def test_missing_and_unbounded_inputs_give_finite_results(
    system, variable, value, weekly_rate, meets_test
):
    if np.isnan(value):
        # Core refuses NaN in a numeric input, so NaN comes from a calculation.
        with pytest.raises(ValueError, match="contains NaN"):
            _simulation(system, {"2026": {variable: value}})
        simulation = _simulation(system, {"2026": {}})
        store_as_calculated(simulation, variable, "2026", [value])
    else:
        simulation = _simulation(system, {"2026": {variable: value}})
    assert simulation.calculate(AMOUNT, "2026")[0] == pytest.approx(52 * weekly_rate)
    assert simulation.calculate(ASSETS_TEST, "2026").tolist() == [meets_test]


def test_unbounded_costs_and_base_rate_give_no_supplement(system):
    unbounded = {
        "accommodation_supplement_weekly_costs": np.inf,
        "accommodation_supplement_weekly_base_rate": np.inf,
    }
    simulation = _simulation(system, {"2026": unbounded})
    assert simulation.calculate(AMOUNT, "2026")[0] == 0


def test_every_variable_is_annual_and_only_annual_amounts_are_flows(system):
    variables = {
        name: variable
        for name, variable in system.variables.items()
        if name.startswith("accommodation_supplement")
    }
    flows = {AMOUNT, "accommodation_supplement"}
    assert set(variables) == {
        *INPUTS,
        *flows,
        ASSETS_TEST,
        "accommodation_supplement_weekly_before_abatement",
        "accommodation_supplement_beneficiary_status",
        "accommodation_supplement_is_beneficiary",
        "accommodation_supplement_assessed_weekly_base_rate",
        "accommodation_supplement_assessed_weekly_income",
        "accommodation_supplement_weekly_assessable_income",
        "accommodation_supplement_relevant_weekly_income",
        "accommodation_supplement_weekly_income_level",
        "accommodation_supplement_weekly_income_reduction",
        "accommodation_supplement_is_excluded_by_pension_income",
    }
    for name, variable in variables.items():
        assert variable.definition_period == YEAR, name
        flow = name in flows
        expected = QuantityType.FLOW if flow else QuantityType.STOCK
        assert variable.quantity_type == expected, name


def test_per_person_overrides_preserve_calculated_values_for_others(system):
    simulation = SimulationBuilder().build_default_simulation(system, count=2)
    base_inputs = {
        "accommodation_supplement_area": [2, 2],
        "accommodation_supplement_weekly_costs": [200.0, 200.0],
        "accommodation_supplement_cash_assets": [2000.0, 2000.0],
        "age": [35, 30],
        "receiving_jobseeker_support": [False, True],
        "employment_income": [41600.0, 0.0],
        "accommodation_supplement_beneficiary_status": ["BENEFICIARY", "AUTOMATIC"],
        "accommodation_supplement_assessed_weekly_base_rate": [400.0, -1.0],
    }
    for variable, values in base_inputs.items():
        simulation.set_input(variable, "2027", np.array(values))
    assert simulation.calculate(
        "accommodation_supplement_is_beneficiary", "2027"
    ).tolist() == [
        True,
        True,
    ]
    assert simulation.calculate(
        "accommodation_supplement_weekly_base_rate", "2027"
    ).tolist() == pytest.approx([400.0, 372.55], abs=0.01)
    assert simulation.calculate(
        "accommodation_supplement", "2027"
    ).tolist() == pytest.approx([3640.0, 3900.0])

    income_sim = SimulationBuilder().build_default_simulation(system, count=2)
    income_inputs = {
        "accommodation_supplement_area": [2, 2],
        "accommodation_supplement_weekly_costs": [200.0, 200.0],
        "accommodation_supplement_cash_assets": [2000.0, 2000.0],
        "age": [65, 65],
        "receiving_nz_super": [True, True],
        "employment_income": [41600.0, 41600.0],
        "accommodation_supplement_assessed_weekly_income": [0.0, -1.0],
    }
    for variable, values in income_inputs.items():
        income_sim.set_input(variable, "2027", np.array(values))
    assert income_sim.calculate(
        "accommodation_supplement_weekly_assessable_income", "2027"
    ).tolist() == pytest.approx([0.0, 800.0])
    assert income_sim.calculate(
        "accommodation_supplement_is_excluded_by_pension_income", "2027"
    ).tolist() == [False, True]
    assert income_sim.calculate(
        "accommodation_supplement", "2027"
    ).tolist() == pytest.approx([1872.0, 0.0])


# The documentation states the rules a caller needs to set the inputs.
@pytest.mark.parametrize(
    ("variable", "phrase"),
    [
        (AMOUNT, "52 times the weekly rate on 1 January of the period"),
        (AMOUNT, "The weeks from 2 to 31 March 2026 fall in period 2026"),
        (AMOUNT, "their rates do not enter it"),
        (AMOUNT, "clause 105 applies the new cost rules to existing grants"),
        (AMOUNT, "clause 104, which keeps the earlier rules for the section 301"),
        (AMOUNT, "decision on an application made before that date that was not"),
        (AMOUNT, "was not withdrawn, did not lapse and was not decided"),
        ("accommodation_supplement_is_community_spouse", "26 November 2022"),
        (
            "accommodation_supplement_outside_2022_amendment",
            "suspended at that commencement",
        ),
        (ASSETS_TEST, "26 November 2018"),
        ("accommodation_supplement_cash_assets", "section 67(c)"),
        ("accommodation_supplement_weekly_costs", "section 68(1)"),
        ("accommodation_supplement_weekly_costs", "the total of both members' costs"),
    ],
)
def test_documentation(system, variable, phrase):
    assert phrase in system.variables[variable].documentation

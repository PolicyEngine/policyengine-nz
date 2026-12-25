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
        "accommodation_supplement_receives_supported_living_payment",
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


def test_non_beneficiary_override_clears_paid_benefit_bases_while_keeping_assessed(
    system,
):
    sim = SimulationBuilder().build_default_simulation(system, count=5)
    inputs = {
        "accommodation_supplement_area": [2, 2, 2, 2, 2],
        "accommodation_supplement_weekly_costs": [200.0, 200.0, 200.0, 200.0, 200.0],
        "accommodation_supplement_cash_assets": [
            2000.0,
            2000.0,
            2000.0,
            2000.0,
            2000.0,
        ],
        "age": [35, 65, 65, 35, 65],
        "receiving_jobseeker_support": [True, False, False, True, False],
        "jobseeker_2013_transfer": [True, False, False, True, False],
        "receiving_nz_super": [False, True, True, False, True],
        "accommodation_supplement_beneficiary_status": [
            "NON_BENEFICIARY",
            "NON_BENEFICIARY",
            "NON_BENEFICIARY",
            "AUTOMATIC",
            "BENEFICIARY",
        ],
        "accommodation_supplement_assessed_weekly_base_rate": [
            -1.0,
            -1.0,
            410.0,
            -1.0,
            -1.0,
        ],
    }
    for variable, values in inputs.items():
        sim.set_input(variable, "2027", np.array(values))
    assert sim.calculate(
        "accommodation_supplement_is_beneficiary", "2027"
    ).tolist() == [False, False, False, True, True]
    assert sim.calculate(
        "accommodation_supplement_weekly_base_rate", "2027"
    ).tolist() == pytest.approx([372.55, 372.55, 410.0, 384.52, 595.57], abs=0.01)
    assert sim.calculate("accommodation_supplement", "2027").tolist() == pytest.approx(
        [3900.0, 3900.0, 3588.0, 3796.0, 1872.0]
    )


def test_linked_excluded_children_and_child_flag_fallback_stay_consistent(system):
    from policyengine_core.simulations import Simulation

    # A linked five-year-old marked excluded leaves Schedule 4 base, cut-out and
    # cap childless while keeping total children for cash assets and deeming.
    linked_excluded = Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                "adult": {
                    "age": {"2027": 30},
                    "receiving_jobseeker_support": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 700},
                    "accommodation_supplement_cash_assets": {"2027": 10000},
                    "accommodation_supplement_excluded_children": {"2027": 1},
                },
                "child": {"age": {"2027": 5}},
            },
            "benefit_units": {"unit": {"adults": ["adult"], "children": ["child"]}},
        },
    )
    assert linked_excluded.calculate(
        "accommodation_supplement_weekly_base_rate", "2027"
    )[0] == pytest.approx(372.55, abs=0.01)
    assert linked_excluded.calculate(
        "accommodation_supplement_weekly_income_level", "2027"
    )[0] == pytest.approx(693.0)
    assert linked_excluded.calculate(
        "accommodation_supplement_meets_cash_assets_test", "2027"
    ).tolist() == [True, False]
    assert linked_excluded.calculate("accommodation_supplement", "2027")[
        0
    ] == pytest.approx(52 * 165.0)

    # A linked five-year-old marked excluded also keeps the $5,400 deeming
    # threshold while reducing Schedule 4 base, income cut-out and cap.
    deeming_excluded = Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                "adult": {
                    "age": {"2027": 30},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 700},
                    "accommodation_supplement_cash_assets": {"2027": 5500},
                    "accommodation_supplement_assessed_weekly_income": {"2027": 693},
                    "accommodation_supplement_excluded_children": {"2027": 1},
                },
                "child": {"age": {"2027": 5}},
            },
            "benefit_units": {"unit": {"adults": ["adult"], "children": ["child"]}},
        },
    )
    assert deeming_excluded.calculate(
        "accommodation_supplement_weekly_income_reduction", "2027"
    )[0] == pytest.approx(0.25)

    # With only jobseeker_has_dependent_child set, cap selection uses the same
    # included-child fallback as the base rate, income cut-out and assets test.
    flag_only = Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                "adult": {
                    "age": {"2027": 30},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 700},
                    "accommodation_supplement_cash_assets": {"2027": 10000},
                    "jobseeker_has_dependent_child": {"2027": True},
                },
            },
            "benefit_units": {"unit": {"adults": ["adult"]}},
        },
    )
    assert flag_only.calculate("accommodation_supplement_weekly_base_rate", "2027")[
        0
    ] == pytest.approx(673.8469, abs=0.01)
    assert flag_only.calculate("accommodation_supplement_weekly_income_level", "2027")[
        0
    ] == pytest.approx(906.0)
    assert flag_only.calculate("accommodation_supplement", "2027")[0] == pytest.approx(
        52 * 235.0
    )


def test_partnered_beneficiary_ftc_ignores_adult_members_in_child_role(system):
    from policyengine_core.simulations import Simulation

    def _run(child_ages, excluded=0, count_override=0):
        people = {
            "p1": {
                "age": {"2027": 35},
                "receiving_jobseeker_support": {"2027": True},
                "has_partner": {"2027": True},
                "accommodation_supplement_area": {"2027": 2},
                "accommodation_supplement_weekly_costs": {"2027": 300},
                "accommodation_supplement_cash_assets": {"2027": 2000},
                "accommodation_supplement_excluded_children": {"2027": excluded},
                "accommodation_supplement_dependent_children": {"2027": count_override},
            },
            "p2": {
                "age": {"2027": 35},
                "receiving_jobseeker_support": {"2027": True},
                "has_partner": {"2027": True},
            },
        }
        child_ids = []
        for idx, child_age in enumerate(child_ages):
            cid = f"c{idx}"
            people[cid] = {"age": {"2027": child_age}}
            child_ids.append(cid)
        return Simulation(
            tax_benefit_system=system,
            situation={
                "people": people,
                "benefit_units": {
                    "unit": {"adults": ["p1", "p2"], "children": child_ids}
                },
            },
        )

    with_18yo = _run([5, 18])
    assert with_18yo.calculate("accommodation_supplement_weekly_base_rate", "2027")[
        0
    ] == pytest.approx(821.7269, abs=0.01)
    assert with_18yo.calculate("accommodation_supplement", "2027")[0] == pytest.approx(
        3484.0
    )

    with_17yo = _run([5, 17])
    assert with_17yo.calculate("accommodation_supplement_weekly_base_rate", "2027")[
        0
    ] == pytest.approx(669.40, abs=0.01)
    assert with_17yo.calculate("accommodation_supplement", "2027")[0] == pytest.approx(
        4836.0
    )

    with_excluded_16yo_and_count = _run([16], excluded=1, count_override=2)
    assert with_excluded_16yo_and_count.calculate(
        "accommodation_supplement_weekly_base_rate", "2027"
    )[0] == pytest.approx(821.7269, abs=0.01)


def test_cent_and_float64_precision_across_income_pension_and_payable(system):
    # Offsetting annual inputs within Core's [-$131,072, $131,072] 32-bit exact
    # cent range preserve exact vs 1-cent-below $36,088 ($694/week) boundaries.
    inc_sim = SimulationBuilder().build_default_simulation(system, count=4)
    inc_inputs = {
        "accommodation_supplement_area": [2, 2, 2, 2],
        "accommodation_supplement_weekly_costs": [198.90, 198.90, 198.90, 198.90],
        "accommodation_supplement_cash_assets": [2000.0, 2000.0, 2000.0, 2000.0],
        "age": [30, 30, 30, 30],
        "employment_income": [100_000.01, 100_000.02, 131_071.99, 131_072.00],
        "self_employment_income": [-63_912.02, -63_912.02, -94_984.00, -94_984.00],
    }
    for variable, values in inc_inputs.items():
        inc_sim.set_input(variable, "2027", np.array(values))
    assert inc_sim.calculate(
        "accommodation_supplement_weekly_income_reduction", "2027"
    ).tolist() == pytest.approx([0.0, 0.25, 0.0, 0.25])
    assert inc_sim.calculate(
        "accommodation_supplement", "2027"
    ).tolist() == pytest.approx([3900.0, 3848.0, 3900.0, 3848.0])

    # Explicit weekly assessable income overrides ($694.0) stay authoritative
    # even when the calculated float64 weekly income rounds to the same float32.
    for direct_weekly, expected_reduction, expected_payable in (
        (None, 0.0, 3900.0),
        (694.0, 0.25, 3848.0),
    ):
        tie_sim = SimulationBuilder().build_default_simulation(system, count=1)
        for variable, values in {
            "accommodation_supplement_area": [2],
            "accommodation_supplement_weekly_costs": [198.90],
            "accommodation_supplement_cash_assets": [2000.0],
            "age": [30],
            "employment_income": [0.999999],
            "self_employment_income": [36087.0],
        }.items():
            tie_sim.set_input(variable, "2027", np.array(values))
        if direct_weekly is not None:
            tie_sim.set_input(
                "accommodation_supplement_weekly_assessable_income",
                "2027",
                np.array([direct_weekly]),
            )
        assert tie_sim.calculate(
            "accommodation_supplement_weekly_income_reduction", "2027"
        ).tolist() == pytest.approx([expected_reduction])
        assert tie_sim.calculate(
            "accommodation_supplement", "2027"
        ).tolist() == pytest.approx([expected_payable])

    # Pension test excludes distinguishable float32 amounts just above $740.81
    # while accepting annual amounts equal to 52 * $740.81.
    pen_sim = SimulationBuilder().build_default_simulation(system, count=4)
    pen_inputs = {
        "age": [65, 65, 65, 65],
        "receiving_nz_super": [True, True, True, True],
        "accommodation_supplement_area": [1, 1, 1, 1],
        "accommodation_supplement_weekly_costs": [250.0, 250.0, 250.0, 250.0],
        "accommodation_supplement_cash_assets": [2000.0, 2000.0, 2000.0, 2000.0],
        "employment_income": [38_522.12, 0.0, 0.0, 0.0],
        "accommodation_supplement_assessed_weekly_income": [
            -1.0,
            740.81,
            740.81006,
            740.82,
        ],
    }
    for variable, values in pen_inputs.items():
        pen_sim.set_input(variable, "2027", np.array(values))
    assert pen_sim.calculate(
        "accommodation_supplement_is_excluded_by_pension_income", "2027"
    ).tolist() == [False, False, True, True]

    # Unrounded weekly gross before regulation 19 ceiling preserves $141 above
    # $140 without bumping exact integer results like $28 from float64 noise.
    pay_sim = SimulationBuilder().build_default_simulation(system, count=2)
    pay_inputs = {
        "accommodation_supplement_area": [1, 1],
        "accommodation_supplement_weekly_costs": [300.0, 130.33],
        "accommodation_supplement_cash_assets": [2000.0, 2000.0],
        "accommodation_supplement_assessed_weekly_base_rate": [399.99997, 361.32],
    }
    for variable, values in pay_inputs.items():
        pay_sim.set_input(variable, "2027", np.array(values))
    assert pay_sim.calculate(
        "accommodation_supplement", "2027"
    ).tolist() == pytest.approx([7332.0, 1456.0])

    # Explicit $140 gross overrides keep $7,280 in every formula period (including
    # on a fresh inheriting branch and on a branch overriding calculated gross),
    # while uncached runs without an explicit input still keep $7,332.
    for period in ("2019", "2027", "2028"):
        override_sim = SimulationBuilder().build_default_simulation(system, count=1)
        for variable, value in {
            "accommodation_supplement_area": [1],
            "accommodation_supplement_weekly_costs": [300.0],
            "accommodation_supplement_cash_assets": [2000.0],
            "accommodation_supplement_assessed_weekly_base_rate": [399.99997],
            "accommodation_supplement_weekly_before_abatement": [140.0],
        }.items():
            override_sim.set_input(variable, period, np.array(value))
        branch = override_sim.get_branch("inherited_override")
        assert (
            branch.get_holder("accommodation_supplement").get_array(
                period, branch.branch_name
            )
            is None
        )
        assert branch.calculate("accommodation_supplement", period).tolist() == (
            pytest.approx([7280.0])
        )
        assert override_sim.calculate("accommodation_supplement", period).tolist() == (
            pytest.approx([7280.0])
        )

        # Parent calculates derived float32 $140 gross without caching payable,
        # then branch sets an explicit $140.0 gross input.
        derived_parent = SimulationBuilder().build_default_simulation(system, count=1)
        for variable, value in {
            "accommodation_supplement_area": [1],
            "accommodation_supplement_weekly_costs": [300.0],
            "accommodation_supplement_cash_assets": [2000.0],
            "accommodation_supplement_assessed_weekly_base_rate": [399.99997],
        }.items():
            derived_parent.set_input(variable, period, np.array(value))
        assert derived_parent.calculate(
            "accommodation_supplement_weekly_before_abatement", period
        ).tolist() == pytest.approx([140.0])
        branch_override = derived_parent.get_branch("direct_gross_override")
        branch_override.set_input(
            "accommodation_supplement_weekly_before_abatement",
            period,
            np.array([140.0]),
        )
        assert (
            branch_override.get_holder("accommodation_supplement").get_array(
                period, branch_override.branch_name
            )
            is None
        )
        assert branch_override.calculate(
            "accommodation_supplement", period
        ).tolist() == pytest.approx([7280.0])
        assert derived_parent.calculate(
            "accommodation_supplement", period
        ).tolist() == pytest.approx([7332.0])

        # Skipping storage of accommodation_supplement_weekly_before_abatement
        # still recovers float64 gross ($7,332) unless explicitly overridden.
        uncached_sim = SimulationBuilder().build_default_simulation(system, count=1)
        for variable, value in {
            "accommodation_supplement_area": [1],
            "accommodation_supplement_weekly_costs": [300.0],
            "accommodation_supplement_cash_assets": [2000.0],
            "accommodation_supplement_assessed_weekly_base_rate": [399.99997],
        }.items():
            uncached_sim.set_input(variable, period, np.array(value))
        prior_blacklist = system.cache_blacklist
        try:
            system.cache_blacklist = {
                "accommodation_supplement_weekly_before_abatement"
            }
            uncached_sim.opt_out_cache = True
            assert uncached_sim.calculate(
                "accommodation_supplement", period
            ).tolist() == pytest.approx([7332.0])
            assert (
                uncached_sim.get_holder(
                    "accommodation_supplement_weekly_before_abatement"
                ).get_array(period, uncached_sim.branch_name)
                is None
            )
        finally:
            system.cache_blacklist = prior_blacklist


def test_partnered_sole_parent_and_mixed_beneficiary_couples(system):
    from policyengine_core.simulations import Simulation

    # Excluded linked child keeps partnered is_sole_parent out of clause 6 for
    # both non-beneficiaries and paid Jobseeker recipients.
    def _sole_parent_couple(paid, sole_parent):
        return Simulation(
            tax_benefit_system=system,
            situation={
                "people": {
                    "p1": {
                        "age": {"2027": 30},
                        "has_partner": {"2027": True},
                        "is_sole_parent": {"2027": sole_parent},
                        "receiving_jobseeker_support": {"2027": paid},
                        "accommodation_supplement_area": {"2027": 2},
                        "accommodation_supplement_weekly_costs": {"2027": 300},
                        "accommodation_supplement_cash_assets": {"2027": 2000},
                        "accommodation_supplement_excluded_children": {"2027": 1},
                        "accommodation_supplement_assessed_weekly_income": {
                            "2027": 0 if paid else 1000
                        },
                    },
                    "p2": {
                        "age": {"2027": 30},
                        "has_partner": {"2027": True},
                        "receiving_jobseeker_support": {"2027": paid},
                    },
                    "child": {"age": {"2027": 5}},
                },
                "benefit_units": {
                    "unit": {"adults": ["p1", "p2"], "children": ["child"]}
                },
            },
        )

    nb_excluded = _sole_parent_couple(paid=False, sole_parent=True)
    assert nb_excluded.calculate(
        "accommodation_supplement_weekly_income_level", "2027"
    )[0] == pytest.approx(1066.0)
    assert nb_excluded.calculate(
        "accommodation_supplement_weekly_income_reduction", "2027"
    )[0] == pytest.approx(0.0)
    assert nb_excluded.calculate("accommodation_supplement", "2027")[
        0
    ] == pytest.approx(5200.0)

    paid_excluded = _sole_parent_couple(paid=True, sole_parent=True)
    assert paid_excluded.calculate("accommodation_supplement_weekly_base_rate", "2027")[
        0
    ] == pytest.approx(633.94, abs=0.01)
    assert paid_excluded.calculate("accommodation_supplement", "2027")[
        0
    ] == pytest.approx(5200.0)

    # A NON_BENEFICIARY override on one partner gives the automatic paid Jobseeker
    # partner their clause 1(g)(i) $316.97 rate ($8,060 payable) and gives the
    # overridden partner the couple non-beneficiary rate ($633.94 / $5,200).
    mixed_couple = Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                "auto": {
                    "age": {"2027": 35},
                    "has_partner": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 300},
                    "accommodation_supplement_cash_assets": {"2027": 2000},
                },
                "overridden": {
                    "age": {"2027": 35},
                    "has_partner": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                    "accommodation_supplement_beneficiary_status": {
                        "2027": "NON_BENEFICIARY"
                    },
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 300},
                    "accommodation_supplement_cash_assets": {"2027": 2000},
                },
            },
            "benefit_units": {"unit": {"adults": ["auto", "overridden"]}},
        },
    )
    assert mixed_couple.calculate(
        "accommodation_supplement_is_beneficiary", "2027"
    ).tolist() == [True, False]
    assert mixed_couple.calculate(
        "accommodation_supplement_weekly_base_rate", "2027"
    ).tolist() == pytest.approx([316.97, 633.94], abs=0.01)
    assert mixed_couple.calculate(
        "accommodation_supplement", "2027"
    ).tolist() == pytest.approx([8060.0, 5200.0])

    # Uncached automatic status keeps the unknown-partner fallback (-1 / $0)
    # when a linked partner has a positive grant with zero annual payment,
    # whereas an explicit direct [True, False] override still gives $8,060.
    def _unpaid_grant_couple(explicit_bool=None):
        uncached_couple = Simulation(
            tax_benefit_system=system,
            situation={
                "people": {
                    "paid": {
                        "age": {"2027": 35},
                        "has_partner": {"2027": True},
                        "receiving_jobseeker_support": {"2027": True},
                        "jobseeker_support": {"2027": 10000},
                        "accommodation_supplement_area": {"2027": 1},
                        "accommodation_supplement_weekly_costs": {"2027": 300},
                        "accommodation_supplement_cash_assets": {"2027": 2000},
                    },
                    "unpaid": {
                        "age": {"2027": 35},
                        "has_partner": {"2027": True},
                        "receiving_jobseeker_support": {"2027": True},
                        "jobseeker_support": {"2027": 0},
                        "accommodation_supplement_area": {"2027": 1},
                        "accommodation_supplement_weekly_costs": {"2027": 300},
                        "accommodation_supplement_cash_assets": {"2027": 2000},
                    },
                },
                "benefit_units": {"unit": {"adults": ["paid", "unpaid"]}},
            },
        )
        if explicit_bool is not None:
            uncached_couple.set_input(
                "accommodation_supplement_is_beneficiary",
                "2027",
                np.array(explicit_bool),
            )
        return uncached_couple

    for is_uncached in (False, True):
        prior_blacklist = system.cache_blacklist
        try:
            if is_uncached:
                system.cache_blacklist = {"accommodation_supplement_is_beneficiary"}
            auto_unpaid = _unpaid_grant_couple()
            auto_unpaid.opt_out_cache = is_uncached
            assert auto_unpaid.calculate(
                "accommodation_supplement_weekly_base_rate", "2027"
            )[0] == pytest.approx(-1.0)
            assert auto_unpaid.calculate("accommodation_supplement", "2027")[
                0
            ] == pytest.approx(0.0)
            if is_uncached:
                assert (
                    auto_unpaid.get_holder(
                        "accommodation_supplement_is_beneficiary"
                    ).get_array("2027", auto_unpaid.branch_name)
                    is None
                )

            direct_unpaid = _unpaid_grant_couple(explicit_bool=[True, False])
            direct_unpaid.opt_out_cache = is_uncached
            assert direct_unpaid.calculate(
                "accommodation_supplement_weekly_base_rate", "2027"
            ).tolist() == pytest.approx([316.97, 633.94], abs=0.01)
            assert direct_unpaid.calculate(
                "accommodation_supplement", "2027"
            ).tolist() == pytest.approx([8060.0, 5200.0])
        finally:
            system.cache_blacklist = prior_blacklist


def test_clause_6_partner_rate_in_both_row_orders(system):
    from policyengine_core.simulations import Simulation

    common = {
        "age": {"2027": 30},
        "has_partner": {"2027": True},
        "receiving_jobseeker_support": {"2027": True},
        "accommodation_supplement_area": {"2027": 1},
        "accommodation_supplement_weekly_costs": {"2027": 300},
        "accommodation_supplement_cash_assets": {"2027": 0},
    }
    adults = {
        "parent": {
            **common,
            "is_sole_parent": {"2027": True},
            "jobseeker_youngest_child_14_or_over": {"2027": True},
        },
        "partner": {**common, "jobseeker_partner_has_main_benefit": {"2027": True}},
    }
    for order in (["parent", "partner"], ["partner", "parent"]):
        people = {name: adults[name] for name in order}
        people["child"] = {"age": {"2027": 14}}
        sim = Simulation(
            tax_benefit_system=system,
            situation={
                "people": people,
                "benefit_units": {
                    "unit": {"adults": ["parent", "partner"], "children": ["child"]}
                },
                "households": {"home": {"members": list(people)}},
            },
        )
        rates = sim.calculate("jobseeker_support", "2027")[:2] / 52
        expected = {"parent": 521.52, "partner": 334.70}
        assert rates == pytest.approx([expected[name] for name in order])
        # Regulation 17(2)(d) adds both maximum rates and one weekly FTC.
        bases = sim.calculate("accommodation_supplement_weekly_base_rate", "2027")
        assert bases[0] == bases[1] == pytest.approx(521.52 + 334.70 + 7921 / 52)
        assert sim.calculate("accommodation_supplement", "2027")[:2].tolist() == [
            1768,
            1768,
        ]


def test_default_benefit_unit_does_not_link_different_households(system):
    from policyengine_core.simulations import Simulation

    people = {
        "applicant": {
            "age": {"2027": 35},
            "has_partner": {"2027": True},
            "receiving_jobseeker_support": {"2027": True},
            "accommodation_supplement_area": {"2027": 1},
            "accommodation_supplement_weekly_costs": {"2027": 300},
            "accommodation_supplement_cash_assets": {"2027": 2000},
        },
        "other": {
            "age": {"2027": 30},
            "has_partner": {"2027": True},
            "is_sole_parent": {"2027": True},
            "receiving_sole_parent_support": {"2027": True},
            "sole_parent_support_weekly_assessable_income": {"2027": 0},
        },
    }
    apart = {name: {"members": [name]} for name in people}
    together = {"home": {"members": list(people)}}
    separate = {name: {"adults": [name]} for name in people}
    linked = {"couple": {"adults": list(people)}}

    def applicant(households, units=None):
        situation = {"people": people, "households": households}
        if units is not None:
            situation["benefit_units"] = units
        sim = Simulation(tax_benefit_system=system, situation=situation)
        return (
            sim.calculate("accommodation_supplement_weekly_base_rate", "2027")[0],
            sim.calculate("accommodation_supplement", "2027")[0],
        )

    couple = pytest.approx((1008.55, 1768), abs=0.005)
    individual = pytest.approx((633.94, 5200), abs=0.005)
    assert applicant(apart, linked) == couple
    assert applicant(together, linked) == couple
    assert applicant(together) == couple
    assert applicant(apart, separate) == individual
    assert applicant(together, separate) == individual
    assert applicant(apart) == individual


def test_explicit_relevant_weekly_income_wins_float32_tie(system):
    inputs = {
        "age": 30,
        "employment_income": 0.999999,
        "self_employment_income": 36087,
        "accommodation_supplement_area": 2,
        "accommodation_supplement_cash_assets": 2000,
        "accommodation_supplement_weekly_costs": 198.90,
    }
    relevant = "accommodation_supplement_relevant_weekly_income"
    for overrides, reduction, amount in (({}, 0, 3900), ({relevant: 694}, 0.25, 3848)):
        sim = _simulation(system, {"2027": overrides}, inputs)
        assert sim.calculate(relevant, "2027")[0] == 694
        assert (
            sim.calculate("accommodation_supplement_weekly_income_level", "2027")[0]
            == 693
        )
        assert (
            sim.calculate("accommodation_supplement_weekly_income_reduction", "2027")[0]
            == reduction
        )
        assert sim.calculate("accommodation_supplement", "2027")[0] == amount


def test_column_overrides_keep_each_persons_own_supplement(system):
    inputs = {
        "age": [30, 30],
        "accommodation_supplement_area": [1, 2],
        "accommodation_supplement_assessed_weekly_base_rate": [399.99997, 372.55],
        "accommodation_supplement_weekly_costs": [300, 198.90],
        "accommodation_supplement_cash_assets": [2000, -1],
        "accommodation_supplement_weekly_before_abatement": [[140], [20]],
    }
    for overrides, expected in (
        ({}, [7280, 0]),
        # Both pass the assets test. Only the second has a $1 weekly reduction.
        (
            {
                "accommodation_supplement_cash_assets": [2000, 2000],
                "accommodation_supplement_is_partnered": [[False], [False]],
                "accommodation_supplement_is_beneficiary": [[True], [False]],
                "accommodation_supplement_weekly_assessable_income": [[0], [697]],
            },
            [7280, 988],
        ),
    ):
        sim = SimulationBuilder().build_default_simulation(system, count=2)
        for variable, values in (inputs | overrides).items():
            sim.set_input(variable, "2027", np.array(values))
        assert sim.calculate("accommodation_supplement", "2027").tolist() == expected
        assert sim.calculate(AMOUNT, "2027").tolist() == [7280, 1040]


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
        (
            "accommodation_supplement_weekly_assessable_income",
            "preserving whole cents between -$131,072 and $131,072",
        ),
        ("accommodation_supplement_weekly_costs", "the total of both members' costs"),
    ],
)
def test_documentation(system, variable, phrase):
    assert phrase in system.variables[variable].documentation

"""Full-time employment under sections 20 and 21 of the Social Security Act."""

import pytest
from policyengine_core.simulations import Simulation
from policyengine_core.variables import QuantityType

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.tests.test_jobseeker_support_rules import (
    GRANT,
    PARTNER,
    PARTNERED,
    _simulation,
    _single,
)

ENDED = "jobseeker_support_ended_by_full_time_work"
HOURS = "jobseeker_weekly_work_hours"


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def test_hours_definition(system):
    hours = system.get_variable(HOURS)
    assert hours.default_value == -1
    assert hours.quantity_type == QuantityType.STOCK
    assert system.parameters("2018-11-26").gov.msd.jobseeker.full_time_hours == 30


@pytest.mark.parametrize(
    "inputs, amount",
    [
        ({}, 3356.60),
        ({HOURS: 29.99}, 3356.60),
        ({HOURS: 30}, 0),
        ({"work_hours_per_week": 30}, 0),
        ({"work_hours_per_week": 30, HOURS: -2}, 0),
        ({"work_hours_per_week": 30, HOURS: 15}, 3356.60),
        ({"work_hours_per_week": 40, HOURS: 0}, 3356.60),
    ],
)
def test_single(system, inputs, amount):
    assert _single(system, GRANT | inputs, income=600) * 52 == pytest.approx(
        amount, abs=0.01
    )


@pytest.mark.parametrize(
    "first,second,income,expected,ended",
    [
        ({"work_hours_per_week": 40}, {}, 1000, [1194.44] * 2, [False, False]),
        ({}, {"work_hours_per_week": 40}, 1000, [1194.44] * 2, [False, False]),
        ({HOURS: 30}, {HOURS: 30}, 800, [0, 0], [True, False]),
        ({HOURS: 40}, GRANT, 800, [4834.44] * 2, [False, False]),
        ({HOURS: 30}, GRANT | {HOURS: 30}, 800, [0, 0], [True, True]),
        (
            {HOURS: 30},
            {"age": 67, "receiving_nz_super": True},
            600,
            [0, 0],
            [True, False],
        ),
        (
            {},
            {"age": 67, "receiving_nz_super": True, HOURS: 40},
            600,
            [8474.44, 0],
            [False, False],
        ),
        (
            {
                HOURS: 30,
                "jobseeker_partner_ineligible": True,
                "jobseeker_partner_ineligible_weeks": 13,
            },
            {},
            600,
            [6355.83] * 2,
            [False, False],
        ),
        (
            {HOURS: 30, "jobseeker_partner_ineligible": True},
            {},
            600,
            [0, 0],
            [True, False],
        ),
    ],
)
def test_couple(system, first, second, income, expected, ended):
    people = {"a": PARTNERED | first, "b": PARTNER | second}
    units = {"u": {"adults": ["b", "a"], "jobseeker_weekly_assessable_income": income}}
    sim = _simulation(system, people, units)
    assert sim.calculate("jobseeker_support", "2027").tolist() == pytest.approx(
        expected, abs=0.01
    )
    assert sim.calculate(ENDED, "2027").tolist() == ended
    if second.get("receiving_nz_super"):
        baseline = _simulation(
            system,
            {"a": PARTNERED, "b": PARTNER | {"age": 67, "receiving_nz_super": True}},
            units,
        )
        assert (
            sim.calculate("nz_superannuation", "2027")[1]
            == baseline.calculate("nz_superannuation", "2027")[1]
            > 0
        )


@pytest.mark.parametrize(
    "extra,expected",
    [
        ({}, 4834.44),
        ({"jobseeker_partner_has_main_benefit": True}, 0),
        ({"jobseeker_partner_has_super_or_veterans_pension": True}, 0),
    ],
)
def test_unlinked(system, extra, expected):
    assert _single(
        system, PARTNERED | extra | {HOURS: 40}, income=800
    ) * 52 == pytest.approx(expected, abs=0.01)


def test_partner_in_another_household(system):
    # The two are not linked, so the partner's hours do not count.
    people = {"a": PARTNERED | {HOURS: 40}, "b": PARTNER | {HOURS: 40}}
    units = {"u": {"adults": ["a", "b"], "jobseeker_weekly_assessable_income": 800}}
    households = {"h": ["a"], "i": ["b"]}
    sim = _simulation(system, people, units, households)
    assert sim.calculate("jobseeker_support", "2027").tolist() == pytest.approx(
        [4834.44, 0], abs=0.01
    )
    assert sim.calculate(ENDED, "2027").tolist() == [False, False]


@pytest.mark.parametrize("hours,expected", [({}, 9396.40), ({HOURS: 30}, 0)])
def test_sole_parent_support(system, hours, expected):
    people = {
        "a": PARTNERED | hours,
        "b": PARTNER
        | {"receiving_sole_parent_support": True, "is_sole_parent": True, HOURS: 40},
        "c": {"age": 5},
    }
    units = {
        "u": {
            "adults": ["a", "b"],
            "children": ["c"],
            "jobseeker_weekly_assessable_income": 600,
        }
    }
    sim = _simulation(system, people, units)
    assert sim.calculate("jobseeker_support", "2027")[0] == pytest.approx(
        expected, abs=0.01
    )
    assert sim.calculate("sole_parent_support", "2027")[1] == pytest.approx(
        27119.04, abs=0.01
    )


def test_treated_as_single(system):
    person = PARTNERED | {"is_sole_parent": True, HOURS: 30}
    assert _single(system, person, children=[5], income=718) == 0


@pytest.mark.parametrize("hours,benefit,credit", [(None, 8679.84, 0), (30, 0, 7670)])
def test_working_parent(system, hours, benefit, credit):
    parent = GRANT | {"is_sole_parent": True, "employment_income": 37336}
    if hours is not None:
        parent["work_hours_per_week"] = hours
    sim = Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                "p": {k: {"2027": v} for k, v in parent.items()},
                "c": {"age": {"2027": 15}},
            },
            "benefit_units": {
                "u": {
                    "adults": ["p"],
                    "children": ["c"],
                    "jobseeker_weekly_assessable_income": {"2027": 718},
                }
            },
            "families": {"f": {"parents": ["p"], "children": ["c"]}},
            "households": {"h": {"members": ["p", "c"]}},
        },
    )
    assert sim.calculate("jobseeker_support", "2027")[0] == pytest.approx(
        benefit, abs=0.01
    )
    assert sim.calculate("in_work_tax_credit", "2027")[0] == pytest.approx(credit)
    for key in ("jobseeker_support_tax", "winter_energy_payment"):
        assert (sim.calculate(key, "2027")[0] > 0) == (benefit > 0)


MAIN_BENEFIT = {"jobseeker_partner_has_main_benefit": True}
SUPER = {"jobseeker_partner_has_super_or_veterans_pension": True}
EXCLUDED = {"in_work_tax_credit_excluded_payment": True}


def _couple_with_child(system, first, second, income):
    people = {"a": first, "b": second, "c": {"age": 5}}
    return Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                name: {key: {"2027": value} for key, value in inputs.items()}
                for name, inputs in people.items()
            },
            "benefit_units": {
                "u": {
                    "adults": ["a", "b"],
                    "children": ["c"],
                    "jobseeker_weekly_assessable_income": {"2027": income},
                }
            },
            "families": {"f": {"parents": ["a", "b"], "children": ["c"]}},
            "households": {"h": {"members": ["a", "b", "c"]}},
        },
    )


# Income Tax Act 2007, section MD 8: the credit needs both partners to be off
# main benefits. NZ Superannuation and a veteran's pension are not main benefits.
@pytest.mark.parametrize(
    "first,second,benefit,credit",
    [
        # The partner can take over: (669.40 - 0.7 x 558) / 2 = 139.40 a week.
        pytest.param({}, {}, 7248.80, 0, id="payment_goes_on"),
        pytest.param({}, {HOURS: 30}, 0, 7670, id="both_full_time"),
        pytest.param({}, {HOURS: 30} | EXCLUDED, 0, 0, id="excluded_payment"),
        pytest.param(MAIN_BENEFIT, {}, 0, 0, id="partner_on_main_benefit"),
        pytest.param(SUPER, {}, 0, 7670, id="partner_on_super_or_pension"),
    ],
)
def test_working_couple(system, first, second, benefit, credit):
    first = PARTNERED | {"employment_income": 37336, HOURS: 40} | first
    sim = _couple_with_child(system, first, PARTNER | second, income=718)
    assert sim.calculate("jobseeker_support", "2027").tolist() == pytest.approx(
        [benefit, benefit, 0], abs=0.01
    )
    assert sim.calculate("in_work_tax_credit", "2027")[0] == pytest.approx(credit)


# Income Tax Act 2007, sections MC 6(b) and ME 1. Net income is 31,200 less tax
# of 4,368, and 36,604 - 26,832 = 9,772.
@pytest.mark.parametrize(
    "partner,credit",
    [
        pytest.param(MAIN_BENEFIT, 0, id="main_benefit"),
        pytest.param(SUPER, 9772, id="super_or_pension"),
    ],
)
def test_minimum_family_tax_credit(system, partner, credit):
    work = {"employment_income": 31200, "work_hours_per_week": 40}
    sim = _couple_with_child(system, PARTNERED | work | partner, PARTNER, income=600)
    assert sim.calculate("jobseeker_support", "2027")[0] == 0
    assert sim.calculate("minimum_family_tax_credit", "2027")[0] == pytest.approx(
        credit
    )


@pytest.mark.parametrize("order", ["abc", "cba"])
@pytest.mark.parametrize("source", [HOURS, "work_hours_per_week"])
def test_independent_units_and_years(system, order, source):
    people = {
        k: {
            field: dict.fromkeys(["2022", "2026", "2027"], value)
            for field, value in PARTNERED.items()
        }
        for k in order
    }
    people["a"][source] = {"2022": 30, "2027": 30}
    people["b"][source] = {"2022": 30, "2027": 30}
    sim = Simulation(
        tax_benefit_system=system,
        situation={
            "people": people,
            "benefit_units": {"u": {"adults": ["a", "b"]}, "v": {"adults": ["c"]}},
            "households": {"h": {"members": ["a", "b"]}, "i": {"members": ["c"]}},
        },
    )
    for year in ("2022", "2026", "2027"):
        assert sim.calculate(ENDED, year).tolist() == [
            year == "2027" and k != "c" for k in order
        ]
    assert (sim.calculate("jobseeker_support", "2027") > 0).tolist() == [
        k == "c" for k in order
    ]

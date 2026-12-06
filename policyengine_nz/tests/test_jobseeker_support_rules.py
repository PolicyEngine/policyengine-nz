"""Jobseeker Support rules that YAML cases cannot state.

Each expected amount is 52 times a weekly amount from Schedule 4 Part 1 clause
1 of the Social Security Act 2018 (from 1 April 2026 unless a test says
otherwise), less the income-test reduction. The comments give the weekly sum.
"""

import numpy as np
import pytest
from policyengine_core.errors import ParameterNotFoundError
from policyengine_core.periods import instant
from policyengine_core.simulations import Simulation
from policyengine_core.variables import QuantityType

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.tests.calculated import store_as_calculated

GRANT = {"receiving_jobseeker_support": True, "age": 40}
PARTNERED = {**GRANT, "has_partner": True}
PARTNER = {"age": 42, "has_partner": True}
PERIOD = "2027"


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _simulation(system, people, units, households=None, period=PERIOD):
    """Build people, their benefit units and, unless given, one household."""
    households = households or {"household": list(people)}
    situation = {
        "people": {
            name: {key: {period: value} for key, value in inputs.items()}
            for name, inputs in people.items()
        },
        "benefit_units": {
            name: {
                key: value if key in ("adults", "children") else {period: value}
                for key, value in unit.items()
            }
            for name, unit in units.items()
        },
        "households": {name: {"members": m} for name, m in households.items()},
    }
    return Simulation(tax_benefit_system=system, situation=situation)


def _weekly(simulation, period=PERIOD):
    return (simulation.calculate("jobseeker_support", period) / 52).tolist()


def _single(system, inputs, children=(), income=0, period=PERIOD):
    """Return the weekly payment of one adult with children of these ages."""
    people = {
        "adult": inputs,
        **{f"child_{i}": {"age": a} for i, a in enumerate(children)},
    }
    unit = {
        "adults": ["adult"],
        "children": [name for name in people if name != "adult"],
        "jobseeker_weekly_assessable_income": income,
    }
    simulation = _simulation(system, people, {"unit": unit}, period=period)
    return _weekly(simulation, period)[0]


def _couple(system, first=PARTNERED, second=PARTNER, children=(), income=0):
    people = {"first": first, "second": second}
    people |= {f"child_{i}": {"age": a} for i, a in enumerate(children)}
    unit = {
        "adults": ["first", "second"],
        "children": [name for name in people if name.startswith("child")],
        "jobseeker_weekly_assessable_income": income,
    }
    return _weekly(_simulation(system, people, {"unit": unit}))[:2]


def _reformed(**changes):
    """Return a system with each named rate changed from 1 April 2026."""
    system = NewZealandTaxBenefitSystem()
    rates = system.parameters.gov.msd.jobseeker.payment_rates.rates
    for name, value in changes.items():
        rates.children[name].update(start=instant("2026-04-01"), value=value)
    system._parameters_at_instant_cache = {}
    return system


AT_HOME = {"jobseeker_lives_with_parent": True}
UNDER_14 = {"jobseeker_dependent_child_status": "YOUNGEST_UNDER_14"}
OVER_14 = {"jobseeker_dependent_child_status": "YOUNGEST_14_OR_OVER"}
NO_CHILD = {"jobseeker_dependent_child_status": "NONE"}


# At $300 a week, Income Test 1 deducts 27 + 35 = 62 and Income Test 3 deducts
# 98, so the test each clause uses shows in the amount.
@pytest.mark.parametrize(
    ("inputs", "children", "weekly"),
    [
        # Clause 1(a) sets no child condition: 276.46 - 98.
        pytest.param({"age": 17, **AT_HOME}, [8], 178.46, id="a_child_under_14"),
        pytest.param({"age": 19, **AT_HOME}, [13, 15], 178.46, id="a_youngest_13"),
        pytest.param({"age": 19, **AT_HOME, **UNDER_14}, [], 178.46, id="a_status"),
        pytest.param({"age": 19, **AT_HOME}, [], 178.46, id="a_no_child"),
        pytest.param(
            {"age": 19, **AT_HOME, "is_sole_parent": True}, [], 178.46, id="a_sole"
        ),
        # Clause 1(e) covers any single beneficiary: 521.52 - 62.
        pytest.param({"age": 19, **AT_HOME}, [14], 459.52, id="e_youngest_14"),
        pytest.param({"age": 19, **AT_HOME}, [17, 15], 459.52, id="e_youngest_15"),
        pytest.param({"age": 17, **AT_HOME, **OVER_14}, [], 459.52, id="e_status"),
        # Clause 1(f) covers any other single beneficiary: 521.52 - 62.
        pytest.param({"age": 20, **AT_HOME}, [8], 459.52, id="f_20_at_home"),
        pytest.param({"age": 19}, [8], 459.52, id="f_19_away"),
        pytest.param({"age": 17, **UNDER_14}, [], 459.52, id="f_17_status"),
        pytest.param({"age": 40}, [0], 459.52, id="f_40"),
        # A child-role member aged 18 is no dependent child, nor is one that the
        # status removes: clause 1(b) 324.50 - 98 and clause 1(d) 372.55 - 98.
        pytest.param({"age": 24}, [18], 226.50, id="b_child_role_18"),
        pytest.param({"age": 40}, [18], 274.55, id="d_child_role_18"),
        pytest.param({"age": 40, **NO_CHILD}, [8], 274.55, id="d_status_none"),
        pytest.param({"age": 40, **AT_HOME}, [], 274.55, id="d_at_home_at_40"),
        # Clause 1(c): 384.52 - 62, from 25 and without a dependent child.
        pytest.param(
            {"age": 25, "jobseeker_2013_transfer": True}, [], 322.52, id="c_at_25"
        ),
        pytest.param(
            {"age": 24, "jobseeker_2013_transfer": True}, [], 226.50, id="b_at_24"
        ),
    ],
)
def test_single_beneficiary_clause_order(system, inputs, children, weekly):
    result = _single(system, {**GRANT, **inputs}, children, income=300)
    assert result == pytest.approx(weekly, abs=0.001)


@pytest.mark.parametrize(
    ("age", "weekly"),
    [
        (None, 0),
        (0, 0),
        (15, 0),
        (16, 324.50),
        (17, 324.50),
        (24, 324.50),
        (25, 372.55),
    ],
)
def test_no_payment_under_16_or_without_an_age(system, age, weekly):
    inputs = {"receiving_jobseeker_support": True}
    if age is not None:
        inputs["age"] = age
    assert _single(system, inputs) == pytest.approx(weekly, abs=0.001)


def test_a_child_role_member_without_an_age_counts_as_under_14(system):
    people = {"adult": {**GRANT, "age": 19, **AT_HOME}, "child": {}}
    unit = {"adults": ["adult"], "children": ["child"]}
    result = _weekly(_simulation(system, people, {"unit": unit}))
    assert result == pytest.approx([276.46, 0], abs=0.001)


# Clause 6 treats a beneficiary with a partner as single for clauses 1(e) and
# 1(f), and clause 1(a) covers only an actual single beneficiary. At $300 a week
# Income Test 1 deducts 62. The reform gives clause 1(e) its own rate.
@pytest.mark.parametrize("age", [17, 19, 20, 40])
@pytest.mark.parametrize(
    ("inputs", "children", "weekly"),
    [
        ({}, [8], 459.52),
        ({}, [14], 539.52),
        ({}, [13, 15], 459.52),
        (UNDER_14, [], 459.52),
        (OVER_14, [], 539.52),
        ({}, [], 459.52),
    ],
)
def test_clause_6_treats_a_partnered_person_as_single_for_1e_and_1f(
    age, inputs, children, weekly
):
    system = _reformed(single_youngest_child_14_or_over=601.52)
    person = {**PARTNERED, "age": age, **AT_HOME, "is_sole_parent": True, **inputs}
    result = _single(system, person, children, income=300)
    assert result == pytest.approx(weekly, abs=0.001)


# The dependent child proxy reads ages alone, for the count and the youngest
# child, so is_child does not move either.
@pytest.mark.parametrize(
    ("ages", "is_child", "weekly"),
    [
        # An 18-year-old is no dependent child: clause 1(d).
        ([18], [True], 372.55),
        ([18], [False], 372.55),
        # Clause 1(f), or clause 1(e) at the reformed rate.
        ([8], [False], 521.52),
        ([17], [False], 601.52),
        ([8, 15], [False, True], 521.52),
        ([15, 8], [True, False], 521.52),
        ([15, 18], [True, True], 601.52),
        ([13, 15], [True, False], 521.52),
    ],
)
def test_dependent_children_are_counted_by_age(ages, is_child, weekly):
    system = _reformed(single_youngest_child_14_or_over=601.52)
    people = {"adult": GRANT} | {
        f"child_{i}": {"age": age, "is_child": flag}
        for i, (age, flag) in enumerate(zip(ages, is_child))
    }
    unit = {"adults": ["adult"], "children": list(people)[1:]}
    result = _weekly(_simulation(system, people, {"unit": unit}))
    assert result[0] == pytest.approx(weekly, abs=0.001)


# A 17-year-old grantee in the child role has no dependent child: clause 1(b).
def test_a_grantee_in_the_child_role_has_no_dependent_child(system):
    people = {"adult": GRANT, "teen": {**GRANT, "age": 17}, "child": {"age": 8}}
    units = {"unit": {"adults": ["adult"], "children": ["teen", "child"]}}
    result = _weekly(_simulation(system, people, units))
    assert result == pytest.approx([521.52, 324.50, 0], abs=0.001)


# Twelve branches of clause 1, each with its own rate.
BRANCHES = {
    "single_under_20_living_with_parent": ([276.46], {**GRANT, "age": 19, **AT_HOME}),
    "single_18_24": ([324.50], {**GRANT, "age": 20}),
    "single_2013_transfer": ([384.52], {**GRANT, "jobseeker_2013_transfer": True}),
    "single_25_plus": ([372.55], GRANT),
    "single_youngest_child_14_or_over": ([521.52], {**GRANT, **OVER_14}),
    "sole_parent": ([521.52], {**GRANT, **UNDER_14}),
    "couple_one_eligible": (
        [316.97],
        {**PARTNERED, "jobseeker_partner_has_main_benefit": True},
    ),
    "partnered_with_children": (
        [334.70],
        {**PARTNERED, "jobseeker_partner_has_main_benefit": True, **UNDER_14},
    ),
    "partner_on_super": (
        [316.97],
        {**PARTNERED, "jobseeker_partner_has_super_or_veterans_pension": True},
    ),
    "partner_on_super_with_children": (
        [334.70],
        {
            **PARTNERED,
            "jobseeker_partner_has_super_or_veterans_pension": True,
            **UNDER_14,
        },
    ),
    "couple_both_eligible": ([316.97], PARTNERED),
    "couple_with_children": ([334.70], {**PARTNERED, **UNDER_14}),
    "partner_ineligible": (
        [316.97],
        {**PARTNERED, "jobseeker_partner_ineligible": True},
    ),
    "partner_ineligible_with_children": (
        [334.70],
        {**PARTNERED, "jobseeker_partner_ineligible": True, **UNDER_14},
    ),
}


def test_branches_cover_every_rate(system):
    rates = system.parameters.gov.msd.jobseeker.payment_rates.rates
    assert set(rates.children) == set(BRANCHES)


@pytest.mark.parametrize("name", sorted(BRANCHES))
def test_a_rise_in_one_rate_moves_only_its_branch(system, name):
    (amount,), _ = BRANCHES[name]
    # A clause 1(j) rate is a couple's, and the beneficiary gets half.
    half = 2 if name in ("couple_both_eligible", "couple_with_children") else 1
    reformed = _reformed(**{name: half * (amount + 1)})
    for other, ((weekly,), inputs) in BRANCHES.items():
        expected = weekly + (other == name)
        assert _single(system, inputs) == pytest.approx(weekly, abs=0.001), other
        assert _single(reformed, inputs) == pytest.approx(expected, abs=0.001), other


def test_a_status_set_for_one_person_leaves_others_automatic(system):
    parent = {**GRANT, "age": 30}
    people = {
        "parent": parent,
        "child": {"age": 8},
        "other": {**GRANT, **NO_CHILD},
        "other_child": {"age": 8},
    }
    units = {
        "unit": {"adults": ["parent"], "children": ["child"]},
        "other_unit": {"adults": ["other"], "children": ["other_child"]},
    }
    result = _weekly(_simulation(system, people, units))
    assert result == pytest.approx([521.52, 0, 372.55, 0], abs=0.001)


@pytest.mark.parametrize(
    ("first", "second", "children", "weekly"),
    [
        # Either partner's dependent child gives clause 1(j)(ii), 669.40 / 2.
        ({}, {}, [], 316.97),
        ({}, UNDER_14, [], 334.70),
        (UNDER_14, {}, [], 334.70),
        ({}, OVER_14, [], 334.70),
        ({}, {}, [8], 334.70),
        ({}, {}, [18], 316.97),
        (NO_CHILD, NO_CHILD, [8], 316.97),
        # With one partner's status set, the other's automatic result counts.
        (NO_CHILD, {}, [8], 334.70),
    ],
)
def test_either_partners_dependent_child_counts(
    system, first, second, children, weekly
):
    result = _couple(system, {**PARTNERED, **first}, {**PARTNER, **second}, children)
    assert result == pytest.approx([weekly, weekly], abs=0.001)


SUPER = {"age": 67, "has_partner": True, "receiving_nz_super": True}


# Clause 1(h)(i): 316.97, less 0.35 x 140 at $300 of combined income. A partner
# on NZ Superannuation gets no Jobseeker Support, whatever the Super amount.
@pytest.mark.parametrize("superannuation", [None, 0, 25591.28])
def test_a_super_grant_counts_whatever_its_amount(system, superannuation):
    second = dict(SUPER)
    if superannuation is not None:
        second["nz_superannuation"] = superannuation
    result = _couple(system, PARTNERED, second, income=300)
    assert result == pytest.approx([267.97, 0], abs=0.001)


def test_a_super_grant_counts_when_its_rates_are_reformed_to_zero():
    system = NewZealandTaxBenefitSystem()
    rates = system.parameters.gov.msd.superannuation.payment_rates.rates
    for rate in rates.children.values():
        rate.update(start=instant("2025-04-01"), value=0)
    system._parameters_at_instant_cache = {}
    result = _couple(system, PARTNERED, SUPER, income=300)
    assert result == pytest.approx([267.97, 0], abs=0.001)


@pytest.mark.parametrize(
    ("age", "expected"),
    [(64, [316.97, 316.97]), (65, [316.97, 0]), (66, [316.97, 0])],
)
def test_super_counts_from_its_age_threshold(system, age, expected):
    result = _couple(system, PARTNERED, {**SUPER, "age": age})
    assert result == pytest.approx(expected, abs=0.001)


# The threshold is the parameter: at a threshold of 66, a partner aged 65 gets no
# NZ Superannuation, so clause 1(j)(i) applies.
@pytest.mark.parametrize(("age", "expected"), [(65, [316.97] * 2), (66, [316.97, 0])])
def test_super_counts_from_a_reformed_age_threshold(age, expected):
    system = NewZealandTaxBenefitSystem()
    eligibility = system.parameters.gov.msd.superannuation.payment_rates.eligibility
    eligibility.age_threshold.update(start=instant("2025-04-01"), value=66)
    system._parameters_at_instant_cache = {}
    result = _couple(system, PARTNERED, {**SUPER, "age": age})
    assert result == pytest.approx(expected, abs=0.001)


# A linked partner's award decides before either input. Where none decides, the
# main benefit input takes precedence. Clause 1(g) pays 401 and clause 1(h) 501.
MAIN_BENEFIT = {"jobseeker_partner_has_main_benefit": True}
SUPER_OR_PENSION = {"jobseeker_partner_has_super_or_veterans_pension": True}


@pytest.mark.parametrize(
    ("flags", "partner", "expected"),
    [
        ({}, SUPER, [501, 0]),
        (MAIN_BENEFIT, SUPER, [501, 0]),
        (SUPER_OR_PENSION, SUPER, [501, 0]),
        ({**MAIN_BENEFIT, **SUPER_OR_PENSION}, SUPER, [501, 0]),
        ({}, PARTNERED, [401, 401]),
        (MAIN_BENEFIT, PARTNERED, [401, 401]),
        (SUPER_OR_PENSION, PARTNERED, [401, 401]),
        ({**MAIN_BENEFIT, **SUPER_OR_PENSION}, PARTNERED, [401, 401]),
        (MAIN_BENEFIT, PARTNER, [401, 0]),
        (SUPER_OR_PENSION, PARTNER, [501, 0]),
        ({**MAIN_BENEFIT, **SUPER_OR_PENSION}, PARTNER, [401, 0]),
        ({}, PARTNER, [316.97, 316.97]),
        # A grant to a partner under 16, or Superannuation below its age threshold,
        # is no award, so the input decides.
        (MAIN_BENEFIT, {**SUPER, "age": 64}, [401, 0]),
        (SUPER_OR_PENSION, {**PARTNERED, "age": 15}, [501, 0]),
        # A partner with both, which section 18 bars, counts under clause 1(g).
        ({}, {**PARTNERED, **SUPER}, [401, 401]),
    ],
)
def test_a_linked_partners_award_decides_the_clause(flags, partner, expected):
    system = _reformed(couple_one_eligible=401, partner_on_super=501)
    result = _couple(system, {**PARTNERED, **flags}, partner)
    assert result == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize(
    ("flags", "weekly"),
    [
        (MAIN_BENEFIT, 401),
        (SUPER_OR_PENSION, 501),
        ({**MAIN_BENEFIT, **SUPER_OR_PENSION}, 401),
    ],
)
def test_inputs_decide_for_a_partner_outside_the_unit(flags, weekly):
    system = _reformed(couple_one_eligible=401, partner_on_super=501)
    assert _single(system, {**PARTNERED, **flags}) == pytest.approx(weekly, abs=0.001)


# Both partners' own grants, clause 1(g)(i): no half passes between them.
@pytest.mark.parametrize("age", [16, 40])
def test_both_partners_grants(system, age):
    result = _couple(system, PARTNERED, {**PARTNERED, "age": age})
    assert result == pytest.approx([316.97, 316.97], abs=0.001)


# A partner aged 15 has no grant in the model, so clause 1(j)(i) applies.
def test_a_partner_under_16_has_no_grant(system):
    reformed = _reformed(couple_one_eligible=1)
    result = _couple(reformed, PARTNERED, {**PARTNERED, "age": 15})
    assert result == pytest.approx([316.97, 316.97], abs=0.001)


@pytest.mark.parametrize("position", [0, 1, 2])
def test_an_empty_benefit_unit_changes_nothing(system, position):
    people = {"first": PARTNERED, "second": PARTNER, "single": GRANT}
    units = [
        ("couple", {"adults": ["first", "second"]}),
        ("single_unit", {"adults": ["single"]}),
    ]
    units.insert(position, ("empty", {"adults": []}))
    result = _weekly(_simulation(system, people, dict(units)))
    assert result == pytest.approx([316.97, 316.97, 372.55], abs=0.001)


# Without benefit_units, everyone is an adult in one unit, whatever household
# they live in, so a third person keeps two partners from being linked.
@pytest.mark.parametrize(
    ("households", "expected"),
    [
        ({"home": ["first", "second"]}, [316.97, 316.97]),
        ({"home": ["first", "second", "third"]}, [316.97, 0, 0]),
        ({"home": ["first", "second"], "other_home": ["third"]}, [316.97, 0, 0]),
    ],
)
def test_omitted_benefit_units_put_everyone_in_one_unit(system, households, expected):
    inputs = {"first": PARTNERED, "second": PARTNER, "third": {"age": 30}}
    people = {
        name: {key: {PERIOD: value} for key, value in inputs[name].items()}
        for members in households.values()
        for name in members
    }
    situation = {
        "people": people,
        "households": {name: {"members": m} for name, m in households.items()},
    }
    result = _weekly(Simulation(tax_benefit_system=system, situation=situation))
    assert result == pytest.approx(expected, abs=0.001)


# The minimum age applies to a person's own grant. A partner without an age, or
# under 16, still gets the partner's half of a clause 1(j) rate.
@pytest.mark.parametrize("partner", [{}, {"age": 15}, {**GRANT, "age": 15}])
def test_a_partners_share_does_not_depend_on_the_partners_age(system, partner):
    result = _couple(system, PARTNERED, {"has_partner": True, **partner})
    assert result == pytest.approx([316.97, 316.97], abs=0.001)


def test_members_order_changes_nothing(system):
    people = {"second": PARTNER, "child": {"age": 3}, "first": PARTNERED}
    units = {"unit": {"adults": ["first", "second"], "children": ["child"]}}
    result = _weekly(_simulation(system, people, units))
    assert result == pytest.approx([334.70, 0, 334.70], abs=0.001)


@pytest.mark.parametrize(
    ("households", "expected"),
    [
        ({"home": ["first", "second", "other"]}, [316.97, 316.97, 0]),
        ({"other_home": ["other"], "home": ["first", "second"]}, [316.97, 316.97, 0]),
        # Adults in different households are not linked as partners.
        ({"home": ["first"], "other_home": ["second", "other"]}, [316.97, 0, 0]),
    ],
)
def test_partners_are_linked_only_in_one_household(system, households, expected):
    people = {"first": PARTNERED, "second": PARTNER, "other": {"age": 30}}
    units = {"couple": {"adults": ["first", "second"]}, "single": {"adults": ["other"]}}
    result = _weekly(_simulation(system, people, units, households))
    assert result == pytest.approx(expected, abs=0.001)


# An adult in another household is not linked, so an award to that adult leaves
# clause 1(j) in place: half of 633.94, where clause 1(g) pays 401 and 1(h) 501.
@pytest.mark.parametrize("second", [PARTNERED, SUPER, {**PARTNERED, **SUPER}])
@pytest.mark.parametrize("reverse", [False, True])
def test_an_unlinked_adults_award_does_not_decide_the_clause(second, reverse):
    system = _reformed(couple_one_eligible=401, partner_on_super=501)
    people = {"first": PARTNERED, "second": second}
    adults = ["second", "first"] if reverse else ["first", "second"]
    households = {"home": ["first"], "other_home": ["second"]}
    units = {"unit": {"adults": adults}}
    result = _weekly(_simulation(system, people, units, households))
    assert result[0] == pytest.approx(316.97, abs=0.001)


@pytest.mark.parametrize(
    "name, phrase",
    [
        (
            "jobseeker_partner_has_main_benefit",
            "A linked partner set to receive both counts under clause 1(g).",
        ),
        (
            "jobseeker_partner_has_super_or_veterans_pension",
            "even if receiving_nz_super is also set.",
        ),
    ],
)
def test_documentation_names_the_clause_for_two_linked_awards(system, name, phrase):
    assert phrase in system.variables[name].documentation


# Partners in separate units are not linked: the model leaves out the partner's
# half of a clause 1(j) rate, as the description of the variable says.
def test_partners_in_separate_units_are_not_linked(system):
    people = {"first": PARTNERED, "second": PARTNER}
    units = {"a": {"adults": ["first"]}, "b": {"adults": ["second"]}}
    result = _weekly(_simulation(system, people, units))
    assert result == pytest.approx([316.97, 0], abs=0.001)


# Work and Income's example: $390.53 of combined income counts as $390, so the
# couple gets 633.94 - 0.7 x 230 = 472.94 a week, 236.47 each.
@pytest.mark.parametrize(
    ("income", "weekly"),
    [
        (390, 236.47),
        (390.53, 236.47),
        (390.99, 236.47),
        (391, 236.12),
        (160.99, 316.97),
        (161, 316.62),
        (-50, 316.97),
        (0.99, 316.97),
    ],
)
def test_income_counts_in_whole_dollars(system, income, weekly):
    result = _couple(system, income=income)
    assert result == pytest.approx([weekly, weekly], abs=0.001)


# Income Test 1, clause 1(f): 521.52 less 30c per dollar from 160 to 250 and 70c
# above. Income Test 4, clause 1(g)(i): 316.97 less 35c per dollar above 160.
@pytest.mark.parametrize(
    ("income", "test_1", "test_4"),
    [
        (159.99, 521.52, 316.97),
        (160, 521.52, 316.97),
        (160.99, 521.52, 316.97),
        (161, 521.22, 316.62),
        (249.99, 494.82, 285.82),
        (250, 494.52, 285.47),
        (250.99, 494.52, 285.47),
        (251, 493.82, 285.12),
        (300.5, 459.52, 267.97),
    ],
)
def test_income_tests_1_and_4_count_whole_dollars(system, income, test_1, test_4):
    sole = _single(system, {**GRANT, **UNDER_14}, income=income)
    assert sole == pytest.approx(test_1, abs=0.001)
    both = _single(system, {**PARTNERED, **MAIN_BENEFIT}, income=income)
    assert both == pytest.approx(test_4, abs=0.001)


@pytest.mark.parametrize(
    ("income", "weekly"), [(np.nan, 0), (np.inf, 0), (-np.inf, 372.55)]
)
def test_missing_and_unbounded_income_give_finite_results(system, income, weekly):
    if not np.isnan(income):
        assert _single(system, GRANT, income=income) == pytest.approx(weekly, abs=0.001)
        return
    # Core refuses NaN in a numeric input, so NaN comes from a calculation.
    with pytest.raises(ValueError, match="contains NaN"):
        _single(system, GRANT, income=income)
    simulation = _simulation(system, {"adult": GRANT}, {"unit": {"adults": ["adult"]}})
    store_as_calculated(
        simulation, "jobseeker_weekly_assessable_income", PERIOD, [income]
    )
    assert _weekly(simulation) == pytest.approx([weekly], abs=0.001)


def test_weekly_income_is_a_stock(system):
    variable = system.variables["jobseeker_weekly_assessable_income"]
    assert variable.quantity_type == QuantityType.STOCK
    simulation = _simulation(system, {"adult": GRANT}, {"unit": {"adults": ["adult"]}})
    simulation.set_input(
        "jobseeker_weekly_assessable_income", "month:2026-01:24", np.array([300.0])
    )
    for period in ("2026", "2027", "2027-01"):
        income = simulation.calculate("jobseeker_weekly_assessable_income", period)
        assert income.tolist() == [300]
    # 372.55 - 98.
    assert _weekly(simulation) == pytest.approx([274.55], abs=0.001)


# Each period reads the rates on its start date. Clause 1(d) rates.
@pytest.mark.parametrize(
    ("period", "weekly"),
    [
        ("2023", 315.00),
        ("2026", 361.32),
        ("2027", 372.55),
        ("year:2022-04", 315.00),
        ("year:2026-04", 372.55),
        ("year:2025-07", 361.32),
    ],
)
def test_period_reads_the_rates_on_its_start_date(system, period, weekly):
    simulation = _simulation(system, {"adult": {}}, {"unit": {"adults": ["adult"]}})
    simulation.set_input("receiving_jobseeker_support", period, np.array([True]))
    simulation.set_input("age", period, np.array([40]))
    assert _weekly(simulation, period) == pytest.approx([weekly], abs=0.001)


@pytest.mark.parametrize("period", ["2022", "year:2021-04"])
def test_periods_before_1_april_2022_raise(system, period):
    simulation = _simulation(system, {"adult": {}}, {"unit": {"adults": ["adult"]}})
    simulation.set_input("receiving_jobseeker_support", period, np.array([True]))
    simulation.set_input("age", period, np.array([40]))
    with pytest.raises(ParameterNotFoundError):
        simulation.calculate("jobseeker_support", period)


# These tests read the clause 1(d) parameter directly to check the rates on
# 31 March and 1 April and the missing rate before 1 April 2022.
@pytest.mark.parametrize(
    ("day", "weekly"),
    [("2022-04-01", 315.00), ("2026-03-31", 361.32), ("2026-04-01", 372.55)],
)
def test_the_rate_in_force_on_a_day(system, day, weekly):
    rates = system.parameters(day).gov.msd.jobseeker.payment_rates.rates
    assert rates.single_25_plus == pytest.approx(weekly, abs=0.001)


def test_no_rate_is_in_force_on_31_march_2022(system):
    rates = system.parameters("2022-03-31").gov.msd.jobseeker.payment_rates.rates
    with pytest.raises(ParameterNotFoundError):
        rates.single_25_plus


def test_month_and_sum(system):
    simulation = _simulation(system, {"adult": GRANT}, {"unit": {"adults": ["adult"]}})
    annual = 52 * 372.55
    month = simulation.calculate("jobseeker_support", "2027-01")
    assert month.tolist() == pytest.approx([annual / 12], abs=0.01)
    total = simulation.calculate_add("jobseeker_support", PERIOD)
    assert total.tolist() == pytest.approx([annual], abs=0.01)


# Issue #17: Schedule 4 Part 1 clause 3 (partner ineligible) and clause 2
# (housekeeper increase).


@pytest.mark.parametrize(
    ("period", "has_child", "weekly_income", "expected_weekly"),
    [
        # Case 1: no children, no income -> $316.97/wk ($4,120.61 over 13 wks).
        ("2027", False, 0.0, 316.97),
        # Case 2: one dependent child -> $334.70/wk ($4,351.10 over 13 wks).
        ("2027", True, 0.0, 334.70),
        # Case 3: $300/wk income -> $316.97 - $49 = $267.97/wk ($3,483.61 over 13 wks).
        ("2027", False, 300.0, 267.97),
        # Case 4: $161/wk couple income -> $316.97 - $0.35 = $316.62/wk ($4,116.06 over 13 wks).
        ("2027", False, 161.0, 316.62),
        # Case 5: strike, $200/wk couple income -> $316.97 - $14 = $302.97/wk.
        ("2027", False, 200.0, 302.97),
        # Case 7: 2025-26 rates (SL 2025/9) -> $307.42 and $324.61.
        ("2026", False, 0.0, 307.42),
        ("2026", True, 0.0, 324.61),
    ],
)
def test_clause_3_partner_ineligible_rates_and_income_test_4(
    system, period, has_child, weekly_income, expected_weekly
):
    people = {
        "claimant": {
            "age": 30,
            "receiving_jobseeker_support": True,
            "has_partner": True,
            "jobseeker_partner_ineligible": True,
        },
        "partner": {"age": 30, "has_partner": True},
    }
    unit = {"adults": ["claimant", "partner"]}
    if has_child:
        people["child"] = {"age": 4}
        unit["children"] = ["child"]
    if weekly_income:
        unit["jobseeker_weekly_assessable_income"] = weekly_income
    sim = _simulation(system, people, {"unit": unit}, period=period)
    annual = sim.calculate("jobseeker_support", period)
    # Full 52 weeks under clause 3: claimant gets 52 × expected_weekly, partner gets $0.
    assert annual[0] == pytest.approx(52 * expected_weekly, abs=0.05)
    assert annual[1] == pytest.approx(0.0, abs=1e-6)
    # 13-week equivalent matches exact statutory 13-week totals.
    assert (annual[0] / 52.0) * 13.0 == pytest.approx(13 * expected_weekly, abs=0.02)


def test_clause_3_part_year_13_weeks_then_39_weeks_clause_1_j(system):
    """Issue #17 test case 9: 13 weeks cl 3(i) + 39 weeks cl 1(j)(i) reg 191(2) split."""
    people = {
        "claimant": {
            "age": 30,
            "receiving_jobseeker_support": True,
            "has_partner": True,
            "jobseeker_partner_ineligible": True,
            "jobseeker_partner_ineligible_weeks": 13,
        },
        "partner": {"age": 30, "has_partner": True},
    }
    sim = _simulation(system, people, {"unit": {"adults": ["claimant", "partner"]}})
    annual = sim.calculate("jobseeker_support", PERIOD)
    # Claimant: 13 × $316.97 ($4,120.61) + 39 × $316.97 ($12,361.83) = $16,482.44.
    # Partner: $0 during 13 ineligible weeks + 39 × $316.97 ($12,361.83).
    assert annual[0] == pytest.approx(16_482.44, abs=0.05)
    assert annual[1] == pytest.approx(12_361.83, abs=0.05)


def test_clause_3_uses_claimants_own_dependent_children_not_partners(system):
    """Clause 3(ii) counts only the claimant's own dependent children (not partner's alone)."""
    people = {
        "claimant": {
            "age": 30,
            "receiving_jobseeker_support": True,
            "has_partner": True,
            "jobseeker_partner_ineligible": True,
            "jobseeker_dependent_child_status": "NONE",
        },
        "partner": {
            "age": 30,
            "has_partner": True,
            "jobseeker_dependent_child_status": "YOUNGEST_UNDER_14",
        },
    }
    sim = _simulation(system, people, {"unit": {"adults": ["claimant", "partner"]}})
    annual = sim.calculate("jobseeker_support", PERIOD)
    # Claimant has no own dependent child -> cl 3(i) ($316.97/wk), not cl 3(ii) ($334.70/wk).
    assert annual[0] == pytest.approx(52 * 316.97, abs=0.05)
    assert annual[1] == pytest.approx(0.0, abs=1e-6)


def test_clause_3_does_not_apply_without_ineligible_flag_or_with_own_benefit(system):
    """Issue #17 test case 6 and mutual exclusivity with clause 1(g)."""
    # Case 6: partner not ineligible -> cl 1(j)(i) $633.94 split 50/50.
    sim_j = _simulation(
        system,
        {
            "claimant": {
                "age": 30,
                "receiving_jobseeker_support": True,
                "has_partner": True,
            },
            "partner": {"age": 30, "has_partner": True},
        },
        {"unit": {"adults": ["claimant", "partner"]}},
    )
    assert sim_j.calculate("jobseeker_support", PERIOD).tolist() == pytest.approx(
        [52 * 316.97, 52 * 316.97], abs=0.05
    )

    # Partner has own grant -> cl 1(g) takes precedence even if flag is set.
    sim_g = _simulation(
        system,
        {
            "claimant": {
                "age": 30,
                "receiving_jobseeker_support": True,
                "has_partner": True,
                "jobseeker_partner_ineligible": True,
            },
            "partner": {
                "age": 30,
                "receiving_jobseeker_support": True,
                "has_partner": True,
            },
        },
        {"unit": {"adults": ["claimant", "partner"]}},
    )
    assert sim_g.calculate("jobseeker_support", PERIOD).tolist() == pytest.approx(
        [52 * 316.97, 52 * 316.97], abs=0.05
    )


@pytest.mark.parametrize("bad_weeks", [-1.0, 53.0, float("nan"), float("inf")])
def test_clause_3_rejects_out_of_range_weeks(system, bad_weeks):
    with pytest.raises(ValueError, match="jobseeker_partner_ineligible_weeks"):
        sim = _simulation(
            system,
            {
                "claimant": {
                    "age": 30,
                    "receiving_jobseeker_support": True,
                    "has_partner": True,
                    "jobseeker_partner_ineligible": True,
                    "jobseeker_partner_ineligible_weeks": bad_weeks,
                }
            },
            {"unit": {"adults": ["claimant"]}},
        )
        sim.calculate("jobseeker_support", PERIOD)


def test_clause_2_housekeeper_increase_cap(system):
    """Issue #17 test case 8: $350 capped at $316.97; $200 unchanged; negative floored at $0."""
    for assessed, expected_capped in [(350.0, 316.97), (200.0, 200.0), (-10.0, 0.0)]:
        sim = _simulation(
            system,
            {
                "adult": {
                    **GRANT,
                    "jobseeker_housekeeper_increase_weekly": assessed,
                }
            },
            {"unit": {"adults": ["adult"]}},
        )
        assert sim.calculate("jobseeker_weekly_housekeeper_increase", PERIOD)[
            0
        ] == pytest.approx(expected_capped, abs=0.01)
        assert sim.calculate("jobseeker_support", PERIOD)[0] == pytest.approx(
            52 * (372.55 + expected_capped), abs=0.05
        )

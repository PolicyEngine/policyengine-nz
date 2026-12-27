"""Tests for Youth Payment and Young Parent Payment (SSA 2018 ss 49, 54, 56 and 61, Sch 4 Pt 6)."""

import numpy as np
import pytest
from policyengine_core.periods import period as core_period
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem
from policyengine_nz.variables.gov.msd.accommodation_supplement.income import (
    partner_jobseeker_awards,
)


def _sim(situation: dict) -> Simulation:
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )


def test_yp_ypp_all_five_schedule_4_part_6_rates():
    # Effective 1 April 2026 (SL 2026/36):
    # - Item 1: single, no children -> $324.50/wk
    # - Item 2: single 16-17 living with/supported by parent with child -> $300.86/wk
    # - Item 3: any other single with child -> $521.52/wk
    # - Item 4: partnered, no children -> $316.97/wk
    # - Item 5: partnered, with child -> $334.70/wk
    sim = _sim(
        {
            "people": {
                "yp_single": {
                    "age": {"2027": 17},
                    "receiving_youth_payment": {"2027": True},
                },
                "ypp_item2": {
                    "age": {"2027": 17},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_living_with_or_supported_by_parent": {"2027": True},
                },
                "ypp_item3_18": {
                    "age": {"2027": 18},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_living_with_or_supported_by_parent": {"2027": True},
                },
                "yp_partnered": {
                    "age": {"2027": 17},
                    "has_partner": {"2027": True},
                    "receiving_youth_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 0.0
                    },
                },
                "ypp_partnered": {
                    "age": {"2027": 19},
                    "has_partner": {"2027": True},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 0.0
                    },
                },
            }
        }
    )
    yp = sim.calculate("youth_payment", 2027)
    ypp = sim.calculate("young_parent_payment", 2027)
    assert list(yp) == pytest.approx(
        [324.50 * 52.0, 0.0, 0.0, 316.97 * 52.0, 0.0], abs=0.02
    )
    assert list(ypp) == pytest.approx(
        [0.0, 300.86 * 52.0, 521.52 * 52.0, 0.0, 334.70 * 52.0], abs=0.02
    )
    # Pre-2026 returns 0.
    assert sim.calculate("youth_payment", 2025)[0] == 0.0
    assert sim.calculate("young_parent_payment", 2025)[1] == 0.0


def test_yp_ypp_subpart_4_income_test_cutouts_child_support_and_cl13_disregard():
    # Single (cls 11, 11A, 11B): threshold $284.70, cutout > $334.70, $1/$1 abatement.
    # - At exact cutout $334.70: reduction = $50 -> $324.50 - $50 = $274.50/wk.
    # - At $334.71 (above cutout): $0.
    # - Single YPP ($521.52) with $354.70 earnings + $20 cl 13 childcare disregard ->
    #   counted = $334.70 (at cutout, payable!) -> reduction = $50 -> $471.52/wk.
    # - Single YPP with $200 non-CS + $150 CS = $350 -> $65.30 over, $65 in whole
    #   dollars -> $521.52 - $65 = $456.52/wk.
    # Partnered (cls 12, 12A, 12B): threshold $284.70, cutout > $384.70, 50c/$1.
    # - Partnered YPP ($334.70) at exact cutout $384.70 -> red = 0.5 * $100 = $50 -> $284.70/wk.
    # - Partnered YPP at $384.71 -> $0.
    # - Partnered YPP with $284.70 non-CS + $350 CS -> $350 over the one $284.70 ->
    #   red = 0.5 * $350 = $175 -> $159.70/wk.
    sim = _sim(
        {
            "people": {
                "s_at_cut": {
                    "age": {"2027": 17},
                    "receiving_youth_payment": {"2027": True},
                    "employment_income": {"2027": 334.70 * 52.0},
                },
                "s_over_cut": {
                    "age": {"2027": 17},
                    "receiving_youth_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 334.71
                    },
                },
                "ypp_disregard": {
                    "age": {"2027": 18},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 354.70
                    },
                    "young_parent_payment_childcare_disregard_allowed": {"2027": 25.0},
                },
                "ypp_single_cs": {
                    "age": {"2027": 19},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 200.0
                    },
                    "youth_payment_weekly_child_support_payments": {"2027": 150.0},
                },
                "p_at_cut": {
                    "age": {"2027": 19},
                    "has_partner": {"2027": True},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 384.70
                    },
                },
                "p_over_cut": {
                    "age": {"2027": 19},
                    "has_partner": {"2027": True},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 384.71
                    },
                },
                "p_cs": {
                    "age": {"2027": 19},
                    "has_partner": {"2027": True},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 284.70
                    },
                    "youth_payment_weekly_child_support_payments": {"2027": 350.0},
                },
            }
        }
    )
    yp = sim.calculate("youth_payment", 2027)
    ypp = sim.calculate("young_parent_payment", 2027)
    assert yp[0] == pytest.approx(274.50 * 52.0, abs=0.02)
    assert yp[1] == 0.0
    assert ypp[2] == pytest.approx(471.52 * 52.0, abs=0.02)
    assert ypp[3] == pytest.approx(456.52 * 52.0, abs=0.02)
    assert ypp[4] == pytest.approx(284.70 * 52.0, abs=0.02)
    assert ypp[5] == 0.0
    assert ypp[6] == pytest.approx(159.70 * 52.0, abs=0.02)


def test_yp_ypp_linked_partner_cl6_exclusion_validation_and_nonfinite():
    # Linked partnered couple combining earnings ($200 + $150 = $350/wk -> $65.30 over,
    # $65 in whole dollars -> red = 0.5 * $65 = $32.50 -> $302.20/wk).
    # OB/UCB child excluded under cl 6 -> rated as childless ($324.50/wk).
    sim = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 19},
                    "has_partner": {"2027": True},
                    "receiving_young_parent_payment": {"2027": True},
                    "employment_income": {"2027": 200.0 * 52.0},
                },
                "p2": {
                    "age": {"2027": 20},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 150.0 * 52.0},
                },
                "child_ok": {"age": {"2027": 1}},
                "ypp_ob_only": {
                    "age": {"2027": 18},
                    "receiving_young_parent_payment": {"2027": True},
                },
                "child_ob": {
                    "age": {"2027": 1},
                    "wff_care_payment_child": {"2027": True},
                },
                "neg_inf": {
                    "age": {"2027": 17},
                    "receiving_youth_payment": {"2027": True},
                    "employment_income": {"2027": -np.inf},
                },
            },
            "benefit_units": {
                "b1": {"adults": ["p1", "p2"], "children": ["child_ok"]},
                "b2": {"adults": ["ypp_ob_only"], "children": ["child_ob"]},
                "b3": {"adults": ["neg_inf"]},
            },
            "households": {
                "h1": {"members": ["p1", "p2", "child_ok"]},
                "h2": {"members": ["ypp_ob_only", "child_ob"]},
                "h3": {"members": ["neg_inf"]},
            },
        }
    )
    assert sim.calculate("young_parent_payment", 2027)[0] == pytest.approx(
        302.20 * 52.0, abs=0.02
    )
    assert sim.calculate("young_parent_payment", 2027)[3] == pytest.approx(
        324.50 * 52.0, abs=0.02
    )
    assert sim.calculate("youth_payment", 2027)[5] == 0.0

    # Unlinked partnered recipient without explicit income raises ValueError.
    sim_unlinked = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 17},
                    "has_partner": {"2027": True},
                    "receiving_youth_payment": {"2027": True},
                }
            }
        }
    )
    with pytest.raises(
        ValueError, match="youth_payment_weekly_income_excluding_child_support"
    ):
        sim_unlinked.calculate("youth_payment", 2027)


YP = "receiving_youth_payment"
YPP = "receiving_young_parent_payment"
WEEKS = "youth_payment_weeks_payable"
INCOME = "youth_payment_weekly_income_excluding_child_support"
CHILD_SUPPORT = "youth_payment_weekly_child_support_payments"
CHILDCARE = "young_parent_payment_childcare_disregard_allowed"
AMOUNTS = ("youth_payment", "young_parent_payment")
MARKED = "is_financially_independent"


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _family(*adults, children=(), **inputs):
    return {"adults": adults, "children": children, "inputs": inputs}


def _simulate(system, families, period=2027, units=True):
    """Simulate named families, each one benefit unit, household and family.

    ``units=False`` leaves the benefit units out, so that everybody is an adult
    of Core's default unit.
    """
    situation = {"people": {}, "benefit_units": {}, "households": {}, "families": {}}
    for name, family in families.items():
        ids = {}
        for role in ("adults", "children"):
            ids[role] = [f"{name} {role} {i}" for i in range(len(family[role]))]
            for person, values in zip(ids[role], family[role]):
                situation["people"][person] = {
                    k: v if isinstance(v, dict) else {str(period): v}
                    for k, v in values.items()
                }
        situation["benefit_units"][name] = dict(ids)
        situation["households"][name] = {"members": ids["adults"] + ids["children"]}
        situation["families"][name] = {
            "parents": ids["adults"],
            "children": ids["children"],
            **{k: {str(period): v} for k, v in family["inputs"].items()},
        }
    if not units:
        del situation["benefit_units"]
    return Simulation(tax_benefit_system=system, situation=situation)


def _by_family(simulation, families, name, period=2027):
    """Each family's list of the adults' values, or its own value."""
    values = simulation.calculate(name, period)
    if simulation.tax_benefit_system.variables[name].entity.key == "family":
        return dict(zip(families, map(float, values)))
    out, start = {}, 0
    for family, contents in families.items():
        adults = len(contents["adults"])
        out[family] = [float(v) for v in values[start : start + adults]]
        start += adults + len(contents["children"])
    return out


def _paid(system, families, period=2027):
    """Each adult's Youth Payment and Young Parent Payment together."""
    simulation = _simulate(system, families, period)
    yp, ypp = (_by_family(simulation, families, n, period) for n in AMOUNTS)
    return {f: [a + b for a, b in zip(yp[f], ypp[f])] for f in families}


def _check(system, cases):
    """Compare each family's payments with the expected amounts, to 2 cents."""
    got = _paid(system, {name: family for name, (family, _) in cases.items()})
    for name, (_, expected) in cases.items():
        assert got[name] == pytest.approx(expected, abs=0.02), name


def test_ages_and_weeks(system):
    # Sections 54 and 61 can carry a payment on after the 18th or 20th birthday.
    def one(age, flag, **values):
        return _family({"age": age, flag: True, **values})

    _check(
        system,
        {
            "17, full year": (one(17, YP), [16_874.00]),
            "18 in June, stays at school": (one(18, YP, **{WEEKS: 52}), [16_874.00]),
            "19, school ends in December": (one(19, YP, **{WEEKS: 52}), [16_874.00]),
            "stopped on the birthday": (one(18, YP, **{WEEKS: 26}), [8_437.00]),
            "17, granted in the year": (one(17, YP, **{WEEKS: 10}), [3_245.00]),
            "a part of a week": (one(17, YP, **{WEEKS: 10.5}), [3_407.25]),
            "no weeks": (one(18, YP, **{WEEKS: 0}), [0.0]),
            "20, in a course": (one(20, YPP, **{WEEKS: 52}), [27_119.04]),
            "19, full year": (one(19, YPP), [27_119.04]),
            "15": (one(15, YP), [0.0]),
            "15 with weeks": (one(15, YP, **{WEEKS: 52}), [0.0]),
            "no grant": (_family({"age": 18, WEEKS: 53}), [0.0]),
            "no grant, below 0": (_family({"age": 18, WEEKS: -2}), [0.0]),
            "no grant, not finite": (_family({"age": 18, WEEKS: np.inf}), [0.0]),
        },
    )


@pytest.mark.parametrize(
    "flag, age, payment",
    [(YP, 18, "youth_payment"), (YPP, 20, "young_parent_payment")],
)
def test_above_the_highest_age_the_weeks_are_needed(system, flag, age, payment):
    simulation = _simulate(system, {"a": _family({"age": age, flag: True})})
    with pytest.raises(ValueError, match=f"{payment} .*{WEEKS}"):
        simulation.calculate(payment, 2027)


@pytest.mark.parametrize("flag, payment", [(YP, AMOUNTS[0]), (YPP, AMOUNTS[1])])
@pytest.mark.parametrize("weeks", [-2, -0.5, 52.5, 53, np.inf, -np.inf])
def test_weeks_outside_the_year_raise(system, flag, payment, weeks):
    families = {"a": _family({"age": 17, flag: True, WEEKS: weeks})}
    with pytest.raises(ValueError, match=f"{WEEKS} must be from 0 to 52"):
        _simulate(system, families).calculate(payment, 2027)


# (grant, weekly income without child support, child support, weekly payment).
# The first four are MSD's published examples at 1 April 2026.
SINGLE = [
    (YPP, 290.00, 0, 516.52),
    (YPP, 300.00, 100, 406.52),
    (YP, 292.00, 0, 317.50),
    (YP, 270.00, 100, 239.50),
    (YP, 0.00, 600, 9.50),
    (YP, 284.71, 0, 324.50),
    (YP, 285.69, 0, 324.50),
    (YP, 285.70, 0, 323.50),
    (YP, 334.69, 0, 275.50),
    (YP, 334.70, 0, 274.50),
    (YP, 334.71, 0, 0.00),
]


def test_single_income_test_counts_whole_dollars_from_any_source(system):
    cases = {}
    sources = ("employment_income", "self_employment_income", "investment_income")
    for flag, income, support, weekly in SINGLE:
        person = {"age": 17, flag: True, CHILD_SUPPORT: support}
        expected = [weekly * 52]
        case = f"{flag} {income} {support}"
        cases[f"{case} entered"] = (_family({**person, INCOME: income}), expected)
        cents = round(income * 5_200)
        for n in (1, 2, 3):
            parts = [cents // n] * (n - 1)
            parts.append(cents - sum(parts))
            yearly = {k: v / 100 for k, v in zip(sources, parts)}
            cases[f"{case} from {n}"] = (_family({**person, **yearly}), expected)
    _check(system, cases)


def test_childcare_comes_off_the_young_persons_own_earnings_only(system):
    def parent(childcare, **yearly):
        return _family({"age": 19, YPP: True, CHILDCARE: childcare, **yearly})

    _check(
        system,
        {
            "interest only": (parent(20, investment_income=15_600), [26_339.04]),
            "wages of $10": (
                parent(20, employment_income=520, investment_income=15_600),
                [26_339.04],
            ),
            "own wages, up to $20": (
                parent(25, employment_income=18_444.40),
                [24_519.04],
            ),
            "own business": (parent(25, self_employment_income=18_444.40), [24_519.04]),
            "a loss isn't earnings": (
                parent(20, self_employment_income=-5_200, investment_income=15_600),
                [26_339.04],
            ),
            "a loss comes off nothing": (
                parent(0, self_employment_income=-5_200, investment_income=15_600),
                [26_339.04],
            ),
            "a weekly income as entered": (parent(20, **{INCOME: 300}), [27_119.04]),
        },
    )


CHILD = {"age": 1}


def test_parental_leave_is_income_and_not_the_young_persons_earnings(system):
    # Schedule 3 clause 6(e). 26 weeks at $600 are $300 a week over the year.
    leave = {
        "paid_parental_leave_eligible": True,
        "paid_parental_leave_ordinary_weekly_pay": 600,
        "paid_parental_leave_weeks_taken": 26,
    }
    mother = {"age": 19, YPP: True}
    _check(
        system,
        {
            "her leave": (_family({**mother, **leave}), [26_339.04]),
            "her leave and childcare": (
                _family({**mother, **leave, CHILDCARE: 20}),
                [26_339.04],
            ),
            "her leave and wages of $35": (
                _family({**mother, **leave, "employment_income": 1_820}),
                [0.0],
            ),
            "a partner's leave": (
                _family(
                    {**mother, "has_partner": True},
                    {"age": 20, **leave},
                    children=[CHILD],
                ),
                [17_014.40, 0.0],
            ),
        },
    )
    entered = _family({**mother, "paid_parental_leave": 15_600})
    assert _paid(system, {"a": entered})["a"] == pytest.approx([26_339.04], abs=0.02)


@pytest.mark.parametrize("flag, weekly", [(YP, 324.50), (YPP, 521.52)])
def test_a_period_from_1_april(system, flag, weekly):
    families = {"a": _family({"age": 17, flag: True})}
    paid = _paid(system, families, "year:2026-04")
    assert paid["a"] == pytest.approx([weekly * 52], abs=0.02)


def test_couples(system):
    def her(**values):
        return {"age": 19, "has_partner": True, YPP: True, **values}

    def couple(first, second):
        return _family(first, second, children=[CHILD])

    alone = {"age": 19, YPP: True}
    at_limit = {INCOME: 284.70}
    _check(
        system,
        {
            # MSD's examples 2 and 5 for the Young Parent Payment.
            "wages of 125 and 200": (
                couple(her(employment_income=6_500), her(employment_income=10_400)),
                [16_364.40] * 2,
            ),
            "child support on one": (
                couple(her(**{CHILD_SUPPORT: 400}), her()),
                [14_414.40] * 2,
            ),
            "child support on both": (
                couple(her(**{CHILD_SUPPORT: 250}), her(**{CHILD_SUPPORT: 150})),
                [14_414.40] * 2,
            ),
            "at the limit with child support": (
                couple(her(**at_limit, **{CHILD_SUPPORT: 350}), her(**at_limit)),
                [8_304.40] * 2,
            ),
            "at the limit, 125 of child support each": (
                couple(
                    her(**at_limit, **{CHILD_SUPPORT: 125}),
                    her(**at_limit, **{CHILD_SUPPORT: 125}),
                ),
                [10_904.40] * 2,
            ),
            "has_partner on the second": (couple(alone, her()), [17_404.40] * 2),
            "has_partner on the second, who earns 350": (
                couple(alone, her(employment_income=18_200)),
                [15_714.40] * 2,
            ),
            "one grant, has_partner on the other": (
                couple(
                    alone,
                    {"age": 20, "has_partner": True, "employment_income": 18_200},
                ),
                [15_714.40, 0.0],
            ),
            "childcare against a partner's pay": (
                couple(
                    her(**{CHILDCARE: 20}),
                    {"age": 20, "has_partner": True, "employment_income": 15_600},
                ),
                [17_014.40, 0.0],
            ),
            **{
                f"YP couple at {income}, {how}": (
                    _family(
                        {"age": 17, "has_partner": True, YP: True, **first},
                        {"age": 18, **second},
                    ),
                    [expected, 0.0],
                )
                for income, expected in (
                    (384.69, 13_908.44),
                    (384.70, 13_882.44),
                    (384.71, 0.0),
                )
                for how, first, second in (
                    ("entered", {INCOME: income}, {}),
                    ("yearly", {}, {"employment_income": round(income * 52, 2)}),
                )
            },
        },
    )


def test_which_children_count(system):
    teen = {"age": 17, YP: True}
    paid_for = {"age": 1, "wff_care_payment_child": True}
    _check(
        system,
        {
            "YP, foster child": (_family(teen, children=[paid_for]), [16_874.00]),
            "YP, own child": (_family(teen, children=[CHILD]), [0.0]),
            "YP, child by flag": (
                _family({**teen, "youth_payment_has_dependent_child": True}),
                [0.0],
            ),
            "YPP, foster child only": (
                _family({"age": 18, YPP: True}, children=[paid_for]),
                [16_874.00],
            ),
        },
    )


def test_a_child_with_an_orphans_or_unsupported_childs_benefit(system):
    # Schedule 4 Part 6 clause 6 goes by whether the benefit is being paid.
    mother, teen = {"age": 18, YPP: True}, {"age": 17, YP: True}
    orphan = {"age": 1, "receiving_orphans_benefit": True}
    unsupported = {"age": 1, "receiving_unsupported_childs_benefit": True}
    partner = {"age": 20, "has_partner": True}
    _check(
        system,
        {
            "YPP, orphan": (_family(mother, children=[orphan]), [16_874.00]),
            "YPP, unsupported": (_family(mother, children=[unsupported]), [16_874.00]),
            "YPP, orphan and own child": (
                _family(mother, children=[orphan, CHILD]),
                [27_119.04],
            ),
            "YPP, the child's income ends the benefit": (
                _family(mother, children=[{**orphan, "investment_income": 30_000}]),
                [27_119.04],
            ),
            "YP, orphan with a partner of 20": (
                _family(teen, partner, children=[orphan]),
                [16_482.44, 0.0],
            ),
            # The model pays an Orphan's Benefit only to a carer of 18 or over.
            "YP, orphan without another adult": (
                _family(teen, children=[orphan]),
                [0.0],
            ),
        },
    )


def test_last_years_orphans_benefit_does_not_change_this_years_rate(system):
    mother = {"age": {"2027": 17, "2028": 18}, YPP: {"2028": True}}
    child = {
        "age": {"2027": 1, "2028": 2},
        "receiving_orphans_benefit": {"2027": True},
    }
    families = {"a": _family(mother, {"age": 40}, children=[child])}
    assert _paid(system, families, 2028)["a"][0] == pytest.approx(27_119.04, abs=0.02)


def _results(system, families, names, period=2027):
    simulation = _simulate(system, families, period)
    return {
        n: _by_family(simulation, families, n, period)[next(iter(families))]
        for n in names
    }


def _assert_results(system, family, expected, period=2027):
    got = _results(system, {"a": family}, expected, period)
    for name, value in expected.items():
        assert got[name] == pytest.approx(value, abs=0.02), name


def _assert_run(system, cases, period=2027, units=True):
    """Compare every case's family with its expected results, all in one run."""
    families = {name: family for name, (family, _) in cases.items()}
    simulation = _simulate(system, families, period, units)
    for variable in {v: None for _, expected in cases.values() for v in expected}:
        got = _by_family(simulation, families, variable, period)
        for name, (_, expected) in cases.items():
            if variable in expected:
                assert got[name] == pytest.approx(expected[variable], abs=0.02), (
                    name,
                    variable,
                )


# The model adds up 22 weekly winter instalments, each rounded up to the cent:
# $31.82 with a child or partner and $20.46 for a single person without a child.
MOTHER = {
    "age": 18,
    YPP: True,
    "employment_income": 14_000,
    "work_hours_per_week": 20,
}


def test_a_working_mothers_tax_and_credits(system):
    _assert_results(
        system,
        _family(MOTHER, children=[{"age": 2}]),
        {
            "young_parent_payment": [27_119.04],
            "young_parent_payment_tax": [4_428.89],
            "taxable_income": [45_547.93],
            "family_scheme_income": [45_547.93],
            "income_tax": [6_878.89],
            "in_work_tax_credit": 0.0,
            "minimum_family_tax_credit": 0.0,
            "family_tax_credit": 7_743.08,
            "winter_energy_payment": [700.04],
        },
    )


def test_a_working_youth_payment_recipients_tax_and_credits(system):
    _assert_results(
        system,
        _family({"age": 17, YP: True, "employment_income": 14_000}),
        {
            "youth_payment": [16_874.00],
            "youth_payment_tax": [2_255.70],
            "taxable_income": [33_129.70],
            "family_scheme_income": [33_129.70],
            "income_tax": [4_705.70],
            "independent_earner_tax_credit": [0.0],
            "winter_energy_payment": [450.12],
        },
    )


def test_a_young_parent_payment_stops_the_independent_earner_credit(system):
    # The child isn't linked, so no Working for Families credit stops it.
    _assert_results(
        system,
        _family(MOTHER),
        {
            "taxable_income": [45_547.93],
            "family_tax_credit": 0.0,
            "independent_earner_tax_credit": [0.0],
        },
    )


@pytest.mark.parametrize("first", ["mother", "father"])
def test_either_partners_payment_stops_the_work_credits(system, first):
    mother = {"age": 19, "has_partner": True, YPP: True}
    father = {
        "age": 22,
        "has_partner": True,
        "employment_income": 19_000,
        "work_hours_per_week": 40,
    }
    adults = [mother, father] if first == "mother" else [father, mother]
    paid = [15_324.40, 0.0] if first == "mother" else [0.0, 15_324.40]
    family = _family(*adults, children=[{"age": 2}])
    _assert_results(
        system,
        family,
        {
            "young_parent_payment": paid,
            "in_work_tax_credit": 0.0,
            "minimum_family_tax_credit": 0.0,
            "family_tax_credit": 7_921.0,
        },
    )
    winter = _results(system, {"a": family}, ["winter_energy_payment"])
    assert sum(winter["winter_energy_payment"]) == pytest.approx(700.04, abs=0.01)


def test_a_youth_payment_stops_the_work_credits(system):
    # A Youth Payment recipient's partner has the child.
    family = _family(
        {"age": 17, "has_partner": True, "youth_payment": 5_000},
        {
            "age": 19,
            "has_partner": True,
            "employment_income": 19_000,
            "work_hours_per_week": 40,
        },
        children=[{"age": 2}],
    )
    expected = {"in_work_tax_credit": 0.0, "minimum_family_tax_credit": 0.0}
    _assert_results(system, family, expected)


def test_part_of_a_year_with_in_work_dates(system):
    _assert_results(
        system,
        _family(
            {**MOTHER, WEEKS: 26},
            children=[{"age": 2}],
            in_work_tax_credit_first_day="2026-10-01",
        ),
        {
            "young_parent_payment": [13_559.52],
            "young_parent_payment_tax": [1_590.78],
            "in_work_tax_credit": 3_835.0,
            "minimum_family_tax_credit": 0.0,
        },
    )


def test_an_earlier_period_reads_an_entered_amount_and_not_a_grant(system):
    worker = {"employment_income": 5_000, "work_hours_per_week": 20}
    for amount, flag, age in zip(AMOUNTS, (YP, YPP), (18, 20)):
        parent = {"age": age, **worker}
        entered = {**parent, amount: 10_000}
        _assert_results(
            system,
            _family(entered, children=[{"age": 2}]),
            {
                f"{amount}_tax": [1_173.18],
                "taxable_income": [16_173.18],
                "family_scheme_income": [16_173.18],
                "in_work_tax_credit": 0.0,
                "minimum_family_tax_credit": 0.0,
                "winter_energy_payment": [700.04],
            },
            2025,
        )
        names = (*AMOUNTS, f"{amount}_tax", "taxable_income", "in_work_tax_credit")
        granted, neither = (
            _results(system, {"a": _family(p, children=[{"age": 2}])}, names, 2025)
            for p in ({**parent, flag: True}, parent)
        )
        assert granted == neither
        assert granted["in_work_tax_credit"] > 0


@pytest.mark.parametrize(
    "year, income, payment, rate",
    [(2025, 0, 0, 450), (2027, 0, 27_119.04, 700), (2027, 52 * 335, 0, 700)],
)
def test_the_winter_rate_of_a_young_parent_on_another_benefit(
    system, year, income, payment, rate
):
    # Part 8, with 22 x ceil_cent(rate / 22). A grant counts from April 2026, and
    # then also when income takes the whole payment.
    young = {"age": 19, YPP: True, "employment_income": income}
    young["winter_energy_payment_receiving_other_qualifying_benefit"] = True
    expected = {
        "young_parent_payment": [payment],
        "winter_energy_payment_rate": [rate],
        "winter_energy_payment": [{450: 450.12, 700: 700.04}[rate]],
    }
    _assert_results(system, _family(young), expected, year)


def test_a_grant_and_weeks_hold_for_their_own_year_only(system):
    families = {
        "grant": _family({"age": {"2027": 17, "2028": 17}, YP: True}),
        "weeks": _family(
            {
                "age": {"2027": 16, "2028": 17},
                YP: {"2027": True, "2028": True},
                WEEKS: 10,
            }
        ),
    }
    simulation = _simulate(system, families)
    assert list(simulation.calculate("youth_payment", 2027)) == pytest.approx(
        [16_874.00, 3_245.00], abs=0.02
    )
    assert list(simulation.calculate("youth_payment", 2028)) == pytest.approx(
        [0.0, 16_874.00], abs=0.02
    )


def test_other_families_and_the_order_of_members_change_nothing(system):
    names = (
        *AMOUNTS,
        "taxable_income",
        "winter_energy_payment_rate",
        "in_work_tax_credit",
        "family_tax_credit",
    )
    her = {**MOTHER, "has_partner": True}
    him = {"age": 21, "employment_income": 4_000, CHILD_SUPPORT: 40}
    bystander = _family({"age": 30, "employment_income": 30_000}, children=[CHILD])
    families = {
        "a": _family(her, him, children=[CHILD]),
        "b": _family(him, her, children=[CHILD]),
        "c": bystander,
    }
    simulation = _simulate(system, families)
    alone = _simulate(system, {"c": bystander})
    # 18,000 / 52 + 40 = 386.15 a week: 101 whole dollars over, so 334.70 - 50.50.
    paid = _by_family(simulation, families, "young_parent_payment")
    assert paid["a"] == pytest.approx([14_778.40, 0.0], abs=0.02)
    for name in names:
        values = _by_family(simulation, families, name)
        a, b = values["a"], values["b"]
        assert a == (b[::-1] if isinstance(b, list) else b), name
        assert values["c"] == _by_family(alone, {"c": bystander}, name)["c"], name


def test_the_payments_are_salary_or_wages_for_a_student_loan(system):
    # Income Tax Act 2007 section RD 5(6)(b) counts a main benefit. With tax,
    # $16,874.00 is $19,129.70 and $27,119.04 is $31,547.93.
    worker = {"self_employment_income": 10_000, "has_student_loan": True}
    for person, expected in (
        # Below the threshold: 12% x (19,129.70 + 10,000 - 24,128).
        ({"age": 17, YP: True}, 600.20),
        # Above it: 12% of the 10,000.
        ({"age": 19, YPP: True}, 1_200.00),
        ({"age": 19}, 0.0),
    ):
        family = _family({**person, **worker})
        _assert_results(system, family, {"student_loan_repayment": [expected]})


CARER = {
    "age": 30,
    "has_partner": True,
    "receiving_supported_living_payment": True,
    "supported_living_payment_category": "CARING",
}
YOUNG_PARTNER = {"age": 17, "has_partner": True}


def _assert_couples(system, cases, name, period=2027):
    """Check each couple in both orders of the two adults."""
    families, expected = {}, {}
    for case, (couple, children, amounts) in cases.items():
        for order in (1, -1):
            key = f"{case} {order}"
            families[key] = _family(*couple[::order], children=children)
            expected[key] = amounts[::order]
    got = _by_family(_simulate(system, families, period), families, name, period)
    for key, amounts in expected.items():
        assert got[key] == pytest.approx(amounts, abs=0.02), key


def test_a_carers_partner_with_a_payment_has_a_main_benefit(system):
    # Schedule 4 Part 3 clause 1(d) with Income Test 2, instead of clause 1(h).
    # $13,000 a year is $250 a week, which takes off 15% of 90 = 13.50.
    working = {**CARER, "employment_income": 13_000}
    _assert_couples(
        system,
        {
            "378.47 and not 392.94": (
                (CARER, {"age": 19, "has_partner": True, YPP: True}),
                [CHILD],
                [19_680.44, 0.0],
            ),
            "360.72 - 13.50": (
                (working, {**YOUNG_PARTNER, YP: True}),
                [],
                [18_055.44, 0.0],
            ),
            "no grant": ((working, YOUNG_PARTNER), [], [18_757.44, 0.0]),
            "a grant for 0 weeks": (
                (working, {**YOUNG_PARTNER, YP: True, WEEKS: 0}),
                [],
                [18_757.44, 0.0],
            ),
            # The grant decides, and not its weeks or the couple's income test.
            "a grant for 10 weeks": (
                (working, {**YOUNG_PARTNER, YP: True, WEEKS: 10}),
                [],
                [18_055.44, 0.0],
            ),
            # 20,800 / 52 = 400 is over 384.70, so the Youth Payment is $0. Test 2
            # takes 13.50 + 35% of 150 = 66 off 360.72. 52 x 294.72.
            "a grant that income reduces to $0": (
                (working, {**YOUNG_PARTNER, YP: True, "employment_income": 7_800}),
                [],
                [15_325.44, 0.0],
            ),
            # Section 49(c): no Youth Payment with a child, so clause 1(h).
            "a grant that the child rules out": (
                (working, {**YOUNG_PARTNER, YP: True}),
                [CHILD],
                [20_432.88, 0.0],
            ),
        },
        "supported_living_payment",
    )


@pytest.mark.parametrize("amount", AMOUNTS)
def test_an_entered_payment_is_a_partners_main_benefit(system, amount):
    couple = ({**CARER, "employment_income": 13_000}, {**YOUNG_PARTNER, amount: 5_000})
    _assert_couples(
        system, {"a": (couple, [], [18_055.44, 0.0])}, "supported_living_payment"
    )


JOBSEEKER = {"age": 25, "has_partner": True, "receiving_jobseeker_support": True}


def test_jobseeker_support_beside_a_partners_payment(system):
    young = {**YOUNG_PARTNER, YP: True}
    full_time = {
        **JOBSEEKER,
        "work_hours_per_week": 30,
        "self_employment_income": 10_000,
    }
    cases = {
        # The partner has a main benefit, so can't take over the grant that
        # full-time work ends (section 18).
        "full-time work": ((full_time, young), [], [0.0, 0.0]),
        # Schedule 4 Part 1 clause 1(g), wholly to the recipient.
        "both grants": ((JOBSEEKER, young), [], [16_482.44, 0.0]),
        # Without the payment: clause 1(j), $633.94, half each.
        "one grant": ((JOBSEEKER, YOUNG_PARTNER), [], [16_482.44, 16_482.44]),
    }
    _assert_couples(system, cases, "jobseeker_support")


def test_an_earlier_grant_leaves_a_partners_jobseeker_support(system):
    names = ["jobseeker_support"]
    granted, neither = (
        _results(system, {"a": _family(JOBSEEKER, young)}, names, 2025)
        for young in ({**YOUNG_PARTNER, YP: True}, YOUNG_PARTNER)
    )
    assert granted == neither
    assert granted["jobseeker_support"][1] > 0


def _renting(person, rent=200):
    return {
        **person,
        "accommodation_supplement_area": 1,
        "accommodation_supplement_weekly_costs": rent,
        "accommodation_supplement_cash_assets": 0,
    }


def test_the_accommodation_supplements_base_rate(system):
    # Regulation 17. The supplement is 70% of the rent over 25% of the base
    # rate, rounded up to a dollar, times 52. The Family Tax Credit adds
    # 7,921 / 52 = 152.33 to the base rate of a parent.
    young, couple = {**YOUNG_PARTNER, YP: True}, {"age": 18, "has_partner": True}
    young_mother = {"age": 19, YPP: True}
    at_home = "youth_payment_living_with_or_supported_by_parent"
    cases = {
        # Her: 316.97 and nothing for him, so 84.53. Him: 633.94, so 29.06.
        "one payment": (
            _family(_renting(young), _renting(couple)),
            [4_420, 1_560],
        ),
        # 2 x 316.97 = 633.94.
        "two payments": (_family(_renting(young), _renting(young)), [1_560, 1_560]),
        # 372.55, the Jobseeker Support rate at age 25: 46.80.
        "single": (_family(_renting({"age": 17, YP: True}, 160)), [2_444]),
        # The same, because a community spouse counts as single.
        "a partner in care": (
            _family(
                _renting(
                    {
                        **young,
                        INCOME: 0,
                        "accommodation_supplement_is_community_spouse": True,
                    },
                    160,
                )
            ),
            [2_444],
        ),
        # 300.86 + 152.33: 60.69.
        "a parent at home": (
            _family(
                _renting({"age": 17, YPP: True, at_home: True}), children=[{"age": 2}]
            ),
            [3_172],
        ),
        # 521.52 + 152.33: 22.08.
        "a parent": (_family(_renting(young_mother), children=[{"age": 2}]), [1_196]),
        # 378.47 + 334.70 + 152.33 for each: 58.54.
        "a carer and a young parent": (
            _family(
                _renting(CARER, 300),
                _renting({**young_mother, "has_partner": True}, 300),
                children=[{"age": 2}],
            ),
            [3_068, 3_068],
        ),
    }
    families = {name: family for name, (family, _) in cases.items()}
    got = _by_family(_simulate(system, families), families, "accommodation_supplement")
    assert got == {name: pytest.approx(amounts) for name, (_, amounts) in cases.items()}
    entered = _family(_renting({**YOUNG_PARTNER, "youth_payment": 5_000}), couple)
    _assert_results(system, entered, {"accommodation_supplement": [4_420, 0]})


def test_an_earlier_entered_payment_needs_an_assessed_base_rate(system):
    person = _renting({"age": 17, "youth_payment": 10_000}, 160)
    assessed = {**person, "accommodation_supplement_assessed_weekly_base_rate": 300}
    # 70% x (160 - 75) = 59.50, so $60 a week.
    for inputs, expected in ((person, 0), (assessed, 3_120)):
        family = _family(inputs)
        _assert_results(system, family, {"accommodation_supplement": [expected]}, 2025)


def test_a_partners_grant_selects_clause_1g_for_the_supplement(system):
    # Clause 1(j) is twice clause 1(g), and so is its reduction, so today's
    # rates give the same supplement either way.
    families = {
        "a": _family({**YOUNG_PARTNER, YP: True}, {"age": 18, "has_partner": True})
    }
    simulation = _simulate(system, families)
    partner_main, _ = partner_jobseeker_awards(
        simulation.populations["person"], core_period("2027"), system.parameters
    )
    assert list(partner_main) == [False, True]


@pytest.mark.parametrize("grant, weekly", [(YP, 324.50), (YPP, 521.52)])
@pytest.mark.parametrize(
    "independence",
    [{}, {"is_financially_independent": True}, {"is_financially_independent": False}],
)
def test_teenager_on_a_main_benefit_is_independent(system, grant, weekly, independence):
    parent = _renting({"age": 45, "receiving_supported_living_payment": True})
    teen = {"age": 17, grant: True, **independence}
    sim = _simulate(system, {"a": _family(parent, children=[teen])})
    # Schedule 4 Parts 3, 8 and 7, in that order. No dependent child.
    # 52 x 424.60 = 22,079.20. 22 x ceil_cent(450 / 22) = 450.12.
    # 52 x ceil(70% x (200 - 424.60 / 4)) = 52 x 66 = 3,432.
    assert sim.calculate("supported_living_payment", 2027)[0] == pytest.approx(
        22_079.20
    )
    assert sim.calculate("winter_energy_payment", 2027)[0] == pytest.approx(450.12)
    assert sim.calculate("accommodation_supplement", 2027)[0] == 3_432
    # Part 6 clauses 1 and 3. 52 x 324.50 = 16,874 or 52 x 521.52 = 27,119.04.
    assert sim.calculate(grant.removeprefix("receiving_"), 2027)[1] == pytest.approx(
        weekly * 52
    )


@pytest.mark.parametrize("age, expected", [(15, 1_196), (16, 3_900), (17, 3_900)])
def test_supplement_honours_independence_at_16_and_17_only(system, age, expected):
    # Schedule 2 "child" (a), without a youth grant or a benefit.
    # Regulation 17(2)(f), a child: 521.52 + 7,921 / 52 = 673.85 a week.
    # 52 x ceil(.70 x (200 - 673.85 / 4) = 22.08) = 52 x 23 = 1,196.
    # Regulation 17(2)(g), none: 52 x ceil(.70 x (200 - 372.55 / 4) = 74.80)
    # = 52 x 75 = 3,900.
    family = _family(_renting({"age": 45}), children=[{"age": age, MARKED: True}])
    _assert_results(system, family, {"accommodation_supplement": [expected]})


# Schedule 4 Part 3 clause 1(c) and (b), Part 8 clause 1 and Part 7 clause 1 for a
# single parent who rents at $200 a week.
# With a child: 52 x 581.96. 22 x 31.82. 52 x ceil(.70 x (200 - (581.96
# + 7,921 / 52) / 4) = 11.50) = 52 x 12.
WITH_CHILD = {
    "supported_living_payment": [30_261.92],
    "winter_energy_payment": [700.04],
    "accommodation_supplement": [624],
}
# Without: 52 x 424.60. 22 x 20.46. 52 x ceil(.70 x (200 - 424.60 / 4) = 65.70)
# = 52 x 66.
WITHOUT_CHILD = {
    "supported_living_payment": [22_079.20],
    "winter_energy_payment": [450.12],
    "accommodation_supplement": [3_432],
}
SLP_PARENT = {"age": 45, "receiving_supported_living_payment": True}


@pytest.mark.parametrize(
    "teen, expected",
    [
        # 17 on all 365 days, so more than 182.5 are needed: 70, 182, 183, 189.
        ({"age": 17, YP: True, WEEKS: 10}, WITH_CHILD),
        ({"age": 17, YP: True, WEEKS: 26}, WITH_CHILD),
        ({"age": 17, YP: True, WEEKS: 183 / 7}, WITHOUT_CHILD),
        ({"age": 17, YP: True, WEEKS: 27}, WITHOUT_CHILD),
        ({"age": 17, YPP: True, WEEKS: 26}, WITH_CHILD),
        ({"age": 17, YPP: True, WEEKS: 27}, WITHOUT_CHILD),
        # 10 x 324.50 and 27 x 324.50, entered.
        ({"age": 17, "youth_payment": 3_245, WEEKS: 10}, WITH_CHILD),
        ({"age": 17, "youth_payment": 8_761.50, WEEKS: 27}, WITHOUT_CHILD),
        # 16 from 1 October, so on 182 days. 13 weeks are 91, just half.
        ({"age": 16, YP: True, WEEKS: 13}, WITH_CHILD),
        ({"age": 16, YP: True, WEEKS: 14}, WITHOUT_CHILD),
        # Part 6 clause 11: 17,500 / 52 = 336.54 is over 334.70, so the
        # payment is $0. 17,404.40 / 52 = 334.70 leaves 324.50 - 50.
        ({"age": 17, YP: True, "employment_income": 17_500}, WITH_CHILD),
        ({"age": 17, YP: True, "employment_income": 17_404.40}, WITHOUT_CHILD),
        # An entered $0 replaces the grant.
        ({"age": 17, YP: True, "youth_payment": 0}, WITH_CHILD),
        ({"age": 17, YPP: True, "young_parent_payment": 0}, WITH_CHILD),
        # Schedule 2 "child" (a)(i): independence matters at 16 and 17 only.
        ({"age": 15, MARKED: True}, WITH_CHILD),
        ({"age": 16, MARKED: True}, WITHOUT_CHILD),
        ({"age": 17, MARKED: True}, WITHOUT_CHILD),
    ],
)
def test_when_a_teenager_is_no_longer_their_parents_child(system, teen, expected):
    _assert_results(system, _family(_renting(SLP_PARENT), children=[teen]), expected)


@pytest.mark.parametrize("weeks, expected", [(26, 30_261.92), (27, 22_079.20)])
def test_a_teenagers_weeks_in_a_period_from_1_april(system, weeks, expected):
    # The same 365 days: 182 aren't more than half, and 189 are.
    family = _family(SLP_PARENT, children=[{"age": 17, YP: True, WEEKS: weeks}])
    expected = {"supported_living_payment": [expected]}
    _assert_results(system, family, expected, "year:2026-04")


def _born(day):
    return {"child_birth_date": {"ETERNITY": day}}


def _last_day(day):
    return {"wff_child_last_day": {"ETERNITY": day}}


# Family Tax Credit, 7,921 x days / 365. In-Work Tax Credit, 147.50 x whole weeks.
# Minimum Family Tax Credit, (36,604 - 14,000 x .895) = 24,074 x whole weeks / 52.
ALL_YEAR = (7_921, 7_670, 24_074)
NO_DAYS = (0, 0, 0)
# 1 April to 30 September: 183 days and 26 weeks.
TO_SEPTEMBER = (3_971.35, 3_835, 12_037)
# 1 April to 14 June: 75 days and 10 weeks.
TO_14_JUNE = (1_627.60, 1_475, 4_629.62)


@pytest.mark.parametrize(
    "teen, expected",
    [
        ({"age": 17, YP: True, WEEKS: 26}, ALL_YEAR),
        ({"age": 17, YP: True, WEEKS: 27}, NO_DAYS),
        ({"age": 17, YP: True, "employment_income": 17_500}, ALL_YEAR),
        ({"age": 17, YP: True, "youth_payment": 0}, ALL_YEAR),
        ({"age": 15, MARKED: True}, ALL_YEAR),
        # A child of 16 counts until the 16th birthday, 1 October.
        ({"age": 16, MARKED: True}, TO_SEPTEMBER),
        ({"age": 16, YP: True, WEEKS: 26}, TO_SEPTEMBER),
        ({"age": 17, MARKED: True}, NO_DAYS),
        # A pupil who turns 18 in the year is no child before the birthday.
        ({"age": 18, YP: True, WEEKS: 52, **_born("2008-06-15")}, NO_DAYS),
        ({"age": 18, YP: True, WEEKS: 52, **_born("2009-03-20")}, NO_DAYS),
        ({"age": 18, YP: True, WEEKS: 52}, NO_DAYS),
        ({"age": 18, **_born("2008-06-15")}, TO_14_JUNE),
        # 290 days follow the birthday. 41 weeks are 287 days, so none is taken
        # to be before it. 52 weeks are the whole year, with all 75 before it.
        ({"age": 18, YPP: True, WEEKS: 41, **_born("2008-06-15")}, TO_14_JUNE),
        ({"age": 18, YPP: True, WEEKS: 52, **_born("2008-06-15")}, NO_DAYS),
        # 18 on 2 or 3 April. 51 weeks fit after the birthday, which leaves 1 or 2
        # child days: 7,921 / 365 = 21.70 each, and no whole week. 52 weeks are
        # the whole year, these days included.
        ({"age": 18, YPP: True, WEEKS: 51, **_born("2008-04-02")}, (21.70, 0, 0)),
        ({"age": 18, YPP: True, WEEKS: 52, **_born("2008-04-02")}, NO_DAYS),
        ({"age": 18, YPP: True, WEEKS: 51, **_born("2008-04-03")}, (43.40, 0, 0)),
        ({"age": 18, YPP: True, WEEKS: 52, **_born("2008-04-03")}, NO_DAYS),
        # The known last day decides: 295 days and 42 weeks, 91 days and 13 weeks.
        (
            {"age": 17, YP: True, WEEKS: 10, **_last_day("2027-01-20")},
            (6_401.90, 6_195, 19_444.38),
        ),
        (
            {"age": 17, YP: True, WEEKS: 39, **_last_day("2026-06-30")},
            (1_974.82, 1_917.50, 6_018.50),
        ),
    ],
)
def test_family_credits_beside_a_teenagers_own_payment(system, teen, expected):
    parent = {"age": 45, "employment_income": 14_000, "work_hours_per_week": 20}
    names = ("family_tax_credit", "in_work_tax_credit", "minimum_family_tax_credit")
    _assert_results(
        system, _family(parent, children=[teen]), dict(zip(names, expected))
    )


def test_family_credits_of_a_parent_who_earns_60_000(system):
    # The pupil turns 18 on 15 June. Without the payment, 75 days count: 1,627.60
    # and 1,475 less 27.5% x (60,000 - 44,900) x 75 / 365 = 853.25.
    parent = {"age": 45, "employment_income": 60_000, "work_hours_per_week": 40}
    pupil = {"age": 18, **_born("2008-06-15")}
    names = ("family_tax_credit", "in_work_tax_credit")
    cases = {
        "a full year": ({**pupil, YP: True, WEEKS: 52}, (0, 0)),
        "no payment": (pupil, (774.35, 1_475)),
    }
    _assert_run(
        system,
        {
            name: (_family(parent, children=[teen]), dict(zip(names, amounts)))
            for name, (teen, amounts) in cases.items()
        },
    )


WORKING_PARENT = {"age": 45, "employment_income": 14_000, "work_hours_per_week": 20}
CREDITS = ("family_tax_credit", "in_work_tax_credit", "minimum_family_tax_credit")


def test_family_credits_without_benefit_units(system):
    # YA 1 "child" goes by the family, whatever the benefit unit.
    cases = {
        "full year": ({"age": 17, YP: True}, NO_DAYS),
        "young parent": ({"age": 17, YPP: True}, NO_DAYS),
        "26 weeks": ({"age": 17, YP: True, WEEKS: 26}, ALL_YEAR),
        "earns 17,500": (
            {"age": 17, YP: True, "employment_income": 17_500},
            ALL_YEAR,
        ),
        "entered $5,000": ({"age": 17, "youth_payment": 5_000}, NO_DAYS),
        "entered $0": ({"age": 17, YP: True, "youth_payment": 0}, ALL_YEAR),
        "marked": ({"age": 17, MARKED: True}, NO_DAYS),
        "marked, 15": ({"age": 15, MARKED: True}, ALL_YEAR),
        "no payment": ({"age": 17}, ALL_YEAR),
    }
    _assert_run(
        system,
        {
            name: (
                _family(WORKING_PARENT, children=[teen]),
                dict(zip(CREDITS, amounts)),
            )
            for name, (teen, amounts) in cases.items()
        },
        units=False,
    )


def test_family_credits_with_the_teenager_in_their_own_benefit_unit(system):
    people = {
        "parent": {k: {"2027": v} for k, v in WORKING_PARENT.items()},
        "teen": {"age": {"2027": 17}, YP: {"2027": True}},
    }
    simulation = _sim(
        {
            "people": people,
            "families": {"f": {"parents": ["parent"], "children": ["teen"]}},
            "benefit_units": {"a": {"adults": ["parent"]}, "b": {"adults": ["teen"]}},
            "households": {"h": {"members": ["parent", "teen"]}},
        }
    )
    for name in CREDITS:
        assert simulation.calculate(name, 2027)[0] == 0, name


@pytest.mark.parametrize("name", ["orphans_benefit", "unsupported_childs_benefit"])
def test_care_benefits_of_a_recipient_without_a_benefit_unit(system, name):
    # 52 x 350.58 = 18,230.16 for a dependent child, 52 x 324.50 = 16,874 and
    # 10 x 324.50 = 3,245.
    care = {"receiving_" + name: True}
    cases = {
        "full year": ({"age": 17, YP: True}, 0, 16_874),
        "10 weeks": ({"age": 17, YP: True, WEEKS: 10}, 18_230.16, 3_245),
        "entered $5,000": ({"age": 17, "youth_payment": 5_000}, 0, 5_000),
        "entered $0": ({"age": 17, YP: True, "youth_payment": 0}, 18_230.16, 0),
        "marked": ({"age": 17, MARKED: True}, 0, 0),
        "no payment": ({"age": 17}, 18_230.16, 0),
    }
    _assert_run(
        system,
        {
            case: (
                _family({**teen, **care}),
                {name: [paid], "youth_payment": [youth]},
            )
            for case, (teen, paid, youth) in cases.items()
        },
        units=False,
    )


@pytest.mark.parametrize(
    "teen, expected",
    [
        ({"age": 17, YP: True, WEEKS: 26}, 27_119.04),
        ({"age": 17, YP: True, WEEKS: 27}, 19_372.60),
        # Schedule 2 "child" (a), as entered.
        ({"age": 15, MARKED: True}, 27_119.04),
        ({"age": 16, MARKED: True}, 19_372.60),
        ({"age": 17, MARKED: True}, 19_372.60),
    ],
)
def test_jobseeker_parent_of_a_teenager(system, teen, expected):
    # Part 1 clause 1(e) and (d). 52 x 521.52 and 52 x 372.55.
    parent = {"age": 45, "receiving_jobseeker_support": True}
    family = _family(parent, children=[teen])
    _assert_results(system, family, {"jobseeker_support": [expected]})


def test_whole_days_decide_for_different_birthdays_in_one_run(system):
    # Days at 16 or 17 in the year to March 2027, and the weeks around half.
    cases = {
        # 28 February to 31 March: 32 days. 16 / 7 weeks are just half.
        "32 days, 15": (16, "2011-02-28", YP, 15 / 7, True),
        "32 days, 16": (16, "2011-02-28", YP, 16 / 7, True),
        "32 days, 17": (16, "2011-02-28", YP, 17 / 7, False),
        # 16 on 1 April: 365 days, so 182 and 183.
        "1 April, 26 weeks": (16, "2010-04-01", YP, 26, True),
        "1 April, 183 days": (16, "2010-04-01", YP, 183 / 7, False),
        # 16 on 31 March: 1 day.
        "31 March, 1 day": (16, "2011-03-31", YP, 1 / 7, False),
        "31 March, 0 weeks": (16, "2011-03-31", YP, 0, True),
        # 18 on 31 March 2028, so 17 all year.
        "17, 10 weeks": (17, "2010-03-31", YPP, 10, True),
        "17, no weeks": (17, "2010-03-31", YPP, -1, False),
        "15": (15, "2011-04-01", YP, 52, True),
    }
    _assert_run(
        system,
        {
            name: (
                _family(
                    SLP_PARENT,
                    children=[{"age": age, grant: True, WEEKS: weeks, **_born(birth)}],
                ),
                {
                    "supported_living_payment": WITH_CHILD["supported_living_payment"]
                    if child
                    else WITHOUT_CHILD["supported_living_payment"]
                },
            )
            for name, (age, birth, grant, weeks, child) in cases.items()
        },
    )


def test_half_the_days_after_a_leap_day_birthday(system):
    # 16 on 29 February 2028, so 32 days to 31 March, and 16 aren't more than
    # half. Part 3 clause 1(c) and (b): 52 x 581.96 and 52 x 424.60.
    def parent(days):
        teen = {"age": 16, YP: True, WEEKS: days / 7, **_born("2012-02-29")}
        return _family(SLP_PARENT, children=[teen])

    cases = {
        str(days): (parent(days), {"supported_living_payment": [expected]})
        for days, expected in ((15, 30_261.92), (16, 30_261.92), (17, 22_079.20))
    }
    _assert_run(system, cases, 2028)


def test_the_young_parent_payment_wins_over_a_youth_payment(system):
    # Section 18 allows one main benefit. Part 6 clause 3: 52 x 521.52.
    _assert_results(
        system,
        _family({"age": 17, YP: True, YPP: True}),
        {"youth_payment": [0], "young_parent_payment": [27_119.04]},
    )


def _members(family):
    return (*family["adults"], *family["children"])


def _columns(simulation, families, period):
    """Enter every number again as a column of one value for each person."""
    given = {n for f in families.values() for p in _members(f) for n in p}
    parts = ("_partial_override", "_has_partial_override")
    given |= {name + part for name in given for part in parts}
    for name in given & set(simulation.tax_benefit_system.variables):
        holder = simulation.get_holder(name)
        if core_period(period) in holder.get_input_periods("default"):
            values = holder.get_array(core_period(period))
            if values.dtype.kind in "bif":
                simulation.set_input(name, period, values.reshape(-1, 1))


ON_LEAVE = {
    "paid_parental_leave_eligible": True,
    "paid_parental_leave_ordinary_weekly_pay": 600,
    "paid_parental_leave_weeks_taken": 26,
}
APART = {"age": 17, YP: True, "has_partner": True}
CARE = "receiving_unsupported_childs_benefit"


def _with_parent(**teen):
    return _family(SLP_PARENT, children=[{"age": 17, **teen}])


# Paid parental leave is entered for nobody: on main, too, one person's entered
# leave sets everybody else's to $0.
HOUSEHOLDS = {
    "Youth Payment": _with_parent(**{YP: True}),
    "Young Parent Payment": _family({"age": 19, YPP: True}, children=[CHILD]),
    "26 weeks, a parent who works": _family(
        {"age": 45, "employment_income": 14_000, "work_hours_per_week": 20},
        children=[{"age": 17, YP: True, WEEKS: 26}],
    ),
    "a jobseeker's teenager": _family(
        {"age": 45, "receiving_jobseeker_support": True},
        children=[{"age": 16, YP: True, WEEKS: 14}],
    ),
    "entered": _with_parent(youth_payment=5_000),
    "entered $0": _with_parent(**{YP: True, "youth_payment": 0}),
    "entered, nobody else": _family({"age": 19, "young_parent_payment": 9_000}),
    "entered taxes": _family(
        {"age": 17, "youth_payment_tax": 100, "young_parent_payment_tax": 100}
    ),
    "entered tax of $0": _family({"age": 17, YP: True, "youth_payment_tax": 0}),
    "no weekly income": _with_parent(**APART),
    "no weekly income, entered": _with_parent(**APART, youth_payment=5_000),
    "no weekly income, entered $0, alone": _family({**APART, "youth_payment": 0}),
    "a care benefit": _family({"age": 45}, children=[{"age": 15, CARE: True}]),
    "a care benefit and a grant": _family(
        {"age": 45}, children=[{"age": 17, YP: True, CARE: True}]
    ),
    "marked": _with_parent(**{MARKED: True}),
    "marked, 15": _family(SLP_PARENT, children=[{"age": 15, MARKED: True}]),
    "a birth date and no age": _family(
        {"age": 45, "employment_income": 14_000, "work_hours_per_week": 20},
        children=[{"child_birth_date": {"ETERNITY": "2009-04-01"}, YP: True}],
    ),
    "18 on 1 April": _family(
        {"age": 45, "employment_income": 14_000, "work_hours_per_week": 20},
        children=[
            {
                "age": 18,
                "child_birth_date": {"ETERNITY": "2008-04-01"},
                "wff_qualifying_18_year_old": True,
                YPP: True,
                WEEKS: 52,
            }
        ],
    ),
    "a couple": _family(
        {"age": 19, YPP: True, CHILD_SUPPORT: 100},
        {"age": 20, "has_partner": True, "employment_income": 15_600},
        children=[CHILD],
    ),
    "a couple, child support below $0": _family(
        {"age": 19, YPP: True}, {"age": 20, "has_partner": True, CHILD_SUPPORT: -100}
    ),
    "53 weeks": _with_parent(**{YP: True, WEEKS: 53}),
    "18, no weeks": _family({"age": 18, YP: True}),
    "on leave": _family({"age": 19, YPP: True, **ON_LEAVE}),
    "on leave, no grant": _family({"age": 30, **ON_LEAVE}),
    "not on leave": _family({"age": 30, "paid_parental_leave_eligible": False}),
    "income not finite": _family({"age": 17, YP: True, "employment_income": -np.inf}),
}
STOPPED = {
    "no weekly income",
    "no weekly income, entered",
    "no weekly income, entered $0, alone",
    "a couple, child support below $0",
    "53 weeks",
    "18, no weeks",
}
# This formula refuses a period from 1 April on main.
STOPPED_FROM_APRIL = STOPPED | {"on leave"}
SEEN_FROM_APRIL = (
    *AMOUNTS,
    "youth_payment_tax",
    "young_parent_payment_tax",
    "taxable_income",
    "family_scheme_income",
    "income_tax",
    "supported_living_payment",
    "jobseeker_support",
    "unsupported_childs_benefit",
)
SEEN = (
    *SEEN_FROM_APRIL,
    "paid_parental_leave",
    "winter_energy_payment",
    "accommodation_supplement",
    "independent_earner_tax_credit",
    "family_tax_credit",
    "in_work_tax_credit",
    "minimum_family_tax_credit",
)


def _outcomes(system, families, period, units, columns):
    """Return each family's amounts, with the error of a result that stops the run."""
    simulation = _simulate(system, families, period, units)
    if columns:
        _columns(simulation, families, period)
    people = [f for f, family in families.items() for _ in _members(family)]
    outcomes = {f: {} for f in families}
    for name in SEEN if period == 2027 else SEEN_FROM_APRIL:
        try:
            amounts = simulation.calculate(name, period).reshape(-1)
        except ValueError as error:
            for f in families:
                outcomes[f][name] = str(error)
            continue
        owners = np.array(people if len(amounts) == len(people) else list(families))
        for f in families:
            outcomes[f][name] = amounts[owners == f].tolist()
    return outcomes


@pytest.mark.parametrize("columns", [False, True])
@pytest.mark.parametrize("units", [True, False])
@pytest.mark.parametrize(
    "period, stopped", [(2027, STOPPED), ("year:2026-04", STOPPED_FROM_APRIL)]
)
def test_a_household_is_the_same_alone_and_beside_others(
    system, period, stopped, units, columns
):
    # Without benefit units, main looks for a partner among everybody in the run.
    # From 1 April, main refuses a care benefit, and then a youth payment to
    # somebody with a linked child stops with it. The description names that.
    households = {
        name: family
        for name, family in HOUSEHOLDS.items()
        if (units or len(family["adults"]) == 1)
        and (period == 2027 or name != "a care benefit")
    }
    alone = {
        name: _outcomes(system, {name: family}, period, units, False)[name]
        for name, family in households.items()
    }
    stops = {
        name
        for name, outcome in alone.items()
        if any(isinstance(result, str) for result in outcome.values())
    }
    assert stops == stopped & set(households)
    others = {name: f for name, f in households.items() if name not in stops}
    together = _outcomes(system, others, period, units, columns)
    # A wrong input stops the whole run, so each such household has one of its own.
    for name in stops:
        run = {**others, name: households[name]}
        together[name] = _outcomes(system, run, period, units, columns)[name]
    for name in households:
        for variable, result in alone[name].items():
            got = together[name][variable]
            if not isinstance(result, str):
                result = pytest.approx(result, abs=0.005)
            assert got == result, (name, variable)


@pytest.mark.parametrize("columns", [False, True])
@pytest.mark.parametrize("period", [2027, "year:2026-04"])
def test_entered_amounts_beside_calculated_ones(system, period, columns):
    # 52 x 324.50 = 16,874, and its tax: 1,638 + (19,129.70 - 15,600) x .175 =
    # 2,255.70. 52 x 521.52 = 27,119.04 and 1,638 + (31,547.93 - 15,600) x .175 =
    # 4,428.89. 5,000 x .105 / .895 = 586.59. Income is the payment and its tax.
    def one(payment, amount, tax, person):
        income = [amount + tax]
        expected = {
            payment: [amount],
            f"{payment}_tax": [tax],
            "taxable_income": income,
            "family_scheme_income": income,
        }
        return _family({"age": 17, **person}), expected

    yp, ypp = AMOUNTS
    cases = {
        "calculated": one(yp, 16_874, 2_255.70, {YP: True}),
        "calculated, young parent": one(ypp, 27_119.04, 4_428.89, {YPP: True}),
        "entered": one(yp, 16_874, 2_255.70, {yp: 16_874}),
        "entered, young parent": one(ypp, 5_000, 586.59, {YPP: True, ypp: 5_000}),
        "entered $0": one(yp, 0, 0, {YP: True, yp: 0}),
        "entered $0, young parent": one(ypp, 0, 0, {YPP: True, ypp: 0}),
        "entered tax": one(yp, 0, 100, {f"{yp}_tax": 100}),
        "entered tax, young parent": one(ypp, 0, 100, {f"{ypp}_tax": 100}),
        "entered tax of $0": one(yp, 16_874, 0, {YP: True, f"{yp}_tax": 0}),
        "entered tax of $0, young parent": one(
            ypp, 27_119.04, 0, {YPP: True, f"{ypp}_tax": 0}
        ),
        "nothing": one(yp, 0, 0, {}),
    }
    families = {name: family for name, (family, _) in cases.items()}
    simulation = _simulate(system, families, period)
    if columns:
        _columns(simulation, families, period)
    for name, (_, expected) in cases.items():
        for variable, amount in expected.items():
            got = _by_family(simulation, families, variable, period)[name]
            assert got == pytest.approx(amount, abs=0.02), (name, variable)


@pytest.mark.parametrize("payment", AMOUNTS)
def test_payments_entered_for_everybody_as_a_column(system, payment):
    # The taxes of 16,874 and 0, one for each person.
    families = {"a": _family({"age": 17}), "b": _family({"age": 17})}
    simulation = _simulate(system, families)
    simulation.set_input(payment, 2027, np.array([[16_874.0], [0.0]]))
    tax = simulation.calculate(f"{payment}_tax", 2027)
    assert tax == pytest.approx(np.array([2_255.70, 0]), abs=0.02)
    income = simulation.calculate("taxable_income", 2027)
    assert income == pytest.approx(np.array([19_129.70, 0]), abs=0.02)


def test_the_leave_that_the_income_test_reads(system):
    # 26 weeks at $600 are $300 a week over the year, however they are given: 15
    # whole dollars over 284.70, so 52 x 506.52. Without leave, 52 x 521.52.
    mother, leave = {"age": 19, YPP: True}, "paid_parental_leave"
    rate = {**ON_LEAVE, "paid_parental_leave_weekly_rate": 600}
    del rate["paid_parental_leave_ordinary_weekly_pay"]
    for given, amount, paid in (
        (ON_LEAVE, 15_600, 26_339.04),
        (rate, 15_600, 26_339.04),
        ({leave: 15_600}, 15_600, 26_339.04),
        ({**ON_LEAVE, leave: 0}, 0, 27_119.04),
    ):
        expected = {leave: [amount], "young_parent_payment": [paid]}
        _assert_results(system, _family({**mother, **given}), expected)
    # From 1 April its formula refuses the period, but an entered amount counts.
    entered = _family({**mother, leave: 15_600})
    expected = {"young_parent_payment": [26_339.04]}
    _assert_results(system, entered, expected, "year:2026-04")


def test_a_care_benefit_elsewhere_in_a_period_from_1_april(system):
    # Its formula refuses the period, and a recipient without a linked child
    # doesn't need it. 52 x 324.50 and 52 x 521.52.
    care = _family({"age": 40}, children=[{"age": 15, CARE: True}])
    teen, mother = (
        {"age": 17, YP: True},
        _family({"age": 19, YPP: True}, children=[CHILD]),
    )
    expected = {"youth_payment": [16_874]}
    run = {"a": (_family(teen), expected), "b": (care, {})}
    _assert_run(system, run, "year:2026-04")
    expected = {"young_parent_payment": [27_119.04]}
    _assert_results(system, mother, expected, "year:2026-04")
    # Beside a linked child it is read, and main refuses it.
    simulation = _simulate(system, {"a": mother, "b": care}, "year:2026-04")
    with pytest.raises(ValueError, match="start on 1 January"):
        simulation.calculate("young_parent_payment", "year:2026-04")


def test_the_winter_rate_does_not_read_care_benefits_for_a_youth_grant(system):
    # Part 8: 700 for a couple or with a child. A Young Parent Payment grant
    # stands for one, unless it has no weeks.
    orphan = {"age": 1, "receiving_orphans_benefit": True}
    entitled = {"winter_energy_payment_payable": True}
    teen = {"age": 17, YP: True, **entitled}
    partner = {"age": 20, "has_partner": True, **entitled}
    entered = _family({"age": 19, "young_parent_payment": 9_000}, children=[orphan])
    mother = {"age": 19, YPP: True}
    families = {
        "a": _family(teen, partner, children=[orphan]),
        "b": entered,
        "no weeks": _family({**mother, WEEKS: 0}),
        "52 weeks": _family({**mother, WEEKS: 52}),
    }
    simulation = _simulate(system, families, "year:2026-04")
    name = "winter_energy_payment_rate"
    rates = _by_family(simulation, families, name, "year:2026-04")
    assert rates["a"][:2] == pytest.approx([700, 700])
    assert rates["b"][0] == rates["52 weeks"][0] == pytest.approx(700)
    assert rates["no weeks"] == pytest.approx([450])


@pytest.mark.parametrize("first", ["recipient", "partner"])
def test_a_partners_child_support_below_0_raises(system, first):
    # At 384.70 a week the couple's Youth Payment is 52 x (316.97 - 50). Taking
    # 100 off the income would pay 52 x 316.97.
    def couple(support):
        pair = [{**APART, INCOME: 384.70}, {"age": 20, CHILD_SUPPORT: support}]
        return _family(*(pair if first == "recipient" else pair[::-1]))

    paid = [13_882.44, 0] if first == "recipient" else [0, 13_882.44]
    _assert_results(system, couple(0), {"youth_payment": paid})
    simulation = _simulate(system, {"a": couple(-100)})
    with pytest.raises(ValueError, match=f"{CHILD_SUPPORT} must be non-negative"):
        simulation.calculate("youth_payment", 2027)


@pytest.mark.parametrize("units", [True, False])
def test_a_birth_date_gives_the_age(system, units):
    # 17 on every day of the year. Clause 1: 52 x 324.50.
    born = _born("2009-04-01")
    cases = {
        "entered": ({"youth_payment": 16_874}, NO_DAYS, 16_874),
        "granted": ({YP: True}, NO_DAYS, 16_874),
        "marked": ({MARKED: True}, NO_DAYS, 0),
        "neither": ({}, ALL_YEAR, 0),
    }
    families = {
        name: _family(WORKING_PARENT, children=[{**born, **teen}])
        for name, (teen, _, _) in cases.items()
    }
    simulation = _simulate(system, families, units=units)
    paid = simulation.calculate("youth_payment", 2027)[1::2]
    assert list(paid) == pytest.approx([paid for _, _, paid in cases.values()])
    for i, name in enumerate(CREDITS):
        got = _by_family(simulation, families, name)
        for case, (_, credits, _) in cases.items():
            assert got[case] == pytest.approx(credits[i], abs=0.02), (case, name)


@pytest.mark.parametrize(
    "teen, expected",
    [
        ({YP: True}, 22_079.20),
        ({MARKED: True}, 22_079.20),
        ({"youth_payment": 5_000}, 22_079.20),
        ({}, 30_261.92),
    ],
)
def test_a_birth_date_gives_the_age_for_a_parents_benefit(system, teen, expected):
    # 16 on 1 April 2026. Part 3 clause 1(b) and (c): 52 x 424.60 and 52 x 581.96.
    family = _family(SLP_PARENT, children=[{**_born("2010-04-01"), **teen}])
    _assert_results(system, family, {"supported_living_payment": [expected]})


@pytest.mark.parametrize("grant", [YP, YPP])
@pytest.mark.parametrize("born", ["2008-04-01", "2008-03-20"])
@pytest.mark.parametrize("weeks, days", [(52, 0), (0, 275)])
def test_a_full_year_at_18(system, grant, born, weeks, days):
    # Income Tax Act section MC 9(1)(a): a pupil of 18 counts to 31 December, 275
    # days and 39 weeks, unless they are financially independent.
    # 7,921 x 275 / 365. 147.50 x 39. 24,074 x 39 / 52. Without the payment, the
    # Orphan's Benefit is 39 of the 52 weeks of 350.58.
    pupil = {"age": 18, grant: True, WEEKS: weeks, **_born(born)}
    credits = (5_967.88, 5_752.50, 18_055.50) if days else NO_DAYS
    school = {"wff_qualifying_18_year_old": True}
    _assert_results(
        system,
        _family(WORKING_PARENT, children=[{**pupil, **school}]),
        dict(zip(CREDITS, credits)),
    )
    care = {
        "receiving_orphans_benefit": True,
        "orphans_unsupported_child_approved_18_year_old": True,
    }
    simulation = _simulate(
        system, {"a": _family({"age": 45}, children=[{**pupil, **care}])}
    )
    paid = simulation.calculate("orphans_benefit", 2027)[1]
    assert paid == pytest.approx(13_672.62 if days else 0, abs=0.02)


def test_an_entered_care_amount_for_an_independent_teenager(system):
    # The teenager isn't a dependent child, so clause 7 leaves out nobody and the
    # child of 5 counts. .70 x (600 - 673.85 / 4) = 302.08 is over 235, the Part 7
    # clause 8 maximum with one child in Area 1.
    teen = {"age": 17, MARKED: True, "unsupported_childs_benefit": 1}
    family = _family(_renting({"age": 45}, 600), children=[teen, {"age": 5}])
    _assert_results(system, family, {"accommodation_supplement": [12_220]})


def test_supplements_beside_a_recipient_from_the_earlier_reviews(system):
    teen = {"age": 17, YP: True}
    owner = {
        **_renting(SLP_PARENT, 300),
        "accommodation_supplement_is_homeowner": True,
    }
    supplement = "accommodation_supplement"
    cases = {
        # 52 x ceil(.70 x (300 - .30 x 424.60) = 120.83).
        "homeowner": (_family(owner, children=[teen]), {supplement: [6_292]}),
        # .70 x (400 - 372.55 / 4) is over the maximum of 165. 40,000 / 52 =
        # 769.23 is 76 whole dollars over 693: 52 x (165 - .25 x 76).
        "earns $40,000": (
            _family(
                _renting({"age": 45, "employment_income": 40_000}, 400),
                children=[teen],
            ),
            {supplement: [7_592]},
        ),
    }
    _assert_run(system, cases)


@pytest.mark.parametrize("name", ["orphans_benefit", "unsupported_childs_benefit"])
@pytest.mark.parametrize(
    "child, paid",
    [
        ({"age": 17}, True),
        ({"age": 17, YP: True, WEEKS: 10}, True),
        ({"age": 17, YP: True, WEEKS: 27}, False),
        ({"age": 18, YP: True, WEEKS: 52}, False),
        ({"age": 15, MARKED: True}, True),
        ({"age": 16, MARKED: True}, False),
    ],
)
def test_care_benefits_need_a_child(system, name, child, paid):
    # Sections 43 and 46. Parts 4 and 5 pay 52 x 350.58 = 18,230.16 from age 14.
    child = {**child, "receiving_" + name: True}
    sim = _simulate(system, {"a": _family({"age": 45}, children=[child])})
    expected = 18_230.16 if paid else 0
    assert sim.calculate(name, 2027)[1] == pytest.approx(expected, abs=0.02)


def test_a_care_benefit_for_a_marked_child_of_15_changes_the_carers_help(system):
    # Part 1 clause 7 leaves out a child with an Unsupported Child's Benefit, so
    # clause 1(d) pays 52 x 372.55. Part 8 clause 2(c) counts the child, so 22 x
    # 31.82. YA 1 "dependent child" leaves them out of the Family Tax Credit.
    child = {"age": 15, MARKED: True, "receiving_unsupported_childs_benefit": True}
    _assert_results(
        system,
        _family({"age": 45, "receiving_jobseeker_support": True}, children=[child]),
        {
            "jobseeker_support": [19_372.60],
            "winter_energy_payment": [700.04],
            "family_tax_credit": 0,
        },
    )


@pytest.mark.parametrize(
    "young, payment, winter",
    [
        # 22 x ceil_cent(700 / 22) = 700.04: section 56 needs a dependent child.
        ({YPP: True, "youth_payment_has_dependent_child": True}, 27_119.04, 700.04),
        ({YPP: True}, 27_119.04, 700.04),
        # An income of 335 a week pays nothing, so no winter payment either.
        ({YPP: True, "employment_income": 52 * 335}, 0, 0),
        # 22 x ceil_cent(450 / 22) without a child. 52 x 324.50.
        ({"age": 17, YP: True}, 0, 450.12),
    ],
)
def test_winter_for_a_young_parent_without_a_linked_child(
    system, young, payment, winter
):
    _assert_results(
        system,
        _family({"age": 19, **young}),
        {"young_parent_payment": [payment], "winter_energy_payment": [winter]},
    )


@pytest.mark.parametrize("age, each", [(15, 19_680.44), (16, 18_757.44)])
def test_a_couple_with_a_marked_child(system, age, each):
    # Part 3 clause 1(g), half each. 52 x 756.94 / 2 and 52 x 721.44 / 2.
    couple = ({**SLP_PARENT, "has_partner": True}, {"age": 45, "has_partner": True})
    family = _family(*couple, children=[{"age": age, MARKED: True}])
    _assert_results(system, family, {"supported_living_payment": [each, each]})


@pytest.mark.parametrize("age, expected", [(15, 0), (16, 22_079.20)])
def test_a_carer_of_19_with_a_marked_child(system, age, expected):
    # Section 40(1)(c): 20 with a dependent child and 18 without. 52 x 424.60.
    carer = {**CARER, "age": 19, "has_partner": False}
    family = _family(carer, children=[{"age": age, MARKED: True}])
    _assert_results(system, family, {"supported_living_payment": [expected]})


@pytest.mark.parametrize(
    "teen, expected",
    [
        ({"age": 17, YP: True, WEEKS: 26}, 0),
        ({"age": 17, YP: True, WEEKS: 27}, 3_033.68),
        ({"age": 15, MARKED: True}, 0),
        ({"age": 16, MARKED: True}, 3_033.68),
        ({"age": 17, MARKED: True}, 3_033.68),
    ],
)
def test_a_hospital_patient_beside_a_teenager(system, teen, expected):
    # NZ Super s 19(2) exempts a patient with a partner and a dependent child.
    # Without one, 52 x 58.34 net.
    patient = {
        "age": 70,
        "receiving_nz_super": True,
        "has_partner": True,
        "nz_super_hospital_weeks": 20,
    }
    family = _family(patient, {"age": 68, "has_partner": True}, children=[teen])
    _assert_results(system, family, {"nz_superannuation_hospital_net": [expected, 0]})


@pytest.mark.parametrize("age, expected", [(15, 0), (16, 16_874)])
def test_a_youth_payment_beside_a_marked_child(system, age, expected):
    # Section 49(c) needs no dependent child. Part 6 clause 1, 52 x 324.50.
    family = _family({"age": 17, YP: True}, children=[{"age": age, MARKED: True}])
    _assert_results(system, family, {"youth_payment": [expected]})


def test_a_teenager_with_a_partner_elsewhere_needs_the_couples_income(system):
    # Part 6 clause 12 tests the couple's income. With none, clause 4 pays
    # 316.97, so the teenager is independent and the parent has 52 x 424.60.
    teen = {"age": 17, YP: True, "has_partner": True}
    others = {"b": _family({"age": 40}), "c": _family({"age": 17, YP: True})}
    # An entered amount doesn't stand for the couple's income.
    for entered in ({}, {"youth_payment": 0}, {"youth_payment": 5_000}):
        parent = _family(SLP_PARENT, children=[{**teen, **entered}])
        for families in ({"a": parent}, {"a": parent, **others}):
            simulation = _simulate(system, families)
            with pytest.raises(
                ValueError, match=f"without a linked partner: enter {INCOME}"
            ):
                simulation.calculate("supported_living_payment", 2027)
    family = _family(SLP_PARENT, children=[{**teen, INCOME: 0}])
    _assert_results(system, family, {"supported_living_payment": [22_079.20]})


@pytest.mark.parametrize(
    "invested, child, expected",
    [
        # 800 a week is over 740.81, the limit without a child.
        (41_600, {MARKED: True}, 0),
        # It is under 898.96, the limit with one child. The base rate is 512.45
        # after tax + 7,921 / 52. 52 x ceil(.70 x (400 - 664.78 / 4) = 163.66).
        (41_600, {}, 8_528),
        # 700 a week. .70 x (400 - 512.45 / 4) = 190.32, over the Area 1
        # maximum for a single person: 52 x 165.
        (36_400, {MARKED: True}, 8_580),
    ],
)
def test_the_supplements_pension_income_limit(system, invested, child, expected):
    # Section 67(e) and Schedule 5 Part 2.
    pensioner = _renting({"age": 70, "receiving_nz_super": True}, 400)
    family = _family(
        {**pensioner, "investment_income": invested}, children=[{"age": 17, **child}]
    )
    _assert_results(system, family, {"accommodation_supplement": [expected]})


def test_a_couples_supplement_with_a_marked_child(system):
    # Regulation 17(2)(h), no benefit. With a child: 669.40 + 7,921 / 52 =
    # 821.73, so 52 x ceil(.70 x (300 - 821.73 / 4) = 66.20). Without: 633.94,
    # so 52 x ceil(.70 x (300 - 633.94 / 4) = 99.06).
    adult = {"age": 45, "has_partner": True}
    for age, expected in ((15, 3_484), (16, 5_200)):
        family = _family(
            _renting(adult, 300), adult, children=[{"age": age, MARKED: True}]
        )
        _assert_results(system, family, {"accommodation_supplement": [expected, 0]})


def test_the_supplements_maximum_without_a_dependent_child(system):
    # .70 x (600 - 673.85 / 4) = 302.08 and .70 x (600 - 372.55 / 4) = 354.80.
    # Part 7 clause 8, Area 1: at most 235 with one child and 165 without.
    parent = _renting({"age": 45}, 600)
    for child, expected in (({}, 12_220), ({MARKED: True}, 8_580)):
        family = _family(parent, children=[{"age": 17, **child}])
        _assert_results(system, family, {"accommodation_supplement": [expected]})


@pytest.mark.parametrize(
    "teen",
    [
        {"age": 16, YP: True},
        {"age": 17, YPP: True},
        {"age": 17, "youth_payment": 1},
        {"age": 17, "young_parent_payment": 1},
    ],
)
def test_jobseeker_parent_of_an_independent_teenager(system, teen):
    # Part 1 clause 1(d). 52 x 372.55 = 19,372.60.
    parent = {"age": 45, "receiving_jobseeker_support": True}
    _assert_results(
        system, _family(parent, children=[teen]), {"jobseeker_support": [19_372.60]}
    )


def test_a_grant_that_cannot_pay_leaves_a_dependent_child(system):
    # No age-eligible grant for positive weeks. Part 3 clause 1(c) pays
    # 52 x 581.96 = 30,261.92. Part 8 pays 22 x ceil_cent(700 / 22) = 700.04.
    parent = {"age": 45, "receiving_supported_living_payment": True}
    for teen in (
        {"age": 17, YP: True, WEEKS: 0},
        {"age": 15, YPP: True},
        {"age": 17, YP: True, "youth_payment_has_dependent_child": True},
        {"age": 17, YP: {"2026": True}},
        {"age": 17, "young_parent_payment": 0},
    ):
        _assert_results(
            system,
            _family(parent, children=[teen]),
            {
                "supported_living_payment": [30_261.92],
                "winter_energy_payment": [700.04],
            },
        )


@pytest.mark.parametrize("grant", [YP, YPP])
def test_independent_teenager_has_no_family_credit_days(system, grant):
    # YA 1. Already 16 on 1 April, so zero child days and no eligible
    # weeks under MD 1 or ME 1, even with a parent working 20 hours.
    parent = {"age": 45, "employment_income": 14_000, "work_hours_per_week": 20}
    _assert_results(
        system,
        _family(parent, children=[{"age": 17, grant: True}]),
        {
            "num_children": 0,
            "family_tax_credit": 0,
            "in_work_tax_credit": 0,
            "minimum_family_tax_credit": 0,
        },
    )


def test_family_credits_without_a_youth_grant(system):
    # A dependent child for all 365 days earns the eldest rate of 7,921.
    # 52 x 147.50 = 7,670 in work. ME 1 gives 36,604 - 14,000 x .895
    # = 24,074 after 10.5% income tax, with all 52 weeks worked.
    parent = {"age": 45, "employment_income": 14_000, "work_hours_per_week": 20}
    _assert_results(
        system,
        _family(parent, children=[{"age": 17}]),
        {
            "num_children": 1,
            "family_tax_credit": 7_921,
            "in_work_tax_credit": 7_670,
            "minimum_family_tax_credit": 24_074,
        },
    )


def test_youth_payment_for_both_a_child_and_an_adult(system):
    teen = {"age": 17, YP: True}
    # A child-role recipient can't disqualify the adult under s 49(c).
    # Part 6 clause 1 pays 52 x 324.50 = 16,874 to each.
    sim = _simulate(system, {"a": _family(teen, children=[teen])})
    assert list(sim.calculate("youth_payment", 2027)) == pytest.approx([16_874, 16_874])


def test_youth_payment_rules_out_care_benefits(system):
    teen = {"age": 17, YP: True}
    # Sections 43 and 46 require a child. No child means $0 for care.
    for name in ("orphans_benefit", "unsupported_childs_benefit"):
        child = {**teen, "receiving_" + name: True}
        sim = _simulate(system, {"a": _family({"age": 45}, children=[child])})
        assert sim.calculate(name, 2027)[1] == 0


def test_youth_recipient_does_not_exempt_a_hospital_patient(system):
    teen = {"age": 17, YP: True}
    # NZ Super s 19(2). No dependent child exemption after week 13.
    # Schedule 1 Part 1 clause 3 pays 52 x 58.34 = 3,033.68 net.
    patient = {
        "age": 70,
        "receiving_nz_super": True,
        "has_partner": True,
        "nz_super_hospital_weeks": 20,
    }
    partner = {"age": 68, "has_partner": True}
    _assert_results(
        system,
        _family(patient, partner, children=[teen]),
        {"nz_superannuation_hospital_net": [3_033.68, 0]},
    )


@pytest.mark.parametrize("marked", [0, 1])
def test_either_partner_can_report_the_relationship(system, marked):
    # Part 6 clause 5 and Part 3 clause 1(d)(ii). 52 x 334.70 = 17,404.40,
    # 52 x 378.47 = 19,680.44. Under ss 350-351, YPP tax is
    # (17,404.40 - 15,600 x .07) / .825 - 17,404.40 = 2,368.21. SLP tax is
    # (19,680.44 - 15,600 x .07) / .825 - 19,680.44 = 2,851.00.
    mother = {"age": 19, YPP: True, "has_partner": marked == 0}
    carer = {**CARER, "has_partner": marked == 1}
    child = {"age": 2}
    for name, amounts in (
        ("young_parent_payment", [17_404.40, 0]),
        ("supported_living_payment", [0, 19_680.44]),
        ("supported_living_payment_tax", [0, 2_851.00]),
        ("income_tax", [2_368.21, 2_851.00]),
    ):
        _assert_couples(system, {"carer": ((mother, carer), [child], amounts)}, name)


@pytest.mark.parametrize("marked", [0, 1])
def test_jobseeker_with_one_partner_flag(system, marked):
    mother = {"age": 19, YPP: True, "has_partner": marked == 0}
    child = {"age": 2}
    # Part 1 clause 1(g)(ii) gives 52 x 334.70 = 17,404.40. Section 18
    # bars a second main benefit when full-time work ends the grant.
    worker = {**JOBSEEKER, "has_partner": marked == 1}
    full_time = {**worker, "work_hours_per_week": 30}
    _assert_couples(
        system,
        {
            "jobseeker": ((mother, worker), [child], [0, 17_404.40]),
            "full-time": ((mother, full_time), [child], [0, 0]),
        },
        "jobseeker_support",
    )


@pytest.mark.parametrize("marked", [0, 1])
def test_two_youth_payments_with_one_partner_flag(system, marked):
    # Regulation 17(2)(d) adds both rates. Part 7 clause 2 and regulation 19
    # give 52 x ceil(.70 x (200 - 2 x 316.97 / 4)) = 52 x 30 = 1,560.
    couple = tuple({"age": 17, YP: True, "has_partner": i == marked} for i in range(2))
    applicant, partner = couple
    _assert_couples(
        system,
        {"rent": ((_renting(applicant), partner), [], [1_560, 0])},
        "accommodation_supplement",
    )


@pytest.mark.parametrize("weeks", [{}, {WEEKS: 53}])
@pytest.mark.parametrize("child_role", [False, True])
def test_check_weeks_before_paying_a_partner_or_parent(system, weeks, child_role):
    # Sections 54 and 61. There is no assumed payment after the birthday,
    # or for more than the 52 weeks of the model year.
    if child_role:
        teen = {"age": 18, YP: True, **weeks}
        family = _family(
            {"age": 45, "receiving_supported_living_payment": True}, children=[teen]
        )
    else:
        family = _family(
            CARER,
            {"age": 20, YPP: True, "has_partner": True, **weeks},
            children=[CHILD],
        )
    sim = _simulate(system, {"a": family})
    with pytest.raises(ValueError, match="youth_payment_weeks_payable"):
        sim.calculate("supported_living_payment", 2027)


@pytest.mark.parametrize("marked", [0, 1])
def test_young_parent_tax_counts_below_the_student_loan_threshold(system, marked):
    # Part 6 clause 5. 10,000 / 52 is under 284.70. 52 x 334.70 = 17,404.40.
    # Gross = (17,404.40 - 15,600 x .07) / .825 = 19,772.61 (tax 2,368.21).
    # Student Loan Scheme Act s 77. .12 x (19,772.61 + 10,000 - 24,128)
    # = 677.35. Leaving out MSD's tax would give only 393.17.
    parent = {
        "age": 19,
        YPP: True,
        "has_student_loan": True,
        "self_employment_income": 10_000,
        "has_partner": marked == 0,
    }
    partner = {"age": 21, "has_partner": marked == 1}
    _assert_couples(
        system,
        {"loan": ((parent, partner), [{"age": 2}], [677.35, 0])},
        "student_loan_repayment",
    )


def test_single_flags_without_a_youth_grant_keep_the_existing_rates(system):
    # Main still treats the unmarked adult as single. Compare the same
    # family with both flags set in a run that also contains youth grants.
    other = {"age": 30, "has_partner": True}
    child = {"age": 2}
    for adult, name, single, couple in (
        # Part 3 clauses 1(c) and (h). 52 x 581.96 and 52 x 392.94.
        (CARER, "supported_living_payment", [30_261.92, 0], [20_432.88, 0]),
        # Part 1 clauses 1(f) and (j). 52 x 521.52 and 52 x 669.40 / 2.
        (JOBSEEKER, "jobseeker_support", [27_119.04, 0], [17_404.40, 17_404.40]),
    ):
        _assert_couples(
            system,
            {
                "one": (({**adult, "has_partner": False}, other), [child], single),
                "both": ((adult, other), [child], couple),
                "youth in a different unit": (
                    ({"age": 17, YP: True}, other),
                    [],
                    [0, 0],
                ),
            },
            name,
        )
    # Regulation 17(2)(g),(h). 52 x ceil(.7 x (200 - base / 4))
    # gives 52 x 75 for 372.55 and 52 x 30 for 633.94.
    _assert_couples(
        system,
        {
            "one": ((_renting({"age": 30}), other), [], [3_900, 0]),
            "both": ((_renting(other), other), [], [1_560, 0]),
        },
        "accommodation_supplement",
    )


@pytest.mark.parametrize(
    "override",
    [
        {"accommodation_supplement_is_partnered": False},
        {"accommodation_supplement_is_community_spouse": True},
    ],
)
def test_single_supplement_rate_overrides_a_youth_couple(system, override):
    # Regulation 17(2)(a),(ea). 52 x ceil(.70 x (200 - 372.55 / 4)) = 3,900.
    applicant = _renting({"age": 17, YP: True, **override})
    partner = {**YOUNG_PARTNER, YP: True}
    _assert_couples(
        system,
        {"single": ((applicant, partner), [], [3_900, 0])},
        "accommodation_supplement",
    )


@pytest.mark.parametrize("marked", [0, 1])
def test_youth_partner_and_sole_parent_share_the_supplement_cap(system, marked):
    # An unlinked child reported by the partner on Sole Parent Support.
    # Part 7 clause 1. At $800 rent, .70 x (800 - (334.70 + 521.52
    # + 7,921 / 52) / 4) exceeds $305. 52 x the Area 1 cap = $15,860.
    young = _renting({"age": 19, YPP: True, "has_partner": marked == 0}, 800)
    other = {
        "age": 35,
        "is_sole_parent": True,
        "receiving_sole_parent_support": True,
        "has_partner": marked == 1,
    }
    _assert_couples(
        system,
        {"sole parent": ((young, other), [], [15_860, 0])},
        "accommodation_supplement",
    )


def test_one_younger_child_still_counts_for_a_partnered_beneficiary(system):
    # Regulation 17(2)(d). Ignore the 17-year-old for the eldest child's age.
    # The younger child adds 7,921 / 52 to 2 x 334.70 for two Jobseekers.
    # 52 x ceil(.70 x (300 - 821.73 / 4)) = 52 x 67 = 3,484.
    parent = {**JOBSEEKER, "age": 45}
    _assert_couples(
        system,
        {
            "younger child": (
                (_renting(parent, 300), parent),
                [{"age": 17, YP: True}, CHILD],
                [3_484, 0],
            )
        },
        "accommodation_supplement",
    )


def test_supplement_asset_limit_without_a_dependent_child(system):
    # Regulation 15. $9,000 is above $8,100 for a single applicant but
    # under $16,200 with a child. No dependent child, so no supplement.
    parent = {**_renting({"age": 45}), "accommodation_supplement_cash_assets": 9_000}
    teen = {"age": 17, "is_financially_independent": True}
    _assert_results(
        system, _family(parent, children=[teen]), {"accommodation_supplement": [0]}
    )


@pytest.mark.parametrize("marked", [0, 1])
def test_one_flag_keeps_the_residential_care_and_sole_parent_rules(system, marked):
    young = {"age": 19, YPP: True, "has_partner": marked == 0}
    carer = {**CARER, "has_partner": marked == 1}
    child = {"age": 2}
    # Part 3 clauses 5 and 6. The beneficiary in care gets 52 x 378.47 / 2
    # = 9,840.22. At home with a partner in care, 52 x 581.96 = 30,261.92.
    in_care = "supported_living_payment_in_residential_care"
    _assert_couples(
        system,
        {
            "self": ((young, {**carer, in_care: True}), [child], [0, 9_840.22]),
            "partner": (({**young, in_care: True}, carer), [child], [0, 30_261.92]),
        },
        "supported_living_payment",
    )
    # Part 1 clauses 6 and 1(f). A sole parent gets 52 x 521.52 = 27,119.04.
    worker = {**JOBSEEKER, "has_partner": marked == 1, "is_sole_parent": True}
    _assert_couples(
        system,
        {"sole parent": ((young, worker), [child], [0, 27_119.04])},
        "jobseeker_support",
    )

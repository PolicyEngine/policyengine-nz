"""Tests for Youth Payment and Young Parent Payment (SSA 2018 ss 49, 54, 56 and 61, Sch 4 Pt 6)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem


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


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _family(*adults, children=(), **inputs):
    return {"adults": adults, "children": children, "inputs": inputs}


def _simulate(system, families, period=2027):
    """Simulate named families, each one benefit unit, household and family."""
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
    him = {"age": 21, "employment_income": 9_000, CHILD_SUPPORT: 40}
    bystander = _family({"age": 30, "employment_income": 30_000}, children=[CHILD])
    families = {
        "a": _family(her, him, children=[CHILD]),
        "b": _family(him, her, children=[CHILD]),
        "c": bystander,
    }
    simulation = _simulate(system, families)
    alone = _simulate(system, {"c": bystander})
    for name in names:
        values = _by_family(simulation, families, name)
        a, b = values["a"], values["b"]
        assert a == (b[::-1] if isinstance(b, list) else b), name
        assert values["c"] == _by_family(alone, {"c": bystander}, name)["c"], name

"""Pin the Working for Families parameter dates and the tax-year reading.

The YAML tests check household results. These tests check the dates on which
each parameter changes, so that moving a row fails, and how a period maps to
a tax year.
"""

from functools import reduce
from pathlib import Path

import pytest
from policyengine_core.periods import period as make_period
from policyengine_core.simulations import Simulation
from policyengine_nz.system import NewZealandTaxBenefitSystem

from policyengine_nz.working_for_families import daily_values, tax_year, tax_year_days

WFF = NewZealandTaxBenefitSystem().parameters.gov.ird.working_for_families


def parameter(path):
    return reduce(getattr, path.split("."), WFF)


def first_instant(leaf):
    return min(value.instant_str for value in leaf.values_list)


@pytest.mark.parametrize(
    "path,first",
    [
        ("family_tax_credit_rates.rates.eldest_child", "2021-04-01"),
        ("family_tax_credit_rates.rates.subsequent_child", "2021-04-01"),
        (
            "family_tax_credit_income_test.thresholds.full_payment_threshold",
            "2021-04-01",
        ),
        ("family_tax_credit_income_test.thresholds.abatement_rate", "2021-04-01"),
        ("in_work_tax_credit.rates.base_rate", "2021-04-01"),
        ("in_work_tax_credit.rates.additional_child_rate", "2021-04-01"),
        ("best_start.rates.annual_rate", "2021-04-01"),
        ("best_start.eligibility.max_age_months", "2021-04-01"),
        ("best_start.income_test.threshold", "2021-04-01"),
        ("best_start.income_test.abatement_rate", "2021-04-01"),
        ("family_scheme_income.child_passive_income_exemption", "2021-04-01"),
        ("best_start.eligibility.eligible_by_birth_date", "2018-07-01"),
        ("best_start.income_test.first_year_exempt_by_birth_date", "2018-07-01"),
    ],
)
def test_first_value_date(path, first):
    # Values start with the 2021-22 tax year; birth-date rules start with the
    # 1 July 2018 cohort (section MG 1(1)(d)).
    assert first_instant(parameter(path)) == first


@pytest.mark.parametrize(
    "path,before,old,on,new",
    [
        # Section MD 3(4): 2021 Act s 10, then Orders SL 2022/296, 2023/288, 2025/260.
        (
            "family_tax_credit_rates.rates.eldest_child",
            "2022-03-31",
            5878,
            "2022-04-01",
            6642,
        ),
        (
            "family_tax_credit_rates.rates.eldest_child",
            "2023-03-31",
            6642,
            "2023-04-01",
            7121,
        ),
        (
            "family_tax_credit_rates.rates.eldest_child",
            "2024-03-31",
            7121,
            "2024-04-01",
            7524,
        ),
        (
            "family_tax_credit_rates.rates.eldest_child",
            "2026-03-31",
            7524,
            "2026-04-01",
            7921,
        ),
        (
            "family_tax_credit_rates.rates.subsequent_child",
            "2022-03-31",
            4745,
            "2022-04-01",
            5412,
        ),
        (
            "family_tax_credit_rates.rates.subsequent_child",
            "2023-03-31",
            5412,
            "2023-04-01",
            5802,
        ),
        (
            "family_tax_credit_rates.rates.subsequent_child",
            "2024-03-31",
            5802,
            "2024-04-01",
            6130,
        ),
        (
            "family_tax_credit_rates.rates.subsequent_child",
            "2026-03-31",
            6130,
            "2026-04-01",
            6454,
        ),
        # Section MD 13(3)(a): 2021 Act s 11 (rate), 2025 Act s 7.
        (
            "family_tax_credit_income_test.thresholds.abatement_rate",
            "2022-03-31",
            0.25,
            "2022-04-01",
            0.27,
        ),
        (
            "family_tax_credit_income_test.thresholds.abatement_rate",
            "2026-03-31",
            0.27,
            "2026-04-01",
            0.275,
        ),
        (
            "family_tax_credit_income_test.thresholds.full_payment_threshold",
            "2026-03-31",
            42700,
            "2026-04-01",
            44900,
        ),
        # Section MD 10(3)(a): 2024 Act s 27; 2026 Act s 105(1), then s 105(2).
        ("in_work_tax_credit.rates.base_rate", "2024-07-30", 3770, "2024-07-31", 5070),
        ("in_work_tax_credit.rates.base_rate", "2026-03-31", 5070, "2026-04-01", 7670),
        ("in_work_tax_credit.rates.base_rate", "2027-03-31", 7670, "2027-04-01", 5070),
        # Section MG 2: 2021 Act s 14, then Orders SL 2022/296, 2023/288, 2025/260.
        ("best_start.rates.annual_rate", "2022-03-31", 3120, "2022-04-01", 3388),
        ("best_start.rates.annual_rate", "2023-03-31", 3388, "2023-04-01", 3632),
        ("best_start.rates.annual_rate", "2024-03-31", 3632, "2024-04-01", 3838),
        ("best_start.rates.annual_rate", "2026-03-31", 3838, "2026-04-01", 4041),
    ],
)
def test_value_changes_on_date(path, before, old, on, new):
    leaf = parameter(path)
    assert leaf(before) == pytest.approx(old)
    assert leaf(on) == pytest.approx(new)


ACTS = "https://www.legislation.govt.nz/act/public/"
ORDERS = "https://www.legislation.govt.nz/regulation/public/"
IN_FORCE_2021 = ACTS + "2007/97/en/2021-04-01/sections/"
AS_AT = "in force on 1 April 2021"
FAMILIES_2017 = (
    "as inserted from 1 July 2018 by the Families Package (Income Tax and "
    f"Benefits) Act 2017, section 22, and {AS_AT}"
)
ANNUAL_RATES_2019 = (
    "from 1 July 2018 by the Taxation (Annual Rates for 2018–19, Modernising Tax "
    "Administration, and Remedial Matters) Act 2019, section"
)
REPLACED_2019 = f"as replaced {ANNUAL_RATES_2019} 234(1), and {AS_AT}"
AMENDED_2019 = f"as amended {ANNUAL_RATES_2019} 238, and {AS_AT}"
HARDSHIP_2015 = (
    "as amended by the Taxation (Support for Children in Hardship) Act 2015, "
    f"section 4, and {AS_AT}"
)
REMEDIAL_2011 = (
    "as substituted with effect from 1 April 2011 by the Taxation (Tax "
    f"Administration and Remedial Matters) Act 2011, section 107(2), and {AS_AT}"
)
ANNUAL_RATES_2026 = (
    "Taxation (Annual Rates for 2025–26, Compliance Simplification, and Remedial "
    "Measures) Act 2026, "
)


def in_force_2021(provision, page, history):
    title = f"Income Tax Act 2007, section {provision}, {history}"
    return title, f"{IN_FORCE_2021}{page}/"


def covid_2021(section, page="2021/52/en/latest/"):
    title = "Taxation (COVID-19 Support Payments and Working for Families Tax Credits)"
    return f"{title} Act 2021, section {section}", ACTS + page


def order(year, number, clause, page="whole.html", revoked=""):
    title = f"Income Tax (Tax Credit) Order {year} (SL {year}/{number}), clause "
    return f"{title}{clause}{revoked}", f"{ORDERS}{year}/0{number}/latest/{page}"


def budget(year, provision):
    number = {2024: 19, 2025: 26}[year]
    title = f"Taxation (Budget Measures) Act {year}, section {provision}"
    return title, f"{ACTS}{year}/{number}/en/latest/"


REVOKED_2023 = " (revoked from 1 April 2024 by SL 2023/288, clause 6)"
FTC_2022 = covid_2021(10, "2021/0052/latest/LMS602695.html")
FTC_2023 = order(2022, 296, 4, "LMS782500.html", REVOKED_2023)
FTC_2024 = order(2023, 288, 4)
FTC_2026 = order(2025, 260, 4)
MF_4K = (
    "Income Tax Act 2007, section MF 4K (instalments from 31 July 2024 to 31 "
    "March 2025)",
    ACTS + "2007/0097/latest/LMS967342.html",
)
COHORT_2026 = " (children born on or after 1 April 2026 are abated from birth)"
# Each parameter row's date, and the title and address of each source it cites.
SOURCES = {
    "family_tax_credit_rates.rates.eldest_child": [
        ("2021-04-01", in_force_2021("MD 3(4)(a)", "DLM1518515", REPLACED_2019)),
        ("2022-04-01", FTC_2022),
        ("2023-04-01", FTC_2023),
        ("2024-04-01", FTC_2024),
        ("2026-04-01", FTC_2026),
    ],
    "family_tax_credit_rates.rates.subsequent_child": [
        ("2021-04-01", in_force_2021("MD 3(4)(b)", "DLM1518515", REPLACED_2019)),
        ("2022-04-01", FTC_2022),
        ("2023-04-01", FTC_2023),
        ("2024-04-01", FTC_2024),
        ("2026-04-01", FTC_2026),
    ],
    "family_tax_credit_income_test.thresholds.full_payment_threshold": [
        ("2021-04-01", in_force_2021("MD 13(3)(a)", "DLM1518553", AMENDED_2019)),
        ("2026-04-01", budget(2025, 7)),
    ],
    "family_tax_credit_income_test.thresholds.abatement_rate": [
        ("2021-04-01", in_force_2021("MD 13(3)(a)", "DLM1518553", AMENDED_2019)),
        ("2022-04-01", covid_2021(11)),
        ("2026-04-01", budget(2025, 7)),
    ],
    "in_work_tax_credit.rates.base_rate": [
        ("2021-04-01", in_force_2021("MD 10(3)(a)", "DLM1518534", HARDSHIP_2015)),
        ("2024-07-31", budget(2024, 27), MF_4K),
        (
            "2026-04-01",
            (f"{ANNUAL_RATES_2026}section 105(1)", ACTS + "2026/8/en/latest/"),
        ),
        (
            "2027-04-01",
            (
                f"{ANNUAL_RATES_2026}sections 2(43)–(44) and 105(2)",
                ACTS + "2026/8/en/latest/",
            ),
        ),
    ],
    "in_work_tax_credit.rates.additional_child_rate": [
        ("2021-04-01", in_force_2021("MD 10(3)(b)", "DLM1518534", AS_AT)),
    ],
    "best_start.rates.annual_rate": [
        ("2021-04-01", in_force_2021("MG 2", "LMS63785", FAMILIES_2017)),
        ("2022-04-01", covid_2021(14)),
        ("2023-04-01", order(2022, 296, 6, revoked=REVOKED_2023)),
        ("2024-04-01", order(2023, 288, 5)),
        ("2026-04-01", order(2025, 260, 6)),
    ],
    "best_start.eligibility.max_age_months": [
        ("2021-04-01", in_force_2021("MG 1(1)(c)", "LMS63782", FAMILIES_2017)),
    ],
    "best_start.eligibility.eligible_by_birth_date": [
        ("2018-07-01", in_force_2021("MG 1(1)(d)", "LMS63782", FAMILIES_2017)),
    ],
    "best_start.income_test.threshold": [
        ("2021-04-01", in_force_2021("MG 3(2)(a)", "LMS63788", FAMILIES_2017)),
    ],
    "best_start.income_test.abatement_rate": [
        ("2021-04-01", in_force_2021("MG 3(2)(a)", "LMS63788", FAMILIES_2017)),
    ],
    "best_start.income_test.first_year_exempt_by_birth_date": [
        ("2018-07-01", in_force_2021("MG 3(2)(b)(i)", "LMS63788", FAMILIES_2017)),
        ("2026-04-01", budget(2025, f"8{COHORT_2026}")),
    ],
    "family_scheme_income.child_passive_income_exemption": [
        ("2021-04-01", in_force_2021("MB 11(2)", "DLM3661995", REMEDIAL_2011)),
    ],
    "minimum_family_tax_credit.prescribed_amount": [
        (
            "2021-04-01",
            (
                "Taxation (Annual Rates for 2020-21, Feasibility Expenditure, and Remedial Matters) Act 2021, s 10(1)",
                ACTS + "2021/1/en/latest/",
            ),
        ),
        (
            "2021-07-01",
            (
                "Taxation (Budget 2021 and Remedial Measures) Act 2021, s 4",
                ACTS + "2021/19/en/latest/",
            ),
        ),
        (
            "2022-04-01",
            (
                "Taxation (Annual Rates for 2021-22, GST, and Remedial Matters) Act 2022, s 12(1)",
                ACTS + "2021/52/en/latest/",
            ),
        ),
        (
            "2023-04-01",
            (
                "Income Tax (Minimum Family Tax Credit) Order 2022 (SL 2022/296), cl 5(1)",
                "https://www.legislation.govt.nz/regulation/public/2022/296/en/latest/",
            ),
        ),
        (
            "2024-04-01",
            (
                "Taxation (Annual Rates for 2023-24, Multinational Tax, and Remedial Matters) Act 2024, s 10(1)",
                ACTS + "2024/3/en/latest/",
            ),
        ),
        (
            "2024-07-31",
            (
                "Taxation (Budget Measures) Act 2024, s 28",
                ACTS + "2024/19/en/latest/",
            ),
        ),
        (
            "2026-04-01",
            (
                "Income Tax (Tax Credit) Order 2025 (SL 2025/260), cl 5(1)",
                "https://www.legislation.govt.nz/regulation/public/2025/260/en/latest/",
            ),
        ),
    ],
    "minimum_family_tax_credit.full_time_hours.single": [
        (
            "2021-04-01",
            (
                "Income Tax Act 2007, s MA 7(1)(a)",
                ACTS + "2007/97/en/latest/parts/DLM1518405/#DLM1518419",
            ),
        ),
    ],
    "minimum_family_tax_credit.full_time_hours.couple": [
        (
            "2021-04-01",
            (
                "Income Tax Act 2007, s MA 7(1)(b)",
                ACTS + "2007/97/en/latest/parts/DLM1518405/#DLM1518419",
            ),
        ),
    ],
}


PARAMETERS = Path(__file__).resolve().parents[1] / "parameters"


@pytest.mark.parametrize(
    "path", sorted(PARAMETERS.rglob("*.yaml")), ids=lambda path: path.name
)
def test_each_parameter_file_is_ascii(path):
    # Core opens parameter files in the platform's encoding, which on Windows
    # is not UTF-8, so other characters are written as YAML escapes.
    path.read_bytes().decode("ascii")


@pytest.mark.parametrize("path", SOURCES)
def test_each_row_cites_its_source(path):
    rows = sorted(parameter(path).values_list, key=lambda row: row.instant_str)
    cited = [
        (
            row.instant_str,
            *(
                (source["title"], source["href"])
                for source in row.metadata["reference"]
            ),
        )
        for row in rows
    ]
    assert cited == SOURCES[path]


def test_every_parameter_is_checked():
    leaves = {
        leaf.name.removeprefix("gov.ird.working_for_families.")
        for leaf in WFF.get_descendants()
        if hasattr(leaf, "values_list")
    }
    assert leaves == set(SOURCES)
    assert sum(len(rows) for rows in SOURCES.values()) == 41


def test_the_best_start_cohort_description_names_the_due_date():
    cohort = parameter("best_start.eligibility.eligible_by_birth_date")
    assert "child_due_date" in cohort.description


def test_best_start_birth_date_rules():
    eligible = parameter("best_start.eligibility.eligible_by_birth_date")
    exempt = parameter("best_start.income_test.first_year_exempt_by_birth_date")
    # Section MG 1(1)(d): born on or after 1 July 2018.
    assert eligible("2018-06-30") is None
    assert eligible("2018-07-01")
    # Section MG 3(2)(b)(i), as amended by the 2025 Act s 8.
    assert exempt("2026-03-31")
    assert not exempt("2026-04-01")


def test_a_bare_year_is_the_tax_year_ending_that_march():
    assert [str(day) for day in tax_year(make_period("2025"))] == [
        "2024-04-01",
        "2025-04-01",
    ]


@pytest.mark.parametrize(
    "label", ["year:2024-04", "year:2024-05", "year:2024-07", "day:2025-01-02"]
)
def test_periods_that_do_not_start_on_1_january_raise(label):
    with pytest.raises(ValueError):
        tax_year(make_period(label))


def test_tax_years_before_2021_22_raise():
    days = tax_year_days(make_period("2021"))
    with pytest.raises(ValueError):
        daily_values(parameter("family_tax_credit_rates.rates.eldest_child"), days)


def _two_children(period):
    return {
        "people": {
            "parent": {"age": {period: 35}, "employment_income": {period: 30_000}},
            "child1": {"age": {period: 8}},
            "child2": {"age": {period: 12}},
        },
        "tax_units": {
            "unit": {"primaries": ["parent"], "dependents": ["child1", "child2"]}
        },
        "benefit_units": {
            "bu": {"adults": ["parent"], "children": ["child1", "child2"]}
        },
        "families": {
            "family": {"parents": ["parent"], "children": ["child1", "child2"]}
        },
        "households": {"hh": {"members": ["parent", "child1", "child2"]}},
    }


def test_reform_dated_1_january_changes_the_last_90_days():
    system = NewZealandTaxBenefitSystem()
    rates = system.parameters.gov.ird.working_for_families.family_tax_credit_rates.rates
    rates.eldest_child.update(start="2025-01-01", value=8_524)
    simulation = Simulation(tax_benefit_system=system, situation=_two_children("2025"))
    # 1 January to 31 March 2025 are the last 90 days of tax year 2024-25.
    ftc = simulation.calculate("family_tax_credit", "2025")[0]
    assert ftc == pytest.approx(7_524 + 6_130 + 1_000 * 90 / 365, abs=0.001)


CREDITS = ["family_tax_credit", "in_work_tax_credit", "best_start"]


def _with_toddler(period):
    """Return the two-child family with the younger child aged 2."""
    situation = _two_children(period)
    situation["people"]["child2"] = {"age": {period: 2}}
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(), situation=situation
    )


def test_a_year_from_1_january_gives_the_bare_years_credits():
    simulation = _with_toddler("2027")
    for name in CREDITS:
        bare = simulation.calculate(name, "2027")[0]
        assert simulation.calculate(name, "year:2027-01-01")[0] == bare, name


def test_a_month_gives_a_twelfth_of_its_years_credits():
    simulation = _with_toddler("2027")
    # The family gets $14,375 Family Tax Credit, $7,670 In-Work Tax Credit and
    # $4,041 Best Start, which is $336.75 a month.
    for name, year in zip(CREDITS, [14_375, 7_670, 4_041]):
        month = simulation.calculate(name, "2027-05")[0]
        assert month == pytest.approx(year / 12, abs=0.001), name


@pytest.mark.parametrize("period", ["year:2026-04", "year:2027-01-02"])
def test_a_year_from_another_day_raises_for_each_credit(period):
    simulation = _with_toddler("2027")
    for name in CREDITS:
        with pytest.raises(ValueError, match="years that start on 1 January"):
            simulation.calculate(name, period)

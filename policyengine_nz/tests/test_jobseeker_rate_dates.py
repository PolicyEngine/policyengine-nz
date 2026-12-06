"""Pin the dates and sources of the Jobseeker Support rates and income tests.

The YAML tests read the rates on 1 January of each period. These tests read
each rate on the day it starts and on the day before the next increase, so
they fail if someone moves a date or changes a source.
"""

import pytest

from policyengine_nz.system import NewZealandTaxBenefitSystem

SYSTEM = NewZealandTaxBenefitSystem()
JOBSEEKER = SYSTEM.parameters.gov.msd.jobseeker
RATES = JOBSEEKER.payment_rates.rates
SUPPLEMENTS = JOBSEEKER.payment_rates.supplements
INCOME_TESTS = JOBSEEKER.income_test

ACT_SCHEDULE_4 = (
    "https://www.legislation.govt.nz/act/public/2018/32/en/latest/sections/LMS118447/"
)

# Weekly amounts from 1 April 2022 to 1 April 2026, Schedule 4 Part 1 clause 1.
YEARS = [2022, 2023, 2024, 2025, 2026]
WEEKLY_RATES = {
    "single_under_20_living_with_parent": (
        "clause 1(a)",
        [233.75, 250.63, 262.30, 268.13, 276.46],
    ),
    "single_18_24": ("clause 1(b)", [274.37, 294.18, 307.87, 314.72, 324.50]),
    "single_2013_transfer": ("clause 1(c)", [325.12, 348.59, 364.82, 372.93, 384.52]),
    "single_25_plus": ("clause 1(d)", [315.00, 337.74, 353.46, 361.32, 372.55]),
    "single_youngest_child_14_or_over": (
        "clause 1(e)",
        [440.96, 472.79, 494.80, 505.80, 521.52],
    ),
    "sole_parent": ("clause 1(f)", [440.96, 472.79, 494.80, 505.80, 521.52]),
    "couple_one_eligible": (
        "clause 1(g)(i)",
        [268.00, 287.35, 300.73, 307.42, 316.97],
    ),
    "partnered_with_children": (
        "clause 1(g)(ii)",
        [283.00, 303.43, 317.55, 324.61, 334.70],
    ),
    "partner_on_super": ("clause 1(h)(i)", [268.00, 287.35, 300.73, 307.42, 316.97]),
    "partner_on_super_with_children": (
        "clause 1(h)(ii)",
        [283.00, 303.43, 317.55, 324.61, 334.70],
    ),
    "couple_both_eligible": (
        "clause 1(j)(i)",
        [536.00, 574.70, 601.46, 614.84, 633.94],
    ),
    "couple_with_children": (
        "clause 1(j)(ii)",
        [566.00, 606.86, 635.10, 649.22, 669.40],
    ),
    "partner_ineligible": (
        "clause 3(i)",
        [268.00, 287.35, 300.73, 307.42, 316.97],
    ),
    "partner_ineligible_with_children": (
        "clause 3(ii)",
        [283.00, 303.43, 317.55, 324.61, 334.70],
    ),
}

SUPPLEMENT_RATES = {
    "housekeeper_increase_maximum": (
        "clause 2",
        [268.00, 287.35, 300.73, 307.42, 316.97],
    ),
}

ORDER = "Social Security (Rates of Benefits and Allowances) Order"
LEGISLATION = "https://www.legislation.govt.nz/secondary-legislation/pco-drafted"
TWO_STEPS = "clause 8(1) and Schedule 2 Part 1 (after clause 5 and Schedule 1 Part 1)"
ONE_STEP = "clause 5 and Schedule 1 Part 1"
# The Order, its clauses and its page for each year.
ORDERS = {
    2022: (TWO_STEPS, "2022/28/en/latest/sections/LMS645845/"),
    2023: (TWO_STEPS, "2023/38/en/latest/sections/LMS821586/"),
    2024: (ONE_STEP, "2024/11/en/latest/sections/LMS937569/"),
    2025: (ONE_STEP, "2025/9/en/latest/sections/LMS1025771/"),
    2026: (ONE_STEP, "2026/36/en/latest/sections/LMS1574007/"),
}


def order_reference(year):
    clauses, page = ORDERS[year]
    return {
        "title": f"{ORDER} {year}, {clauses}",
        "href": f"{LEGISLATION}/{page}",
    }


INCOME_TEST_ORDER = {
    "title": (
        "Social Security (Definitions of Income Test 1, Income Test 2, Income Test "
        "3, and Income Test 4) Order 2021, clause 3"
    ),
    "href": f"{LEGISLATION}/2021/16/en/latest/",
}
# Thresholds and reductions per dollar of weekly income, from 1 April 2021.
INCOME_TEST_SCALES = {
    "income_test_1": ("Income Test 1", "DLM6784552", [(0, 0), (160, 0.3), (250, 0.7)]),
    "income_test_3": ("Income Test 3", "DLM6784556", [(0, 0), (160, 0.7)]),
    "income_test_4": ("Income Test 4", "DLM6784558", [(0, 0), (160, 0.35)]),
}


def first_instant(parameter):
    return min(value.instant_str for value in parameter.values_list)


@pytest.mark.parametrize("name", sorted(WEEKLY_RATES))
def test_rate_starts_1_april_2022_and_changes_each_1_april(name):
    parameter = getattr(RATES, name)
    _, amounts = WEEKLY_RATES[name]
    assert first_instant(parameter) == "2022-04-01"
    for year, amount in zip(YEARS, amounts):
        assert parameter(f"{year}-04-01") == pytest.approx(amount)
        assert parameter(f"{year + 1}-03-31") == pytest.approx(amount)


@pytest.mark.parametrize("name", sorted(WEEKLY_RATES))
def test_rate_cites_its_clause(name):
    clause, _ = WEEKLY_RATES[name]
    assert getattr(RATES, name).metadata["reference"] == [
        {
            "title": f"Social Security Act 2018, Schedule 4 Part 1 {clause}",
            "href": ACT_SCHEDULE_4,
        }
    ]


@pytest.mark.parametrize("name", sorted(WEEKLY_RATES))
def test_each_rate_cites_its_order(name):
    values = {value.instant_str: value for value in getattr(RATES, name).values_list}
    assert sorted(values) == [f"{year}-04-01" for year in YEARS]
    for year in YEARS:
        references = values[f"{year}-04-01"].metadata["reference"]
        assert references == [order_reference(year)]


@pytest.mark.parametrize("name", sorted(INCOME_TEST_SCALES))
def test_income_test_scale(name):
    scale = getattr(INCOME_TESTS, name)
    label, anchor, brackets = INCOME_TEST_SCALES[name]
    assert scale.metadata["reference"] == [
        {
            "title": f"Social Security Act 2018, Schedule 2, definition of {label}",
            "href": f"https://www.legislation.govt.nz/act/public/2018/0032/latest/{anchor}.html",
        }
    ]
    assert len(scale.brackets) == len(brackets)
    for bracket, (threshold, rate) in zip(scale.brackets, brackets):
        # Each threshold and rate has one row, so no date in between changes it.
        for parameter in (bracket.threshold, bracket.rate):
            rows = [value.instant_str for value in parameter.values_list]
            assert rows == ["2021-04-01"]
        for instant in ["2021-04-01", "2027-03-31"]:
            assert bracket.threshold(instant) == threshold
            assert bracket.rate(instant) == pytest.approx(rate)
        if threshold:
            (value,) = bracket.threshold.values_list
            assert value.metadata["reference"] == [INCOME_TEST_ORDER]


def test_clause_1_formula_starts_1_april_2022():
    variable = SYSTEM.variables["jobseeker_support"]
    assert variable.get_formula("2022-04-01") is not variable.get_formula("2022-03-31")
    assert variable.get_formula("2022-04-01") is variable.get_formula("2027-03-31")


@pytest.mark.parametrize("name", sorted(SUPPLEMENT_RATES))
def test_supplement_rate_dates_and_sources(name):
    parameter = getattr(SUPPLEMENTS, name)
    clause, amounts = SUPPLEMENT_RATES[name]
    assert first_instant(parameter) == "2022-04-01"
    assert parameter.metadata["reference"] == [
        {
            "title": f"Social Security Act 2018, Schedule 4 Part 1 {clause}",
            "href": ACT_SCHEDULE_4,
        }
    ]
    values = {value.instant_str: value for value in parameter.values_list}
    assert sorted(values) == [f"{year}-04-01" for year in YEARS]
    for year, amount in zip(YEARS, amounts):
        assert parameter(f"{year}-04-01") == pytest.approx(amount)
        assert parameter(f"{year + 1}-03-31") == pytest.approx(amount)
        assert values[f"{year}-04-01"].metadata["reference"] == [order_reference(year)]

# PolicyEngine New Zealand

[![Test](https://github.com/PolicyEngine/policyengine-nz/actions/workflows/test.yml/badge.svg)](https://github.com/PolicyEngine/policyengine-nz/actions/workflows/test.yml)

PolicyEngine New Zealand is a microsimulation model for New Zealand's tax and benefit system. It enables users to calculate the effects of taxes and benefits on households, and to simulate the impacts of policy reforms.

## Features

- **Tax**: income tax on earnings, investment income, NZ Superannuation, Jobseeker Support, Sole Parent Support, Supported Living Payment, Youth Payment and Young Parent Payment; the independent earner tax credit; the donation tax credit and the payroll donation credit; the FamilyBoost childcare tax credit; New Zealand-based student loan repayments; and the ACC Earners' Levy
- **Working for Families**: Family Tax Credit, In-Work Tax Credit, Best Start, Minimum Family Tax Credit
- **Benefits**: annualised Jobseeker Support and Sole Parent Support net of tax, for a supplied recipient and supplied weekly assessable income, including a linked partner's share of a Jobseeker Support couple rate; annualised Supported Living Payment net of tax from 1 April 2026, for a supplied recipient, with the extra payment for blind people who work kept apart and treated as tax free; the basic Youth Payment and Young Parent Payment net of tax, for a supplied grant and weeks; annualised gross NZ Superannuation for a supplied recipient, including the hospital, long-term residential care and saved couple rates; the annualised payable Accommodation Supplement, after the income reduction and rounding, with its cash assets test; and the Winter Energy Payment
- **Disability**: Disability Allowance, for costs that the caller supplies and after its weekly income test, and Child Disability Allowance
- **Paid parental leave**: the gross payment for up to 26 weeks, for employees and self-employed people, from the weeks and weekly pay supplied for each parent; the model counts it only in the income test of the Youth Payment and Young Parent Payment, and doesn't yet tax it
- **Council rates**: the rates rebate for homeowners with a low income
- **Retirement savings**: KiwiSaver employee deductions, compulsory employer contributions (before ESCT), and annual government contributions (member tax credit)
- **Care of another person's child**: annualised Orphan's Benefit and Unsupported Child's Benefit basic rates, for a supplied grant
- **Parameters that no formula uses yet**: the GST rate

## Quick Start

The package is not on PyPI. Install it from GitHub:

```bash
pip install git+https://github.com/PolicyEngine/policyengine-nz.git
```

```python
from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_core import Simulation

# Create system
system = NewZealandTaxBenefitSystem()

# Define a household
situation = {
    "people": {
        "person": {
            "employment_income": {"2025": 50000},
            "age": {"2025": 30}
        }
    }
}

# Run simulation
sim = Simulation(situation=situation, tax_benefit_system=system)
income_tax = sim.calculate("income_tax", "2025")
acc_levy = sim.calculate("acc_earners_levy", "2025")

print(f"Income tax: ${income_tax[0]:,.2f}")
print(f"ACC levy: ${acc_levy[0]:,.2f}")
```

## System Coverage

### Tax System (Inland Revenue Department)
- **Personal income tax**: the progressive schedule for each tax year from 2021-22 (period `2022`). To 2023-24, rates of 10.5%, 17.5%, 30%, 33% and 39% start at $0, $14,000, $48,000, $70,000 and $180,000. From 2025-26, the same rates start at $0, $15,600, $53,500, $78,100 and $180,000, and 2024-25 uses the composite schedule that the Taxation (Budget Measures) Act 2024 sets for the year of the change. The tax applies to employment, self-employment and investment income from 2021-22, and from the 2022-23 tax year (period `2023`) also to gross NZ Superannuation, and to Jobseeker Support, Sole Parent Support, Supported Living Payment, Youth Payment and Young Parent Payment with the income tax that the model assumes MSD pays on each (`jobseeker_support_tax`, `sole_parent_support_tax`, `supported_living_payment_tax`, `youth_payment_tax`, `young_parent_payment_tax`). The model assumes MSD pays that tax to Inland Revenue on top of the benefit, as section 350(2) of the Social Security Act 2018 allows, so it does not come out of the benefit, and estimates it from the benefit alone. `income_tax` is the year's liability on all the modelled income before credits. `income_tax - jobseeker_support_tax - sole_parent_support_tax - supported_living_payment_tax - youth_payment_tax - young_parent_payment_tax` is the balance after MSD's payments, which is negative when a loss brings the liability below them.
- **Independent earner tax credit** (section LC 13, with sections LC 14 and LC 15 for 2024-25), from the 2022-23 tax year. `income_tax_after_credits` subtracts it and the payroll donation credit from `income_tax`, never below zero.
- **FamilyBoost** (subpart MH): the childcare tax credit on licensed early childhood education fees, summed over the four quarters of the tax year, from 1 July 2024.
- **Student loan repayments**: payroll deductions and the end-of-year repayment obligation for a New Zealand-based borrower, from 1 April 2022.
- **ACC Earners' Levy** on liable employee earnings, capped by tax year: an annual estimate at the GST-inclusive rate Inland Revenue publishes. It does not compute PAYE deductions pay by pay. A bare year uses the rate and cap in force on 1 January of that year, so `2025` uses those of the tax year from April 2024 to March 2025.
- **Donation tax credits** (subpart LD): the refundable donation tax credit on gifts up to taxable income and, from 1 April 2027, up to $100,000; and the payroll donation credit on gifts from pay. Of the two, `income_tax_after_credits` subtracts only the payroll donation credit. Split a shared receipt between partners before you enter it. The amounts are not cut to the cent.
- **GST**: the model stores the 15% rate as a parameter and does not calculate GST.

### Working for Families (Inland Revenue Department)
- **Family Tax Credit**: $7,921 a year for the eldest child and $6,454 for each other child (2026-27), abated with the In-Work Tax Credit at 27.5% of family income over $44,900
- **In-Work Tax Credit**: $7,670 a year for working families with up to three children (2026-27), returning to $5,070 from 2027-28, plus $780 for each further child
- **Best Start**: $4,041 a year for each child under 3 (2026-27), abated at 21% of family income over $79,000; children born before 1 April 2026 are not abated in their first year
- **Minimum Family Tax Credit** (sections ME 1 to ME 3): tops up net family scheme income to the prescribed amount for each qualifying full-time week, from the 2022-23 tax year

Working for Families credits are calculated for the tax year that ends in March of the period year: `2025` covers 1 April 2024 to 31 March 2025. Declare `families` with `parents` and `children`, and set each person's `age`. Without `families`, or in a family with no `children`, members under 16 count as children and older members count as caregivers whose income counts toward family income. Set `child_birth_date` for exact part-year amounts; otherwise a child, or a caregiver who turns 16 in the year, is taken as born on 1 October of the birth year implied by their age at 31 March. Set `wff_child_last_day` to a person's last day as a dependent child when that comes before their 18th birthday, or before 31 December of that year for an 18-year-old with `wff_qualifying_18_year_old` set, and `in_work_tax_credit_first_day` or `in_work_tax_credit_last_day` when a family works, or is off a main benefit, for part of the year. Request each credit for a year that starts on 1 January, such as `2027` or `year:2027-01-01`; a year that starts in another month raises an error. Core answers a request for a month, such as `2027-05`, with a twelfth of that period year's credit. The credits count children from these inputs, so setting `num_children` or `is_child` changes no credit.

```python
situation = {
    "people": {
        "parent": {"employment_income": {"2027": 40000}, "age": {"2027": 35}},
        "child": {"age": {"2027": 2}},
    },
    "families": {"family": {"parents": ["parent"], "children": ["child"]}},
}
sim = Simulation(situation=situation, tax_benefit_system=system)
sim.calculate("family_tax_credit", "2027")  # 7,921
```

### Paid Parental Leave (Inland Revenue Department)
- **Paid Parental Leave** (Parental Leave and Employment Protection Act 1987, Part 7A): the gross payment in the tax year for each parent that `paid_parental_leave_eligible` marks, up to 26 weeks and $811.05 a week from 1 July 2026, from the 2023-24 tax year (period `2024`). Supply each parent's own weeks and weekly pay before the leave. The income test of the Youth Payment and Young Parent Payment counts it. The model doesn't yet tax the payment or count it in Working for Families, student loan repayments or any other payment, and it leaves out preterm baby payments.

### Social Security Benefits (Work and Income)
- **Jobseeker Support**: $372.55 a week after tax from 1 April 2026 for a single person aged 25 or over without dependent children who falls outside clause 1(c), which covers some people moved to Jobseeker Support on 15 July 2013 under the Social Security Act 1964's transitional provisions (the clause 1(d) rate), before the income test (period `2027` reads the rates for April 2026 to March 2027), subject to the full-time work test of 30 hours a week
- **Sole Parent Support** (sections 29 to 33, Schedule 4 Part 2): the annualised weekly rate net of tax for a person that `receiving_sole_parent_support` marks as a recipient, after Income Test 1 and the childcare earnings disregard
- **Supported Living Payment** (sections 34 to 42, Schedule 4 Part 3): the annualised weekly rate net of tax from 1 April 2026 for a person that `receiving_supported_living_payment` marks as a recipient, after the income test, including the rates for a couple with a partner in long-term residential care; and, apart from it, the extra payment for blind people who work
- **Youth Payment and Young Parent Payment** (sections 49, 54, 56 and 61, Schedule 4 Part 6), from 1 April 2026 (period `2027`): the basic weekly rate net of tax, after the income test in whole dollars, for a person that `receiving_youth_payment` or `receiving_young_parent_payment` marks as a recipient. `youth_payment_weeks_payable` gives the weeks for part of a year, and is needed for a person older than 17 or 19. The three extra payments of $10 a week are left out
- **New Zealand Superannuation**: the annualised gross rate, from age 65, for a person that `receiving_nz_super` marks as a recipient, including the section 19 hospital rates, the sections 17 and 18 long-term residential care rates and the Schedule 1 Part 2 saved couple rates
- **Accommodation Supplement**: the annualised payable amount, after the regulation 18 income reduction and rounding up to the complete dollar under regulation 19, for an applicant who meets the cash assets test; it assumes the other eligibility requirements are met
- **Winter Energy Payment** (sections 70 to 75 and 220, Schedule 4 Part 8): the tax-free winter-period amount for an entitled person
- **Disability Allowance** (sections 84 to 88): a person's supplied disability costs, after insurance and other help, up to $82.85 a week from 1 April 2026 (period `2027`), for a person whose income is below the Schedule 5 Part 3 limit or who has a main benefit
- **Child Disability Allowance** (sections 78 to 83): $62.43 a week from 1 April 2026 for each qualifying child that the caller supplies, with no income test

### Care of Another Person's Child (Work and Income)
- **Orphan's Benefit** (sections 43 to 45, Schedule 4 Part 4) and **Unsupported Child's Benefit** (sections 46 to 48, Schedule 4 Part 5): the tax-free annualised basic rate, from period `2027`, for a child that `receiving_orphans_benefit` or `receiving_unsupported_childs_benefit` marks for that year. The weekly rate from 1 April 2026 is $301.53 under age 5, $303.62 from 5 to 9, $327.16 from 10 to 13 and $350.58 from 14. The yearly amount falls by $1 for each complete dollar of the child's yearly income, other than their own earnings, above half of the yearly rate. The clothing, holiday and birthday allowances are left out. A child for whom the model pays one of these benefits does not count for the Family Tax Credit, the Minimum Family Tax Credit, Jobseeker Support rates, or the rates and caps of the Accommodation Supplement

### Council Rates (Department of Internal Affairs)
- **Rates rebate** (Rates Rebate Act 1973, section 3): up to $830 for the rating year from July 2026 to June 2027 (period `2027`), for a homeowner whose income in the tax year before is low enough. The model starts with the rating year from July 2024. Enter the income and the ages of the year before too, or the total in `rates_rebate_household_income_override`.

### Retirement Savings
- **KiwiSaver**: calculates annual employee payroll deductions (`kiwisaver_employee_contribution`), compulsory employer contributions (`kiwisaver_employer_contribution`), and government contributions / member tax credit (`kiwisaver_government_contribution`), including the Budget 2025 phase-in (3.5% from 1 April 2026, 4% from 1 April 2028, subpart 3B 3% temporary rate reduction, 25% match up to $260.72, and the $180,000 taxable-income cap from 1 July 2025).

## Data Sources

All parameters are sourced from official New Zealand government websites:
- [Inland Revenue Department (IRD)](https://www.ird.govt.nz/)
- [Work and Income](https://www.workandincome.govt.nz/)
- [Ministry of Social Development](https://www.msd.govt.nz/)
- [New Zealand Treasury](https://www.treasury.govt.nz/)
- [New Zealand Legislation](https://www.legislation.govt.nz/)

## Development

```bash
git clone https://github.com/PolicyEngine/policyengine-nz.git
cd policyengine-nz
make install
make test
```

## Documentation

Full documentation is available at [policyengine.org/nz/api](https://policyengine.org/nz/api)

## Contributing

We welcome contributions! Please see our [developer guide](https://policyengine.org/nz/api/developer-guide) for more information.

## License

PolicyEngine New Zealand is licensed under the [AGPL-3.0 License](LICENSE).

## Acknowledgments

This project builds on the work of New Zealand Treasury's TAWA microsimulation model and other open source tax-benefit modeling efforts. We acknowledge the valuable research and data provided by:

- New Zealand Treasury Analytics & Insights team
- Statistics New Zealand
- Parliamentary Budget Office research
- Academic researchers in tax and social policy

Special thanks to the broader PolicyEngine community and OpenFisca ecosystem for providing the technical foundation for this work.
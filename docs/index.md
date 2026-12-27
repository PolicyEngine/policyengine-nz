# PolicyEngine New Zealand

PolicyEngine New Zealand is a microsimulation model for New Zealand's tax and benefit system. It enables users to calculate the effects of taxes and benefits on households, and to simulate the impacts of policy reforms.

## Model coverage

### Calculations

- Personal income tax before credits, using the progressive schedule for the tax year, from the 2021-22 tax year on employment, self-employment and investment income, and from the 2022-23 tax year also on gross NZ Superannuation, and on Jobseeker Support, Sole Parent Support, Supported Living Payment, Youth Payment and Young Parent Payment with the income tax that the model assumes MSD pays on each.
- Independent earner tax credit, donation tax credit and payroll donation credit, and income tax after the independent earner and payroll donation credits.
- FamilyBoost childcare tax credit on licensed early childhood education fees.
- New Zealand-based student loan repayments.
- Estimated ACC Earners' Levy on liable employee earnings, using the tax year's rate and cap.
- Working for Families tax credits (Family Tax Credit, In-Work Tax Credit, Best Start, and the Minimum Family Tax Credit). Before abatement, the formulas pay the Family Tax Credit and Best Start for each eligible day and the In-Work Tax Credit for each whole week of eligible days. They leave out, among other rules, shared care, the principal caregiver and residence tests, protected months, and changes in caregivers' relationships during the year. They spread a family's annual income evenly through the tax year. From 1 April 2022 the default family scheme income includes NZ Superannuation, Jobseeker Support, Sole Parent Support, Supported Living Payment, Youth Payment and Young Parent Payment, with the income tax the model assumes MSD pays on each benefit.
- Jobseeker Support and Sole Parent Support payment amounts, net of tax, for a supplied recipient.
- Supported Living Payment amounts from 1 April 2026, net of tax, for a supplied recipient, and the extra payment for blind people who work, treated as tax free.
- Basic Youth Payment and Young Parent Payment amounts from 1 April 2026, net of tax, for a supplied grant and weeks. The three extra payments of $10 a week are left out.
- Annualised gross New Zealand Superannuation for an assessed recipient, including hospital, long-term residential care and saved couple rates.
- Payable Accommodation Supplement, after the income reduction and rounding, for an applicant who meets the cash assets test.
- Winter Energy Payment.
- Disability Allowance, for supplied disability costs and after its weekly income test, and Child Disability Allowance, for a supplied number of qualifying children, both from the 2026-27 tax year.
- Gross Paid Parental Leave for a supplied eligible parent, from their own weeks and weekly pay, from the 2023-24 tax year. The income test of the Youth Payment and Young Parent Payment counts it. The model doesn't yet tax it or count it in Working for Families or any other payment.
- Rates rebate for homeowners with a low income, from the rating year that starts in July 2024.
- KiwiSaver employee, compulsory employer and government contributions.

The model also covers two benefits for people who care for another person's child, the Orphan's Benefit and the Unsupported Child's Benefit: the basic rates after the child's income, for a supplied grant, from the 2026-27 tax year.

### Parameters

- Standard Goods and Services Tax (GST) rate of 15%.

## Getting Started

```bash
pip install git+https://github.com/PolicyEngine/policyengine-nz.git
```

This example calculates income tax for the tax year ending 31 March 2025.

```python
from policyengine_core import Simulation
from policyengine_nz import NewZealandTaxBenefitSystem

# Create a tax and benefit system
system = NewZealandTaxBenefitSystem()

# Define a situation
situation = {
    "people": {
        "person": {
            "employment_income": {"2025": 50000},
            "age": {"2025": 30}
        }
    }
}

# Calculate income tax
sim = Simulation(situation=situation, tax_benefit_system=system)
income_tax = sim.calculate("income_tax", "2025")
print(f"Income tax: ${income_tax[0]:,.2f}")
```

## Official Data Sources

This model is built using official New Zealand government sources:
- [Inland Revenue Department (IRD)](https://www.ird.govt.nz/) - Tax rates, Working for Families, KiwiSaver
- [Work and Income](https://www.workandincome.govt.nz/) - Benefit rates and eligibility  
- [Ministry of Social Development](https://www.msd.govt.nz/) - Social policy framework
- [New Zealand Treasury](https://www.treasury.govt.nz/) - Economic modeling and analysis

## Contributing

Contributions are welcome on [GitHub](https://github.com/PolicyEngine/policyengine-nz).

## License

PolicyEngine New Zealand is released under the [AGPL-3.0 License](https://github.com/PolicyEngine/policyengine-nz/blob/main/LICENSE).
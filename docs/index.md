# PolicyEngine New Zealand

PolicyEngine New Zealand is a microsimulation model for New Zealand's tax and benefit system. It enables users to calculate the effects of taxes and benefits on households, and to simulate the impacts of policy reforms.

## Model coverage

### Calculations

- Personal income tax before credits, using the progressive schedule for the tax year, from the 2021-22 tax year on employment, self-employment and investment income, and from the 2022-23 tax year also on gross NZ Superannuation and on Jobseeker Support with the income tax that the model assumes MSD pays on it.
- Estimated ACC Earners' Levy on liable employee earnings, using the tax year's rate and cap.
- Working for Families tax credits (Family Tax Credit, In-Work Tax Credit, and Best Start). Before abatement, the formulas pay the Family Tax Credit and Best Start for each eligible day and the In-Work Tax Credit for each whole week of eligible days. They leave out, among other rules, the Minimum Family Tax Credit, shared care, the principal caregiver and residence tests, protected months, and changes in caregivers' relationships during the year. They spread a family's annual income evenly through the tax year, and the default family scheme income calculation leaves out main benefits and NZ Superannuation.
- Jobseeker Support payment amounts based on a supplied grant status.
- Annualised gross New Zealand Superannuation amount for an assessed recipient.
- Accommodation Supplement amount before income abatement and a separate cash assets test.

The model also covers two benefits for people who care for another person's child, the Orphan's Benefit and the Unsupported Child's Benefit: the basic rates after the child's income, for a supplied grant, from the 2026-27 tax year.

### Parameters

- Standard Goods and Services Tax (GST) rate of 15%.
- KiwiSaver employee and employer contribution rates and government contribution parameters.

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
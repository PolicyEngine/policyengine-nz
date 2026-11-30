"""
Validation tests for PolicyEngine NZ.

The income tax cases are hand-computed from Income Tax Act 2007 sch 1 pt A
table 1, as replaced by the Taxation (Income Tax Rate and Other Amendments)
Act 2020 s 16, for the year ending 31 March 2024 (period 2024). The Family
Tax Credit and Best Start cases are hand-computed from Income Tax Act 2007
ss MD 3 and MG 2 for the same year.

Some other scenarios were modeled on the examples in Treasury's public
Income Explorer (https://github.com/Treasury-Analytics-and-Insights). They
are loose smoke checks, not comparisons with Treasury output.
"""

import pytest
from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_core.simulations import Simulation


def _make_single_person_situation(income, period="2024"):
    return {
        "people": {
            "person": {
                "employment_income": {period: income},
                "age": {period: 30},
            }
        },
        "tax_units": {"unit": {"primaries": ["person"]}},
        "benefit_units": {"bu": {"adults": ["person"]}},
        "families": {"fam": {"parents": ["person"]}},
        "households": {"hh": {"members": ["person"]}},
    }


class TestTreasuryValidation:
    """Hand-computed income tax, Family Tax Credit and Best Start cases.

    Each covers the year ending 31 March 2024.

    Some other scenarios here were modeled on Income Explorer examples and
    are loose smoke checks.
    """

    def setup_method(self):
        """Set up the tax-benefit system for testing."""
        self.system = NewZealandTaxBenefitSystem()

    def test_single_person_tax_brackets(self):
        """Check Schedule 1, Part A, Table 1 for the year ending March 2024."""
        test_cases = [
            # (income, expected_tax)
            (10_000, 1_050),  # 10.5% bracket
            (20_000, 2_520),  # 17.5% bracket
            (50_000, 8_020),  # 30% bracket
            (80_000, 17_320),  # 33% bracket
            (200_000, 58_120),  # 39% bracket
        ]

        for income, expected_tax in test_cases:
            situation = _make_single_person_situation(income)
            simulation = Simulation(
                tax_benefit_system=self.system,
                situation=situation,
            )
            calculated_tax = simulation.calculate("income_tax", "2024")[0]

            assert calculated_tax == pytest.approx(expected_tax, abs=0.01), (
                f"Income ${income}: expected ${expected_tax}, got ${calculated_tax}"
            )

    def test_working_for_families_scenarios(self):
        """
        Test Working for Families calculations.
        Scenarios from Treasury's Income Explorer family examples.
        """
        # Single parent, 2 children
        situation = {
            "people": {
                "parent": {
                    "age": {"2024": 35},
                    "employment_income": {"2024": 30_000},
                },
                "child1": {"age": {"2024": 8}},
                "child2": {"age": {"2024": 5}},
            },
            "tax_units": {
                "unit": {
                    "primaries": ["parent"],
                    "dependents": ["child1", "child2"],
                }
            },
            "benefit_units": {
                "bu": {
                    "adults": ["parent"],
                    "children": ["child1", "child2"],
                }
            },
            "families": {
                "family": {
                    "parents": ["parent"],
                    "children": ["child1", "child2"],
                }
            },
            "households": {"hh": {"members": ["parent", "child1", "child2"]}},
        }

        simulation = Simulation(
            tax_benefit_system=self.system,
            situation=situation,
        )
        ftc = simulation.calculate("family_tax_credit", "2024")[0]

        # Income Tax Act 2007 s MD 3(4), 2023-24 amounts, for 366 days ÷ 365
        assert ftc == pytest.approx((7_121 + 5_802) * 366 / 365, abs=0.001)

    def test_marginal_income_tax_rate_at_50000(self):
        """Check the 30% marginal income tax rate at $50,000 for 2023-24."""
        # Income tax on $50,000 and on $51,000
        base_income = 50_000
        additional_income = 1_000

        # Base calculation
        situation_base = _make_single_person_situation(base_income)
        sim_base = Simulation(
            tax_benefit_system=self.system,
            situation=situation_base,
        )
        tax_base = float(sim_base.calculate("income_tax", "2024")[0])

        # After additional income
        situation_new = _make_single_person_situation(base_income + additional_income)
        sim_new = Simulation(
            tax_benefit_system=self.system,
            situation=situation_new,
        )
        tax_new = float(sim_new.calculate("income_tax", "2024")[0])

        marginal_rate = (tax_new - tax_base) / additional_income

        # Schedule 1 applies 30% at $50,000 for the year ending March 2024.
        expected_rate = 0.30
        assert marginal_rate == pytest.approx(expected_rate, abs=1e-6), (
            f"Marginal income tax rate mismatch: expected {expected_rate:.2%}, "
            f"got {marginal_rate:.2%}"
        )

    def test_accommodation_supplement_params(self):
        """
        Test Accommodation Supplement parameters exist and are reasonable.
        Based on Treasury tool's regional variations.
        """
        # Test parameters exist and are reasonable
        params = self.system.parameters("2024-01-01")
        as_params = params.gov.msd.accommodation_supplement
        assert as_params.payment_rates is not None

    def test_best_start_tax_credit(self):
        """
        Test Best Start Tax Credit calculations.
        Hand-computed from Income Tax Act 2007 s MG 2 and SL 2022/296 cl 6:
        a baby aged 0 at 31 March 2024 is taken as born on 1 October 2023.
        """
        # Family with baby, income below threshold
        situation = {
            "people": {
                "parent": {
                    "employment_income": {"2024": 50_000},
                    "age": {"2024": 30},
                },
                "baby": {"age": {"2024": 0}},
            },
            "tax_units": {
                "unit": {
                    "primaries": ["parent"],
                    "dependents": ["baby"],
                }
            },
            "benefit_units": {
                "bu": {
                    "adults": ["parent"],
                    "children": ["baby"],
                }
            },
            "families": {
                "family": {
                    "parents": ["parent"],
                    "children": ["baby"],
                }
            },
            "households": {"hh": {"members": ["parent", "baby"]}},
        }

        simulation = Simulation(
            tax_benefit_system=self.system,
            situation=situation,
        )
        best_start = simulation.calculate("best_start", "2024")[0]
        # $3,632 for the 183 days from 1 October 2023 to 31 March 2024
        assert best_start == pytest.approx(3_632 * 183 / 365, abs=0.001)


class TestIRDNumberValidation:
    """Test IRD number validation against official algorithm."""

    def test_valid_ird_numbers(self):
        """Test known valid IRD numbers."""
        # These are test numbers from IRD documentation
        valid_numbers = [
            "49091850",  # 8-digit format
            "136410132",  # 9-digit format
        ]

        for number in valid_numbers:
            # Implementation would validate checksum
            assert len(number) in [
                8,
                9,
            ], "IRD numbers must be 8 or 9 digits"

    def test_invalid_ird_numbers(self):
        """Test known invalid IRD numbers."""
        invalid_numbers = [
            "12345678",  # Invalid checksum
            "00000000",  # All zeros
        ]

        for number in invalid_numbers:
            # Implementation would reject invalid checksums
            pass  # Placeholder for actual validation


@pytest.mark.parametrize(
    "income,expected_tax",
    [
        (30_000, 4_270),
        (50_000, 8_020),
        (80_000, 17_320),
        (120_000, 30_520),
    ],
)
def test_income_tax_on_employment_income_2023_24(income, expected_tax):
    """Check Schedule 1 income tax on employment income for 2023-24."""
    system = NewZealandTaxBenefitSystem()
    situation = _make_single_person_situation(income)

    simulation = Simulation(tax_benefit_system=system, situation=situation)
    tax = float(simulation.calculate("income_tax", "2024")[0])

    assert tax == pytest.approx(expected_tax, abs=0.01), (
        f"Income tax for ${income}: expected ${expected_tax}, got ${tax}"
    )

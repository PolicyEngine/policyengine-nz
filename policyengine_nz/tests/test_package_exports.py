from policyengine_core.scripts import build_tax_benefit_system

import policyengine_nz


def test_country_tax_benefit_system_is_new_zealand_alias():
    assert hasattr(policyengine_nz, "CountryTaxBenefitSystem")
    assert (
        policyengine_nz.CountryTaxBenefitSystem
        is policyengine_nz.NewZealandTaxBenefitSystem
    )


def test_country_tax_benefit_system_is_in_all():
    assert "CountryTaxBenefitSystem" in policyengine_nz.__all__


def test_core_builds_new_zealand_tax_benefit_system():
    system = build_tax_benefit_system("policyengine_nz", None, None)
    assert isinstance(system, policyengine_nz.NewZealandTaxBenefitSystem)

"""Income tax that the model assumes MSD pays on Supported Living Payment."""

from policyengine_core.taxscales import MarginalRateTaxScale

from policyengine_nz.model_api import *
from policyengine_nz.variables.gov.msd.jobseeker.jobseeker_support_tax import (
    grossed_up_tax,
)
from policyengine_nz.variables.gov.msd.supported_living_payment.supported_living_payment import (
    _apply_partial_slp_override,
)

SSA = "https://www.legislation.govt.nz/act/public/2018/0032/latest/"


class supported_living_payment_tax_partial_override(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Partial override value for supported_living_payment_tax"
    unit = NZD


class supported_living_payment_tax_has_partial_override(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Whether supported_living_payment_tax has a partial per-person override"


class supported_living_payment_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax the model assumes MSD pays on Supported Living Payment"
    documentation = (
        "The income tax that the model assumes MSD pays to Inland Revenue on "
        "the person's supported_living_payment instead of deducting it from "
        "the payments under section 350(2)-(3) of the Social Security Act "
        "2018 (assessable income under section 351(b)(iv)). Approximates "
        "periodic PAYE withholding by inverting the annual personal income "
        "tax schedule on supported_living_payment alone, following "
        "jobseeker_support_tax. From 1 April 2022 the model grosses up entered "
        "payments even before SLP rates start on 1 April 2026. An entered "
        "tax amount, including zero, overrides only that person's tax."
    )
    reference = (
        SSA + "DLM6783836.html",
        SSA + "DLM6783843.html",
        SSA + "DLM6783844.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1519963.html",
    )
    unit = NZD

    def formula_2022_04_01(person, period, parameters):
        benefit = person("supported_living_payment", period)
        schedule = parameters(period).gov.ird.income_tax.schedule
        if not isinstance(schedule, MarginalRateTaxScale):
            raise TypeError(
                "The gross-up inverts a marginal-rate income tax schedule, and "
                f"the schedule for period {period} is a "
                f"{type(schedule).__name__}."
            )
        return _apply_partial_slp_override(
            person,
            period,
            grossed_up_tax(benefit, schedule),
            "supported_living_payment_tax",
        )

    formula_2022_04_01._supports_partial_override_relocation = True

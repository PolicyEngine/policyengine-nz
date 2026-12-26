"""Who counts as a Working for Families child, and on which days."""

from policyengine_nz.model_api import *

from policyengine_nz.variables.gov.msd.youth_payment.youth_payment import (
    financially_independent,
)
from policyengine_nz.working_for_families import (
    MINIMUM_CAREGIVER_AGE,
    SIXTEEN_YEARS,
    add_months,
    birth_dates,
    caregivers,
    child_periods,
    entity_values,
    iso_dates,
    offsets,
    require_order,
    tax_year,
)

YA_1 = "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1520575.html"


class wff_child_member(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Family member assessed as a Working for Families child"
    documentation = (
        "Members in the family's child role. When a family has no member in "
        "the child role, as when a situation omits families and every person "
        "takes the parent role, members under 16 count instead, since no one "
        "under 16 can be a caregiver (section MC 3). Members aged 16 or over "
        "then count as caregivers, so their income counts toward family "
        "income. Declare families to count a 16- or 17-year-old as a child. "
        "An unset age reads as 0, so set every member's age in a family with "
        "no child role, or its parents count as children too."
    )
    reference = (
        YA_1,
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518479.html",
    )

    def formula(person, period, parameters):
        in_child_role = person.has_role(Family.CHILD)
        family_has_child_role = person.family.any(in_child_role, role=Family.CHILD)
        under_caregiver_age = (
            entity_values(person, "age", period) < MINIMUM_CAREGIVER_AGE
        )
        return in_child_role | (~family_has_child_role & under_caregiver_age)


def child_period(person, period):
    year_start, year_end = tax_year(period)
    n_days = int((year_end - year_start).astype(int))
    given_birth = entity_values(person, "child_birth_date", period)
    birth = birth_dates(given_birth, entity_values(person, "age", period), year_start)
    last_day = iso_dates(
        entity_values(person, "wff_child_last_day", period), "wff_child_last_day"
    )
    require_order(
        iso_dates(given_birth, "child_birth_date"),
        last_day,
        "child_birth_date",
        "wff_child_last_day",
    )
    return child_periods(
        birth,
        year_start,
        n_days,
        entity_values(person, "wff_child_member", period),
        entity_values(person, "has_partner", period),
        financially_independent(person, period),
        entity_values(person, "wff_qualifying_18_year_old", period),
        last_day,
    )


class wff_child_start_day(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    label = "First day as a Working for Families child"
    documentation = (
        "Days from 1 April to the first day of the tax year on which the "
        "person is a child under section YA 1: a family member assessed as a "
        "child, not in a relationship, from birth until their 18th birthday. "
        "A financially independent child stops at 16, and an 18-year-old "
        "covered by section MC 9 continues to 31 December of the year they "
        "turn 18. A known wff_child_last_day ends the days earlier and takes "
        "the place of the annual relationship and independence statuses. Both "
        "days are 0 for someone who is never a child in the year."
    )
    reference = (
        YA_1,
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518490.html",
    )

    def formula(person, period, parameters):
        return child_period(person, period)[0]


class wff_child_end_day(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    label = "Day after the last day as a Working for Families child"
    documentation = (
        "Days from 1 April to the day after the person's last day as a child "
        "in the tax year, on the rules in wff_child_start_day."
    )
    reference = (
        YA_1,
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518490.html",
    )

    def formula(person, period, parameters):
        return child_period(person, period)[1]


class wff_caregiver_first_day(Variable):
    value_type = int
    entity = Family
    definition_period = YEAR
    label = "First day a caregiver can qualify for Working for Families"
    documentation = (
        "Days from 1 April to the first day of the tax year on which a "
        "caregiver is 16 or older (section MC 3), or the number of days in the "
        "year if none is. A caregiver is a member in the parent role who is "
        "not counted as a child. Their 16th birthday follows child_birth_date "
        "when it is set, and 1 October of the year implied by age otherwise. A "
        "caregiver who receives a veterans' payment does not qualify (section "
        "MC 6(a)), and their partner still can."
    )
    reference = (
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518479.html",
        "https://www.legislation.govt.nz/act/public/2007/0097/latest/DLM1518484.html",
    )

    def formula(family, period, parameters):
        year_start, year_end = tax_year(period)
        n_days = int((year_end - year_start).astype(int))
        members = family.members
        birth = birth_dates(
            entity_values(members, "child_birth_date", period),
            entity_values(members, "age", period),
            year_start,
        )
        sixteenth = offsets(add_months(birth, SIXTEEN_YEARS), year_start, n_days)
        qualifies = caregivers(family, period, Family.PARENT) & ~entity_values(
            members, "wff_veterans_payment", period
        )
        first = np.full(family.count, n_days)
        np.minimum.at(
            first, family.members_entity_id, where(qualifies, sixteenth, n_days)
        )
        return first

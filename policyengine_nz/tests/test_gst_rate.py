from policyengine_nz import NewZealandTaxBenefitSystem


def _gst_rate():
    return NewZealandTaxBenefitSystem().parameters.gov.ird.gst.rate


def test_gst_rate_is_fifteen_percent_through_2026_27():
    rate = _gst_rate()
    for instant in ["2022-04-01", "2024-03-31", "2026-04-01", "2027-03-31"]:
        assert rate(instant) == 0.15


def test_gst_rate_cites_the_statute():
    references = [
        (ref["title"], ref["href"]) for ref in _gst_rate().metadata["reference"]
    ]
    assert references == [
        (
            "Goods and Services Tax Act 1985, section 8(1)",
            "https://www.legislation.govt.nz/act/public/1985/0141/latest/DLM82299.html",
        ),
        (
            "Taxation (Budget Measures) Act 2010, section 45(1)-(2)",
            "https://www.legislation.govt.nz/act/public/2010/0027/latest/DLM2981085.html",
        ),
    ]

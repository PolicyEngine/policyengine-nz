from policyengine_nz import NewZealandTaxBenefitSystem


def _gst_rate():
    return NewZealandTaxBenefitSystem().parameters.gov.ird.gst.rate


def test_gst_rate_is_fifteen_percent_through_2026_27():
    rate = _gst_rate()
    for instant in ["2022-04-01", "2024-03-31", "2026-04-01", "2027-03-31"]:
        assert rate(instant) == 0.15


def test_gst_rate_cites_section_8_1():
    titles = [ref["title"] for ref in _gst_rate().metadata["reference"]]
    assert "Goods and Services Tax Act 1985, section 8(1)" in titles

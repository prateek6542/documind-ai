
import pytest

from app.services.document_processor import (
    normalize_pdf_currency_text,
)


def test_repairs_rupee_symbols_in_financial_paragraph():
    text = (
        "The quarterly operating budget was I6,00,000. "
        "Actual expenditure was I5,64,000, leaving "
        "I36,000 unspent."
    )

    result = normalize_pdf_currency_text(text)

    assert "₹6,00,000" in result
    assert "₹5,64,000" in result
    assert "₹36,000" in result


def test_repairs_multiple_financial_amounts():
    text = (
        "Staff costs were I3,10,000, "
        "book and media purchases were I1,42,000, "
        "utilities were I72,000, "
        "and community events cost I40,000."
    )

    result = normalize_pdf_currency_text(text)

    assert "₹3,10,000" in result
    assert "₹1,42,000" in result
    assert "₹72,000" in result
    assert "₹40,000" in result


def test_repairs_allocated_catalogue_amount():
    text = (
        "The library allocated I90,000 "
        "for a new digital catalogue system."
    )

    result = normalize_pdf_currency_text(text)

    assert "₹90,000" in result


def test_does_not_replace_letter_i_in_normal_text():
    text = (
        "I visited the library. "
        "The report contains important information."
    )

    result = normalize_pdf_currency_text(text)

    assert result == text


def test_does_not_change_amount_without_financial_context():
    text = "The code I36,000 was recorded in the system."

    result = normalize_pdf_currency_text(text)

    assert result == text


def test_preserves_paragraph_separation():
    text = (
        "The operating budget was I6,00,000.\n\n"
        "I visited the library yesterday."
    )

    result = normalize_pdf_currency_text(text)

    assert "₹6,00,000" in result
    assert "\n\n" in result
    assert "I visited" in result


def test_rejects_non_string_input():
    with pytest.raises(TypeError):
        normalize_pdf_currency_text(None)

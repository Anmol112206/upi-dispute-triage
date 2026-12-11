"""Unit tests for Pydantic schemas, business validators, and grounding verifier."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from upi_triage.core.verifier import normalize_for_grounding, verify_evidence_quote
from upi_triage.schemas.triage import DisputeExtractRequest, DisputeTriageResult


def test_extract_request_strips_whitespace_and_forbids_extra_fields() -> None:
    req = DisputeExtractRequest(text="   Paid Rs 500 via UPI UTR 412345678901   ")
    assert req.text == "Paid Rs 500 via UPI UTR 412345678901"
    assert req.customer_tier == "standard"

    with pytest.raises(ValidationError):
        DisputeExtractRequest(text="Paid Rs 500 via UPI", unknown_field="nope")

    with pytest.raises(ValidationError):
        DisputeExtractRequest(text="   short   ")


def test_triage_result_validates_12_digit_utr_and_escalation_rules() -> None:
    valid_payload = {
        "category": "UPI_DEBIT_NOT_CREDITED",
        "priority": "HIGH",
        "sentiment": "URGENT",
        "amount_inr": 5000.0,
        "utr_number": "412345678901",
        "order_id": "ORD-1",
        "merchant_vpa": "shop@okicici",
        "requires_human_escalation": True,
        "evidence_quote": "Paid Rs 5000 UTR 412345678901",
        "summary": "High value debit requires escalation.",
    }
    res = DisputeTriageResult.model_validate(
        valid_payload,
        context={"source_text": "Paid Rs 5000, UTR: 412345678901 to shop@okicici"},
    )
    assert res.utr_number == "412345678901"

    # Invalid 10-digit UTR
    bad_utr = {**valid_payload, "utr_number": "1234567890"}
    with pytest.raises(ValidationError):
        DisputeTriageResult.model_validate(bad_utr)

    # High-value >= 5000 without escalation must fail
    missing_esc = {**valid_payload, "requires_human_escalation": False}
    with pytest.raises(ValidationError, match="requires_human_escalation"):
        DisputeTriageResult.model_validate(missing_esc)

    # Fraud without escalation must fail
    fraud_no_esc = {
        **valid_payload,
        "category": "FRAUD_UNAUTHORIZED",
        "amount_inr": 200.0,
        "requires_human_escalation": False,
    }
    with pytest.raises(ValidationError, match="requires_human_escalation"):
        DisputeTriageResult.model_validate(fraud_no_esc)


def test_grounding_verifier_normalizes_punctuation_and_rejects_fabrications() -> None:
    source = "SMS: Rs. 1,450.00 debited from A/c XX4321 to VPA chaiwala@ybl (UTR: 429811223344)!"
    assert verify_evidence_quote(source, "Rs 1,450.00 debited from A/c XX4321")
    assert verify_evidence_quote(source, "UTR 429811223344")
    assert verify_evidence_quote(source, None)
    assert not verify_evidence_quote(source, "   ")
    assert not verify_evidence_quote(source, "...")
    assert not verify_evidence_quote(source, "Rs 9999 debited from HDFC")
    assert "rs 1 450 00" in normalize_for_grounding(source)

    with pytest.raises(ValidationError, match="evidence_quote"):
        DisputeTriageResult.model_validate(
            {
                "category": "REFUND_DELAY",
                "priority": "MEDIUM",
                "sentiment": "FRUSTRATED",
                "amount_inr": 1450.0,
                "utr_number": "429811223344",
                "order_id": None,
                "merchant_vpa": "chaiwala@ybl",
                "requires_human_escalation": False,
                "evidence_quote": "Completely fabricated quote",
                "summary": "Test summary",
            },
            context={"source_text": source},
        )

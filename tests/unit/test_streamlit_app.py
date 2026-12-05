from langchain_core.documents import Document

from graph import FALLBACK_ANSWER
from streamlit_app import (
    _assistant_message_from_result,
    _serialize_evidence_documents,
)


def test_serialize_evidence_includes_report_attribution_and_passage() -> None:
    document = Document(
        page_content="# Alpha Traders Pvt Ltd - Financial Report\nFY2024 Revenue: ₹480 crore",
        metadata={
            "company": "alpha_traders",
            "source": "alpha_traders.txt",
            "chunk_id": "alpha-chunk-1",
        },
    )

    result = _serialize_evidence_documents([document])

    assert result == [
        {
            "company_name": "Alpha Traders Pvt Ltd",
            "source": "alpha_traders.txt",
            "chunk_id": "alpha-chunk-1",
            "page_content": document.page_content,
        }
    ]


def test_serialize_evidence_handles_missing_metadata() -> None:
    result = _serialize_evidence_documents(
        [Document(page_content="Report passage", metadata={})]
    )

    assert result == [
        {
            "company_name": "Unknown company",
            "source": "Unknown source",
            "chunk_id": "Not available",
            "page_content": "Report passage",
        }
    ]


def test_assistant_message_saves_supporting_and_retrieved_passages() -> None:
    supporting = Document(
        page_content="Cited Alpha passage",
        metadata={
            "company": "alpha_traders",
            "source": "alpha_traders.txt",
            "chunk_id": "alpha-1",
        },
    )
    other = Document(
        page_content="Other Beta passage",
        metadata={
            "company": "beta_foods",
            "source": "beta_foods.txt",
            "chunk_id": "beta-1",
        },
    )

    message = _assistant_message_from_result(
        "Revenue grew by 20%.",
        {
            "citation_documents": [supporting],
            "documents": [supporting, other],
        },
    )

    assert message["content"] == "Revenue grew by 20%."
    assert [item["page_content"] for item in message["supporting_evidence"]] == [
        "Cited Alpha passage"
    ]
    assert [item["page_content"] for item in message["retrieved_passages"]] == [
        "Cited Alpha passage",
        "Other Beta passage",
    ]


def test_fallback_keeps_retrieved_passages_out_of_supporting_evidence() -> None:
    document = Document(
        page_content="Retrieved but insufficient passage",
        metadata={
            "company": "alpha_traders",
            "source": "alpha_traders.txt",
            "chunk_id": "alpha-1",
        },
    )

    message = _assistant_message_from_result(
        FALLBACK_ANSWER,
        {
            "citation_documents": [document],
            "documents": [document],
        },
    )

    assert message["content"] == FALLBACK_ANSWER
    assert message["supporting_evidence"] == []
    assert [item["page_content"] for item in message["retrieved_passages"]] == [
        "Retrieved but insufficient passage"
    ]

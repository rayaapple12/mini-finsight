import pytest
from langchain_core.documents import Document

from graph import FALLBACK_ANSWER
from streamlit_app import (
    _assistant_message_from_result,
    _extract_business_performance,
    _serialize_evidence_documents,
)


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        (
            "Report 1: Alpha Traders Pvt Ltd (FY2024)\n\n"
            "Alpha Traders reported revenue of ₹480 crore in FY2024, compared "
            "to ₹400 crore in FY2023. Net profit for FY2024 was ₹48 crore, "
            "down from ₹50 crore in FY2023. The decline in profit was mainly "
            "due to a sharp increase in raw material costs.",
            "The decline in profit was mainly due to a sharp increase in raw "
            "material costs.",
        ),
        (
            "Report 2: Beta Foods Ltd (FY2024)\n\n"
            "Beta Foods reported revenue of ₹300 crore in FY2024, up from "
            "₹250 crore in FY2023. Net profit rose to ₹36 crore from ₹25 crore "
            "in the previous year. Growth was driven by the launch of three "
            "new products.",
            "Growth was driven by the launch of three new products.",
        ),
    ],
)
def test_extracts_business_explanation_from_original_report_paragraphs(
    report: str,
    expected: str,
) -> None:
    document = Document(
        page_content=report,
        metadata={"source": "natural_language_report.txt"},
    )

    assert _extract_business_performance(document) == expected


def test_extract_business_performance_keeps_labelled_section_compatibility() -> None:
    document = Document(
        page_content=(
            "# Alpha Traders Pvt Ltd - Financial Report\n"
            "## Business Performance\n"
            "The decline was mainly due to higher costs."
        ),
        metadata={"source": "alpha_traders.txt"},
    )

    assert (
        _extract_business_performance(document)
        == "The decline was mainly due to higher costs."
    )


def test_extract_business_performance_reports_missing_explanation() -> None:
    document = Document(
        page_content=(
            "Alpha Traders reported revenue of ₹480 crore in FY2024. "
            "Net profit was ₹48 crore."
        ),
        metadata={"source": "alpha_traders.txt"},
    )

    with pytest.raises(
        ValueError,
        match="Business performance explanation is missing from alpha_traders.txt",
    ):
        _extract_business_performance(document)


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

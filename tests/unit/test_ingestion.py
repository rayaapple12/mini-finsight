from pathlib import Path

import pytest
from langchain_core.documents import Document

import ingestion


def test_load_reports_loads_txt_files_with_source_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    (tmp_path / "alpha.txt").write_text("Alpha report", encoding="utf-8")
    (tmp_path / "beta.txt").write_text("Beta report", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("Not a report", encoding="utf-8")
    monkeypatch.setattr(ingestion, "REPORTS_DIR", tmp_path)

    reports = ingestion.load_reports()

    assert [report.metadata["source"] for report in reports] == [
        "alpha.txt",
        "beta.txt",
    ]
    assert [report.metadata["company"] for report in reports] == ["alpha", "beta"]


def test_split_reports_chunks_text_and_preserves_metadata() -> None:
    report = Document(
        page_content="0123456789" * 100,
        metadata={"company": "Alpha Traders", "source": "alpha_fy2024.txt"},
    )

    chunks = ingestion.split_reports([report], chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 100 for chunk in chunks)
    assert chunks[0].page_content[-20:] == chunks[1].page_content[:20]
    assert all(chunk.metadata["company"] == "Alpha Traders" for chunk in chunks)
    assert all(chunk.metadata["source"] == "alpha_fy2024.txt" for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(
        range(len(chunks))
    )
    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    assert len(set(chunk_ids)) == len(chunks)
    assert chunk_ids == [
        chunk.metadata["chunk_id"]
        for chunk in ingestion.split_reports([report], chunk_size=100, chunk_overlap=20)
    ]


def test_split_reports_rejects_invalid_chunk_settings() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        ingestion.split_reports([], chunk_size=0)

    with pytest.raises(ValueError, match="chunk_overlap"):
        ingestion.split_reports([], chunk_size=10, chunk_overlap=10)


def test_split_reports_requires_company_and_source_metadata() -> None:
    report = Document(page_content="A report", metadata={})

    with pytest.raises(ValueError, match="company metadata"):
        ingestion.split_reports([report])

from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

import vector_store


def test_ingest_and_index_reports_passes_stable_ids_to_chroma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        Document(
            page_content="Revenue grew.",
            metadata={"chunk_id": "chunk-alpha-0"},
        ),
        Document(
            page_content="Profit increased.",
            metadata={"chunk_id": "chunk-beta-0"},
        ),
    ]
    store = Mock()
    store.add_documents.return_value = ["chunk-alpha-0", "chunk-beta-0"]
    monkeypatch.setattr(vector_store, "split_reports", lambda: chunks)
    monkeypatch.setattr(vector_store, "create_vector_store", lambda: store)

    first_run = vector_store.ingest_and_index_reports()
    second_run = vector_store.ingest_and_index_reports()

    assert first_run == second_run == ["chunk-alpha-0", "chunk-beta-0"]
    assert store.add_documents.call_count == 2
    store.add_documents.assert_called_with(
        documents=chunks,
        ids=["chunk-alpha-0", "chunk-beta-0"],
    )


def test_ingest_and_index_reports_fails_when_there_are_no_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vector_store, "split_reports", lambda: [])
    create_store = Mock()
    monkeypatch.setattr(vector_store, "create_vector_store", create_store)

    with pytest.raises(FileNotFoundError, match="No report chunks"):
        vector_store.ingest_and_index_reports()

    create_store.assert_not_called()

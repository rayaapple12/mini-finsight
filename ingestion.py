import hashlib
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import REPORTS_DIR


def load_reports() -> list[Document]:
    """Load financial reports from the reports directory."""

    documents: list[Document] = []

    for file_path in sorted(REPORTS_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        document = Document(
            page_content=text,
            metadata={
                "source": file_path.name,
                "company": file_path.stem,
            },
        )

        documents.append(document)

    return documents


def split_reports(
    documents: Sequence[Document] | None = None,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Document]:
    """Split report documents into chunks with stable source metadata.

    Args:
        documents: Reports to split. Loads all report files when omitted.
        chunk_size: Maximum target size of each chunk, in characters.
        chunk_overlap: Number of overlapping characters between chunks.

    Raises:
        ValueError: If the chunk settings are invalid or a report lacks
            company or source metadata.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size"
        )

    source_documents = list(documents) if documents is not None else load_reports()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    split_documents = splitter.split_documents(source_documents)

    chunk_counts: dict[tuple[str, str], int] = {}
    chunks: list[Document] = []
    for document in split_documents:
        company = document.metadata.get("company")
        source = document.metadata.get("source")
        if not isinstance(company, str) or not company:
            raise ValueError("Each report must include company metadata")
        if not isinstance(source, str) or not source:
            raise ValueError("Each report must include source filename metadata")

        report_key = (company, source)
        chunk_index = chunk_counts.get(report_key, 0)
        chunk_id = hashlib.sha256(
            f"{company}\0{source}\0{chunk_index}".encode("utf-8")
        ).hexdigest()
        chunk_counts[report_key] = chunk_index + 1

        chunks.append(
            Document(
                page_content=document.page_content,
                metadata={
                    **document.metadata,
                    "chunk_index": chunk_index,
                    "chunk_id": chunk_id,
                },
            )
        )

    return chunks
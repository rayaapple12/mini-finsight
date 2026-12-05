"""Verify semantic retrieval from the existing financial reports collection."""

import sys

from langchain_chroma import Chroma

from config import CHROMA_DIR
from vector_store import create_vector_store

QUESTIONS = (
    "Why did Alpha Traders' net profit decline?",
    "What drove Beta Foods' growth?",
)


def print_retrieved_documents(vector_store: Chroma, question: str) -> None:
    """Search the persistent collection and print each result with its source."""
    print(f"\nQuestion: {question}")
    documents = vector_store.similarity_search(question, k=2)

    if not documents:
        print("No matching documents found.")
        return

    for index, document in enumerate(documents, start=1):
        company = document.metadata.get("company", "Unknown company")
        source = document.metadata.get("source", "Unknown source")
        print(f"\nResult {index}")
        print(f"Company: {company}")
        print(f"Source: {source}")
        print("Text:")
        print(document.page_content)


def main() -> None:
    """Connect to the existing store and run the two retrieval checks."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if not CHROMA_DIR.is_dir():
        raise FileNotFoundError(
            f"Persistent Chroma database not found at {CHROMA_DIR}. "
            "Index the reports before running this verification."
        )

    vector_store = create_vector_store()
    for question in QUESTIONS:
        print_retrieved_documents(vector_store, question)


if __name__ == "__main__":
    main()

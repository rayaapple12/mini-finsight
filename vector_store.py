from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from config import CHROMA_DIR
from ingestion import split_reports


def get_embeddings() -> HuggingFaceEmbeddings:
    """Create the embedding model."""

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def create_vector_store() -> Chroma:
    """Create or connect to the persistent Chroma vector database."""

    embeddings = get_embeddings()

    return Chroma(
        collection_name="financial_reports",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def ingest_and_index_reports() -> list[str]:
    """Chunk all reports and upsert them into the persistent Chroma store.

    Stable chunk IDs make repeated runs update existing records instead of
    creating duplicate vectors. Chroma uses the configured embedding function
    to embed each chunk during ``add_documents``.

    Raises:
        FileNotFoundError: If there are no report chunks to index.
    """
    chunks = split_reports()
    if not chunks:
        raise FileNotFoundError("No report chunks were produced for indexing")

    chunk_ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
    vector_store = create_vector_store()
    return vector_store.add_documents(documents=chunks, ids=chunk_ids)
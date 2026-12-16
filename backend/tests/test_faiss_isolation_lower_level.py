"""Test to verify FAISS index isolation fix using lower-level interfaces.

This test uses VectorStore directly instead of the full workflow API
to avoid Gemini dependencies while still verifying FAISS isolation.
"""
import pytest
import shutil
from pathlib import Path

from app.core.config import settings
from app.ingestion.base import get_parser
from app.ingestion.chunker import chunk_document
from app.ingestion.normalizer import normalize
from app.retrieval.vector_store import VectorStore
from app.storage.documents import DocumentStore
from app.storage.indexes import VectorIndex
from app.models.workflow import ChunkModel


def test_faiss_isolation_lower_level():
    """Verify FAISS isolation using lower-level VectorStore interface.

    This test doesn't use the full workflow API, so it doesn't require Gemini.
    It only tests that documents can be indexed and retrieved with isolated FAISS.
    """

    # Set up isolated evaluation runtime
    evaluation_runtime = Path(__file__).parent.parent / "data" / "test_faiss_isolation"
    shutil.rmtree(evaluation_runtime, ignore_errors=True)
    evaluation_runtime.mkdir(parents=True, exist_ok=True)

    settings.use_local_embeddings = True
    settings.storage_dir = str(evaluation_runtime / "storage")
    settings.local_index_dir = str(evaluation_runtime / "index")

    document_store = DocumentStore()
    vector_store = VectorStore(document_store=document_store)

    # Create a test document
    document_id = "test_doc"
    content = "Test document: The capital of France is Paris. Paris is a beautiful city."

    # Parse and chunk the document
    parser = get_parser("txt")
    parsed = parser.parse(content.encode(), "test.txt", document_id)
    parsed.source_text = normalize(parsed.source_text)
    chunks = chunk_document(parsed)

    print(f"Created {len(chunks)} chunks from test document")

    # Save to document store
    document_store.save_document(parsed, chunks, len(content), "test")

    # Add to vector store (uses local embeddings)
    vector_store.add_chunks(chunks)

    print(f"Index now contains {vector_store.total_vectors()} vectors")

    # Search for the document
    results = vector_store.search("What is the capital of France?", k=5)

    print(f"Search returned {len(results)} results")
    for chunk, score in results:
        print(f"  Chunk: {chunk.chunk_id}, Score: {score:.4f}, Text: {chunk.text[:50]}...")

    # Verify we got results
    assert len(results) > 0, "Expected search results but got none - FAISS isolation failed"
    assert vector_store.total_vectors() == len(chunks), "Vector count mismatch"

    # Verify the retrieved chunk contains relevant content
    retrieved_texts = [chunk.text for chunk, _ in results]
    assert any("Paris" in text for text in retrieved_texts), "Expected 'Paris' in retrieved chunks"

    print("PASS: FAISS isolation verified using lower-level interface!")

    # Cleanup
    shutil.rmtree(evaluation_runtime, ignore_errors=True)


if __name__ == "__main__":
    test_faiss_isolation_lower_level()
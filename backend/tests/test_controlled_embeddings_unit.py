"""Unit test for controlled embeddings module."""

import pytest
import numpy as np
from tests.controlled_embeddings import create_controlled_embedding, make_controlled_embed_result


def test_create_controlled_embedding():
    """Test basic embedding creation."""
    emb = create_controlled_embedding("test text", "annual_leave_query")
    assert len(emb) == 768
    assert isinstance(emb, list)
    # Check L2 normalization
    norm = np.linalg.norm(emb)
    assert abs(norm - 1.0) < 0.01, f"Expected norm ~1.0, got {norm}"
    print(f"? Embedding norm: {norm:.4f}")


def test_semantic_similarity():
    """Test that same-group embeddings are similar."""
    emb1 = np.array(create_controlled_embedding("text1", "annual_leave_query"))
    emb2 = np.array(create_controlled_embedding("text2", "annual_leave_content"))
    emb3 = np.array(create_controlled_embedding("text3", "parental_leave"))

    # Same/similar groups should have high cosine similarity
    sim_related = np.dot(emb1, emb2)
    sim_unrelated = np.dot(emb1, emb3)

    print(f"? Related similarity: {sim_related:.4f}")
    print(f"? Unrelated similarity: {sim_unrelated:.4f}")

    assert sim_related > sim_unrelated, \
        f"Expected related > unrelated, got {sim_related:.4f} vs {sim_unrelated:.4f}"


def test_make_controlled_embed_result():
    """Test result creation."""
    result = make_controlled_embed_result(
        ["text1", "text2"],
        ["annual_leave_query", "parental_leave"]
    )
    assert len(result.embeddings) == 2
    assert hasattr(result.embeddings[0], 'values')
    print(f"? Created result with {len(result.embeddings)} embeddings")


if __name__ == "__main__":
    test_create_controlled_embedding()
    test_semantic_similarity()
    test_make_controlled_embed_result()
    print("\n? All unit tests passed")
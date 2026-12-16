"""Test-scoped controlled semantic embeddings for M2.4 E2E tests."""

import numpy as np
from typing import List, Union

CONTROLLED_DIM = 768


def create_controlled_embedding(text: str, semantic_group: str = "default") -> List[float]:
    """Create deterministic embedding with strong signal and minimal noise."""
    seed = hash(text + semantic_group) % (2**32 - 1)
    rng = np.random.RandomState(seed)

    # Stronger base vectors (10x) with minimal noise (0.01 vs 0.05)
    group_vectors = {
        # HR Policy semantic groups
        "annual_leave_query": np.array([10.0, 0.0, 0.0] + [0.0] * (CONTROLLED_DIM - 3)),
        "annual_leave_content": np.array([9.5, 1.0, 0.5] + [0.0] * (CONTROLLED_DIM - 3)),
        "leave_request_query": np.array([4.5, 9.0, 0.8] + [0.0] * (CONTROLLED_DIM - 3)),
        "leave_procedure": np.array([5.0, 8.0, 1.0] + [0.0] * (CONTROLLED_DIM - 3)),
        "comparative_query": np.array([6.0, 1.5, 6.0] + [0.0] * (CONTROLLED_DIM - 3)),
        "comparative_content": np.array([6.0, 2.0, 5.5] + [0.0] * (CONTROLLED_DIM - 3)),
        "parental_leave_query": np.array([2.5, 3.5, 9.5] + [0.0] * (CONTROLLED_DIM - 3)),
        "parental_leave": np.array([3.0, 3.0, 9.0] + [0.0] * (CONTROLLED_DIM - 3)),
        "unrelated_query": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0] + [0.0] * (CONTROLLED_DIM - 8)),
        # IT Support semantic groups
        "vpn_query": np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0] + [0.0] * (CONTROLLED_DIM - 6)),
        "vpn_content": np.array([0.0, 0.0, 0.0, 9.5, 1.0, 0.5] + [0.0] * (CONTROLLED_DIM - 6)),
        "it_comparative_query": np.array([0.0, 0.0, 0.0, 6.0, 1.5, 6.0] + [0.0] * (CONTROLLED_DIM - 6)),
        "it_comparative_content": np.array([0.0, 0.0, 0.0, 6.0, 2.0, 5.5] + [0.0] * (CONTROLLED_DIM - 6)),
        "rdp_content": np.array([0.0, 0.0, 0.0, 5.0, 8.0, 1.0] + [0.0] * (CONTROLLED_DIM - 6)),
        "default": np.array([0.0, 0.0, 0.0] + [0.5] * (CONTROLLED_DIM - 3)),
    }

    base = group_vectors.get(semantic_group, group_vectors["default"])
    noise = rng.randn(CONTROLLED_DIM) * 0.01  # Reduced noise
    vector = base + noise

    # L2 normalize
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm

    result = vector.astype(np.float32).tolist()
    return result


class ControlledEmbeddingResult:
    def __init__(self, embeddings: List):
        self.embeddings = embeddings


class ControlledEmbedding:
    def __init__(self, values: List[float]):
        self.values = values


def make_controlled_embed_result(
    texts: Union[str, List[str]],
    semantic_groups: Union[str, List[str]] = "default"
) -> ControlledEmbeddingResult:
    if isinstance(texts, str):
        texts = [texts]
    if isinstance(semantic_groups, str):
        semantic_groups = [semantic_groups] * len(texts)

    embeddings = []
    for text, group in zip(texts, semantic_groups):
        values = create_controlled_embedding(text, group)
        embeddings.append(ControlledEmbedding(values))

    return ControlledEmbeddingResult(embeddings)


def patch_embeddings_for_t2_1(mock_embedding_client, hr_chunks):
    """Patch embeddings for HR Policy E2E tests (Phase 2)."""
    text_to_chunk_id = {chunk.text: chunk.chunk_id for chunk in hr_chunks}

    chunk_semantic_map = {
        "hr-c1": "annual_leave_content",
        "hr-c2": "leave_procedure",
        "hr-c3": "leave_procedure",
        "hr-c4": "parental_leave",
        "hr-c5": "parental_leave",
        "hr-c6": "comparative_content",
    }

    def controlled_embed_side_effect(model, contents, config=None):
        if isinstance(contents, str):
            contents = [contents]

        semantic_groups = []
        for content in contents:
            if "difference" in content.lower() or "compare" in content.lower() or "versus" in content.lower() or "vs" in content.lower():
                semantic_groups.append("comparative_query")
            elif "ceo" in content.lower() or "favorite color" in content.lower() or "unrelated" in content.lower():
                semantic_groups.append("unrelated_query")
            elif "parental leave" in content.lower() or ("parental" in content.lower() and "leave" in content.lower()):
                semantic_groups.append("parental_leave_query")
            elif "annual leave entitlement" in content.lower() or "annual leave" in content.lower():
                semantic_groups.append("annual_leave_query")
            elif "submit" in content.lower() and "leave request" in content.lower():
                semantic_groups.append("leave_request_query")
            elif content in text_to_chunk_id:
                chunk_id = text_to_chunk_id[content]
                semantic_groups.append(chunk_semantic_map.get(chunk_id, "default"))
            else:
                semantic_groups.append("default")

        return make_controlled_embed_result(contents, semantic_groups)

    mock_embedding_client.models.embed_content.side_effect = controlled_embed_side_effect


def patch_embeddings_for_it(mock_embedding_client, it_chunks):
    """Patch embeddings for IT Support E2E tests (Phase 3)."""
    text_to_chunk_id = {chunk.text: chunk.chunk_id for chunk in it_chunks}

    chunk_semantic_map = {
        "it-c1": "vpn_content",
        "it-c2": "vpn_content",
        "it-c3": "vpn_content",
        "it-c4": "rdp_content",
        "it-c5": "default",
        "it-c6": "it_comparative_content",
    }

    def controlled_embed_side_effect(model, contents, config=None):
        if isinstance(contents, str):
            contents = [contents]

        semantic_groups = []
        for content in contents:
            # Unrelated queries (CEO, Microsoft, non-IT topics)
            if "ceo" in content.lower() or "microsoft" in content.lower() or "executive" in content.lower():
                semantic_groups.append("unrelated_query")
            elif "vpn service url" in content.lower() or ("vpn" in content.lower() and "url" in content.lower()):
                semantic_groups.append("vpn_query")
            elif "troubleshoot" in content.lower() and "vpn" in content.lower():
                semantic_groups.append("vpn_query")
            elif ("difference" in content.lower() or "compare" in content.lower() or "versus" in content.lower() or "vs" in content.lower()) and ("vpn" in content.lower() or "remote desktop" in content.lower() or "rdp" in content.lower()):
                semantic_groups.append("it_comparative_query")
            elif content in text_to_chunk_id:
                chunk_id = text_to_chunk_id[content]
                semantic_groups.append(chunk_semantic_map.get(chunk_id, "default"))
            else:
                semantic_groups.append("default")

        return make_controlled_embed_result(contents, semantic_groups)

    mock_embedding_client.models.embed_content.side_effect = controlled_embed_side_effect
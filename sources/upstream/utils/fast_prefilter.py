"""
Exact cosine top-k PreFilter search over pre-normalized sentence embeddings.

Same ranking as utils/filtering_sids.py's nearest_neighbor_bert_summary_filtering
(cosine similarity to the mean example embedding, top-k). The N embeddings are
L2-normalized once per document; each query is one matrix-vector product plus
a top-k pick. Used by models/ex2bundle_fullscan.py.
"""

import numpy as np


def normalize_rows_inplace(emb):
    """L2-normalize each row of a float32 matrix, without an N x d temporary."""
    norms = np.sqrt(np.einsum("ij,ij->i", emb, emb))
    emb /= norms[:, None]
    return emb


def first_rows_per_sid(sids):
    """Index of the first row of each distinct sid."""
    return np.unique(np.asarray(sids), return_index=True)[1]


def fast_topk_distinct(unit, sids, query, top_k, rep_rows):
    """Exact cosine top-k DISTINCT sentences after scoring all N rows.

    Rows sharing a sid share a score; if the top-k rows contain repeated sids,
    the pick is redone over one representative row per sid (rep_rows, from
    first_rows_per_sid).

    Returns:
        list of int sids, best first.
    """
    q = np.asarray(query, dtype=np.float32)
    sims = unit @ (q / np.linalg.norm(q))  # scores all N rows
    k = min(top_k, len(sims))
    if k == 0:
        return []
    top = np.argpartition(-sims, k - 1)[:k]
    if len(np.unique(sids[top])) < len(top):  # repeated sids among the picks
        rep_sims = sims[rep_rows]
        k = min(top_k, len(rep_rows))
        top = rep_rows[np.argpartition(-rep_sims, k - 1)[:k]]
    top = top[np.argsort(-sims[top])]
    return [int(s) for s in sids[top]]


def fast_topk(unit, sids, query, top_k):
    """Exact cosine top-k over pre-normalized rows. Returns the selected rows'
    sids, best first (a sid repeated across rows can appear more than once)."""
    q = np.asarray(query, dtype=np.float32)
    sims = unit @ (q / np.linalg.norm(q))
    k = min(top_k, len(sims))
    if k == 0:
        return []
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    return [int(s) for s in sids[top]]

"""Whole-document probabilities and window reuse for term occlusion."""
from bisect import bisect_right
import re

import numpy as np
from sklearn.preprocessing import normalize

from src.document_nn import BATCH, check_policy, document, embed, encode_chunks

def predict(model, bundle, texts, progress=None):
    check_policy(bundle)
    return bundle['head'].predict_proba(embed(model, texts, progress))


def predict_document(model, bundle, text, on_windows=None):
    """Return the full prediction and information reused by the explainer."""
    check_policy(bundle)
    doc = document(model, text)
    chunks = doc.chunks()
    parts = []
    for start in range(0, len(chunks), BATCH):
        parts.append(encode_chunks(model, chunks[start:start+BATCH]))
        if on_windows:
            on_windows(min(start+BATCH, len(chunks)), len(chunks))
    vectors = np.concatenate(parts)
    pooled = doc.masses @ vectors
    p = bundle["head"].predict_proba(normalize(pooled[None, :]))[0]
    return p, doc, vectors, pooled


def term_deltas(model, bundle, prediction, on_batch=None):
    """Remove each distinct term in all affected windows, holding boundaries fixed."""
    p, doc, vectors, pooled = prediction
    matches = list(re.finditer(r'\S+', doc.text))
    ends = [m.end() for m in matches]
    terms = list(dict.fromkeys(m.group() for m in matches))
    indices = {term: i for i, term in enumerate(terms)}
    # A term can straddle a window boundary or occur in both sides of an overlap.
    owners = [indices[matches[min(bisect_right(ends, a), len(ends)-1)].group()]
              for a, _ in doc.offsets]
    jobs = [(k, term) for k, (a, b) in enumerate(doc.spans)
            for term in sorted(set(owners[a:b]))]
    alternatives = np.tile(pooled, (len(terms), 1))
    for start in range(0, len(jobs), BATCH):
        batch = jobs[start:start+BATCH]
        variants = []
        for k, term in batch:
            a, b = doc.spans[k]
            variants.append([doc.ids[i] for i in range(a, b) if owners[i] != term])
        changed = encode_chunks(model, variants)
        for (k, term), new in zip(batch, changed):
            alternatives[term] += doc.masses[k] * (new - vectors[k])
        if on_batch:
            on_batch(start + len(batch), len(jobs))
    probabilities = bundle["head"].predict_proba(normalize(alternatives))
    return dict(zip(terms, p.max() - probabilities[:, p.argmax()]))

"""Whole-resume encoding shared by training, comparison and explanations."""
from dataclasses import dataclass
from itertools import islice

import numpy as np
from sklearn.preprocessing import normalize

from src.preprocess import clean

WINDOW = 128
OVERLAP = 16
BATCH = 8
POLICY = dict(window=WINDOW, overlap=OVERLAP, pooling="new-token-weighted-mean-l2-v1")

class EmptyDocument(ValueError):
    """No tokens remain after cleaning and tokenization."""


@dataclass
class Document:
    text: str
    ids: list
    offsets: list
    spans: list
    masses: np.ndarray

    def chunks(self):
        return [self.ids[start:end] for start, end in self.spans]


def document(model, text):
    # Tokenize once, with no truncation. Keep offsets for exact occlusion across overlaps.
    tokenizer = model.tokenizer
    text = clean(text)
    data = tokenizer.encode(text, add_special_tokens=False)
    ids = data.ids
    if not ids:
        raise EmptyDocument("No readable tokens in document")
    spans, counts = [], []
    end = 0
    while end < len(ids):
        start = max(0, end - OVERLAP)
        stop = min(start + WINDOW - 2, len(ids))
        spans.append((start, stop))
        counts.append(stop - end)
        end = stop
    return Document(text, ids, data.offsets, spans, np.asarray(counts, dtype=np.float32) / len(ids))


def encode_chunks(model, chunks):
    """Forward token IDs directly to avoid re-tokenizing or clipping partial words."""
    tok = model.tokenizer
    vectors = []
    for first in range(0, len(chunks), BATCH):
        rows = chunks[first:first+BATCH]
        width = max(map(len, rows)) + 2
        if width > WINDOW:
            raise ValueError("Oversize MiniLM window")
        ids = np.full((len(rows), width), tok.token_to_id('<pad>'), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(rows):
            length = len(row) + 2
            ids[i, :length] = [tok.token_to_id('<s>'), *row, tok.token_to_id('</s>')]
            mask[i, :length] = 1
        vectors.append(normalize(model.run(ids, mask)))
    return np.concatenate(vectors)


def embed(model, texts, progress=None):
    iterator = iter(texts)
    pooled = []
    count = 0
    while batch := list(islice(iterator, 32)):
        docs = [document(model, t) for t in batch]
        parts = [part for doc in docs for part in doc.chunks()]
        vectors = encode_chunks(model, parts)
        start = 0
        for doc in docs:
            stop = start + len(doc.spans)
            pooled.append(doc.masses @ vectors[start:stop])
            start = stop
        count += len(parts)
        if progress:
            progress(len(pooled), count)
    return normalize(np.stack(pooled))


def check_policy(bundle):
    if bundle.get("document_policy") != POLICY:
        raise ValueError("Retrain MiniLM with python -m src.train_nn before whole-document inference.")

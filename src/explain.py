from html import escape
from collections import Counter
import numpy as np
from src.classical import fitted_svm
from src.predict_nn import predict_document, term_deltas


def contribution_percentages(weights):
    """Preserve signs and normalize against all terms before any UI filters."""
    total = sum(map(abs, weights.values()))
    return {term: 100 * value / total if total else 0.0 for term, value in weights.items()}


def explain_svm(pipe, text):
    """Attribute the predicted class's linear margin before sigmoid calibration."""
    vec, svm = fitted_svm(pipe)
    normalized = pipe[0].transform([text])
    p = pipe[-1].predict_proba(normalized)[0]
    # Per-class calibration can change the winner compared with the raw margins.
    i = p.argmax()
    x = vec.transform(normalized)
    names = vec.get_feature_names_out()[x.indices]
    terms = x.data * svm.coef_[i, x.indices]
    assert np.isclose(terms.sum() + svm.intercept_[i], svm.decision_function(x)[0, i])
    weights = contribution_percentages(dict(zip(names, terms)))
    words = normalized[0].split()
    counts = Counter(words)
    values = [weights.get(word, 0) / counts[word] for word in words]
    return p, weights, highlight(words, values)

def neural(model, bundle, text, on_batch=None, on_windows=None):
    prediction = predict_document(model, bundle, text, on_windows)
    weights = contribution_percentages(term_deltas(model, bundle, prediction, on_batch))
    words = prediction[1].text.split()
    return prediction[0], weights, highlight(words, [weights[w] for w in words])


def highlight(words, values):
    scale = max(map(abs, values), default=0) or 1
    pieces = []
    for word, value in zip(words, values):
        rgb = '25,175,128' if value > 0 else '235,99,61'
        alpha = .12 + .43 * abs(value)/scale if value else 0
        pieces.append(f'<span title="{value:+.2f}%" style="background:rgba({rgb},{alpha:.3f})">{escape(word)}</span>')
    body = ' '.join(pieces)
    return '<div style="line-height:1.9;overflow-wrap:anywhere">' + body + '</div>'

"""Synthetic examples only. No training or uploaded document is stored here."""
from pathlib import Path
import json
import joblib
import numpy as np
from src.runtime import Encoder, TunedHead, MODELS
from src.document_nn import POLICY

SVM = "Calibrated SVM"
TUNED = "Fine-tuned MiniLM"
FROZEN = "Frozen MiniLM"
DEMO = MODELS.parent / 'demo'
SAMPLES = {
    'Accounting · English': 'accounting',
    'Engineering · English': 'engineering',
    'Informatique · Français': 'informatique',
    'Cuisine · Français': 'cuisine',
}


def models():
    pipe = joblib.load(MODELS/'svm.joblib')
    frozen = joblib.load(MODELS/'frozen.joblib')
    assert list(pipe.classes_) == list(frozen.classes_)
    return pipe, {variant: (Encoder(name), dict(head=head, document_policy=POLICY))
                  for variant, name, head in [(TUNED, 'tuned', TunedHead(pipe.classes_)),
                                               (FROZEN, 'frozen', frozen)]}


def sample_result(key, variant, pipe):
    from src.explain import highlight
    sample = json.loads((DEMO/(key+'.json')).read_text(encoding='utf-8'))
    score, weights = sample[variant]
    words = sample['text'].split()
    return (variant, pipe.classes_, (np.asarray(score), weights,
            highlight(words, [weights[w] for w in words]))), sample['windows']


if __name__ == '__main__':
    from src.explain import contribution_percentages
    from src.predict_nn import predict_document, term_deltas
    from src.preprocess import clean
    pipe, pairs = models()
    for key in SAMPLES.values():
        path = DEMO/(key+'.json')
        text = clean(json.loads(path.read_text(encoding='utf-8'))['text'])
        sample = {'text': text}
        for variant, (model,bundle) in pairs.items():
            prediction = predict_document(model,bundle,text)
            sample['windows'] = len(prediction[1].spans)
            sample[variant] = [prediction[0].tolist(), contribution_percentages(term_deltas(model,bundle,prediction))]
            print(key, variant, pipe.classes_[prediction[0].argmax()], flush=True)
        path.write_text(json.dumps(sample, ensure_ascii=False),encoding='utf-8')

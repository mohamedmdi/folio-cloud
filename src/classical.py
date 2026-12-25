"""Unigram TF-IDF and one full-data linear SVM with out-of-fold calibration."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from src.preprocess import tokens, resume_tokens


def normalize(texts):
    return [" ".join(tokens(text)) for text in texts]


def normalize_resume(texts):
    return [" ".join(resume_tokens(text)) for text in texts]


def calibrated_svm():
    # Only stateless tokenization is shared. Every fold fits its own vocabulary and IDF.
    base = make_pipeline(
        TfidfVectorizer(max_features=30000, min_df=2, max_df=0.90,
                        tokenizer=str.split, token_pattern=None,
                        lowercase=False, sublinear_tf=True),
        LinearSVC(random_state=42),
    )
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    return make_pipeline(
        FunctionTransformer(normalize_resume),
        CalibratedClassifierCV(base, cv=folds, method="sigmoid", ensemble=False),
    )


def fitted_svm(pipe):
    calibration = pipe[-1]
    if not isinstance(calibration, CalibratedClassifierCV) or calibration.ensemble is not False:
        raise ValueError("Expected the calibrated SVM. Run python -m src.train.")
    fitted, = calibration.calibrated_classifiers_
    vectorizer, svm = fitted.estimator[0], fitted.estimator[1]
    if not isinstance(svm, LinearSVC) or not (svm.classes_ == pipe.classes_).all():
        raise ValueError("Incompatible classifier or class order.")
    return vectorizer, svm

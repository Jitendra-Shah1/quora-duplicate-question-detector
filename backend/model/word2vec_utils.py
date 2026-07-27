"""
word2vec_utils.py

Word2Vec-based text vectorization for the Quora Duplicate Question Pairs
project — a drop-in alternative to QuestionPairTfidf (feature_utils.py),
following the exact same fit/transform contract so it can be swapped into
the same ColumnTransformer / Pipeline structure with no other changes.

Cleaning uses ONLY gensim's simple_preprocess (lowercase, strip punctuation,
tokenize, drop very short/long tokens) — matching exactly what was tuned and
validated. feature_utils.preprocessing() (lemmatization-based) is NOT used
anywhere in this file.

Usage (mirrors QuestionPairTfidf usage exactly):
    from word2vec_utils import QuestionPairWord2Vec
    preprocessor = ColumnTransformer([
        ('text', QuestionPairWord2Vec(vector_size=100, window=5, min_count=2),
         ['question1', 'question2']),
        ('numeric', NumericFeatureTransformer(), ['question1', 'question2']),
    ])
"""

import numpy as np
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from sklearn.base import BaseEstimator, TransformerMixin


def _tokenize_simple(text):
    """Cleaning used for ALL Word2Vec training/transforming in this file —
    matches what was actually tuned and validated. Must stay consistent;
    do not swap in feature_utils.preprocessing() here."""
    return simple_preprocess(str(text))


def _average_vector(tokens, w2v_model, dim):
    vectors = [w2v_model.wv[t] for t in tokens if t in w2v_model.wv.key_to_index]
    if len(vectors) == 0:
        return np.zeros(dim)
    return np.mean(vectors, axis=0)


class QuestionPairWord2Vec(BaseEstimator, TransformerMixin):
    """Trains ONE Word2Vec model on the pooled, cleaned (simple_preprocess)
    tokens of question1 + question2, then at transform time represents each
    question as the AVERAGE of its word vectors, and appends the cosine
    similarity between question1's and question2's averaged vectors as one
    extra column.

    Output width = vector_size * 2 + 1 (q1 vector, q2 vector, cosine sim).

    Expects X as a DataFrame with 'question1'/'question2' columns (matches
    QuestionPairTfidf's interface, so it's a drop-in swap in the final
    pipeline's ColumnTransformer).
    """

    def __init__(self, vector_size=100, window=5, min_count=2, sg=0, epochs=10):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg          # 0 = CBOW, 1 = skip-gram
        self.epochs = epochs

    def fit(self, X, y=None):
        q1_tokens = X['question1'].apply(_tokenize_simple)
        q2_tokens = X['question2'].apply(_tokenize_simple)
        corpus = list(q1_tokens) + list(q2_tokens)

        self.w2v_ = Word2Vec(
            sentences=corpus,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            epochs=self.epochs,
            workers=4,
        )
        return self

    def transform(self, X):
        q1_tokens = X['question1'].apply(_tokenize_simple)
        q2_tokens = X['question2'].apply(_tokenize_simple)

        q1_vecs = np.vstack([
            _average_vector(t, self.w2v_, self.vector_size) for t in q1_tokens
        ])
        q2_vecs = np.vstack([
            _average_vector(t, self.w2v_, self.vector_size) for t in q2_tokens
        ])

        norm1 = np.linalg.norm(q1_vecs, axis=1)
        norm2 = np.linalg.norm(q2_vecs, axis=1)
        denom = norm1 * norm2
        denom[denom == 0] = 1e-8
        cos_sim = np.sum(q1_vecs * q2_vecs, axis=1) / denom

        return np.hstack([q1_vecs, q2_vecs, cos_sim.reshape(-1, 1)])


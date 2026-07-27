

import re
import numpy as np
import pandas as pd
import scipy.sparse as sp
import contractions
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from fuzzywuzzy import fuzz
import distance

from sklearn.base import BaseEstimator, TransformerMixin

# Ensure required NLTK resources are present (safe to call repeatedly).
for pkg in ['punkt', 'punkt_tab', 'stopwords', 'wordnet',
            'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng']:
    try:
        nltk.data.find(pkg)
    except LookupError:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

stop_words = set(stopwords.words('english'))
wn = WordNetLemmatizer()

FEATURE_COLUMNS = [
    'q1_character', 'q2_character', 'q1_words', 'q2_words',
    'common_words', 'total_words', 'word_share',
    'cwc_min', 'cwc_max', 'csc_min', 'csc_max', 'ctc_min', 'ctc_max',
    'last_word_eq', 'first_word_eq',
    'abs_length_diff', 'mean_len', 'longest_substring_ratio',
    'fuzz_ratio', 'fuzz_partial_ratio', 'token_sort_ratio', 'token_set_ratio',
]



# Numeric feature engineering - computed on RAW (uncleaned) question text


def _common_words(q1, q2):
    w1 = set(map(lambda x: x.lower().strip(), q1.split()))
    w2 = set(map(lambda x: x.lower().strip(), q2.split()))
    return len(w1.intersection(w2))


def _total_words(q1, q2):
    return len(q1.split()) + len(q2.split())


def _fetch_token_features(q1, q2):
    save_div = 0.0001
    q1_tokens = word_tokenize(q1)
    q2_tokens = word_tokenize(q2)
    token_features = [0] * 8
    if len(q1_tokens) == 0 or len(q2_tokens) == 0:
        return token_features

    q1_words = set(w for w in q1_tokens if w not in stop_words)
    q2_words = set(w for w in q2_tokens if w not in stop_words)
    common_word_count = len(q1_words.intersection(q2_words))

    q1_stop_words = set(w for w in q1_tokens if w in stop_words)
    q2_stop_words = set(w for w in q2_tokens if w in stop_words)
    common_stop_count = len(q1_stop_words.intersection(q2_stop_words))

    common_token_count = len(set(q1_tokens).intersection(set(q2_tokens)))

    token_features[0] = common_word_count / (min(len(q1_words), len(q2_words)) + save_div)
    token_features[1] = common_word_count / (max(len(q1_words), len(q2_words)) + save_div)
    token_features[2] = common_stop_count / (min(len(q1_stop_words), len(q2_stop_words)) + save_div)
    token_features[3] = common_stop_count / (max(len(q1_stop_words), len(q2_stop_words)) + save_div)
    token_features[4] = common_token_count / (min(len(q1_tokens), len(q2_tokens)) + save_div)
    token_features[5] = common_token_count / (max(len(q1_tokens), len(q2_tokens)) + save_div)
    token_features[6] = int(q1_tokens[0].lower() == q2_tokens[0].lower())
    token_features[7] = int(q1_tokens[-1].lower() == q2_tokens[-1].lower())
    return token_features


def _fetch_length_features(q1, q2):
    length_features = [0.0] * 3
    q1_tokens = q1.split()
    q2_tokens = q2.split()
    if len(q1_tokens) == 0 or len(q2_tokens) == 0:
        return length_features

    length_features[0] = abs(len(q1_tokens) - len(q2_tokens))
    length_features[1] = (len(q1_tokens) + len(q2_tokens)) / 2.0
    try:
        strs = list(distance.lcsubstrings(q1, q2))
        length_features[2] = (len(strs[0]) / (min(len(q1), len(q2)) + 1.0)) if strs else 0.0
    except Exception:
        length_features[2] = 0.0
    return length_features


def _fetch_fuzzy_features(q1, q2):
    return [
        fuzz.QRatio(q1, q2),
        fuzz.partial_ratio(q1, q2),
        fuzz.token_sort_ratio(q1, q2),
        fuzz.token_set_ratio(q1, q2),
    ]


def common_words(row):
    return _common_words(row['question1'], row['question2'])


def total_words(row):
    return _total_words(row['question1'], row['question2'])


def fetch_token_features(row):
    return _fetch_token_features(str(row['question1']), str(row['question2']))


def fetch_length_features(row):
    return _fetch_length_features(str(row['question1']), str(row['question2']))


def fetch_fuzzy_features(row):
    return _fetch_fuzzy_features(str(row['question1']), str(row['question2']))


def compute_features_df(X: pd.DataFrame) -> pd.DataFrame:
    """Takes a DataFrame with RAW 'question1'/'question2' columns and returns
    a DataFrame of the 22 engineered numeric features, in FEATURE_COLUMNS
    order - matches the notebook's original per-row .apply() logic exactly."""
    rows = []
    for q1_raw, q2_raw in zip(X['question1'], X['question2']):
        q1, q2 = str(q1_raw), str(q2_raw)
        feats = {}
        feats['q1_character'] = len(q1)
        feats['q2_character'] = len(q2)
        feats['q1_words'] = len(q1.split())
        feats['q2_words'] = len(q2.split())
        feats['common_words'] = _common_words(q1, q2)
        feats['total_words'] = _total_words(q1, q2)
        feats['word_share'] = round(
            feats['common_words'] / feats['total_words'], 2
        ) if feats['total_words'] else 0.0

        tok = _fetch_token_features(q1, q2)
        (feats['cwc_min'], feats['cwc_max'], feats['csc_min'], feats['csc_max'],
         feats['ctc_min'], feats['ctc_max'], feats['last_word_eq'],
         feats['first_word_eq']) = tok

        length = _fetch_length_features(q1, q2)
        (feats['abs_length_diff'], feats['mean_len'],
         feats['longest_substring_ratio']) = length

        fuzzy = _fetch_fuzzy_features(q1, q2)
        (feats['fuzz_ratio'], feats['fuzz_partial_ratio'],
         feats['token_sort_ratio'], feats['token_set_ratio']) = fuzzy

        rows.append(feats)

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# sklearn-compatible transformers, so everything fits in ONE Pipeline object
# ---------------------------------------------------------------------------

class NumericFeatureTransformer(BaseEstimator, TransformerMixin):


    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return compute_features_df(X)



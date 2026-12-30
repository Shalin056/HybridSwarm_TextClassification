"""Text cleaning shared by training and inference.

This must stay identical to preprocess_text() in notebooks/01_data_preprocessing.ipynb:
the vectorizer and models were trained on text cleaned this way.
"""
import string

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

_PUNCTUATION = set(string.punctuation)
_stop_words = None


def _load_stop_words():
    """Return the English stopwords, downloading the NLTK data on first use if it is missing."""
    global _stop_words
    if _stop_words is None:
        for path, package in (('tokenizers/punkt_tab', 'punkt_tab'), ('corpora/stopwords', 'stopwords')):
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(package, quiet=True)
        _stop_words = set(stopwords.words('english'))
    return _stop_words


def clean_text(text):
    """Lowercase, tokenize, and drop stopwords and punctuation."""
    stop_words = _load_stop_words()
    tokens = word_tokenize(text.lower())
    return ' '.join(word for word in tokens if word not in stop_words and word not in _PUNCTUATION)

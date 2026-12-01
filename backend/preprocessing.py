"""Exact NLP preprocessing pipelines (V1 & V2, 100% sans Transformer) matching training."""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for _res, _pkg in [("corpora/stopwords", "stopwords"), ("corpora/wordnet", "wordnet")]:
    try:
        nltk.data.find(_res)
    except LookupError:
        try:
            nltk.download(_pkg, quiet=True)
        except Exception:
            pass

NEGATIONS_AND_CONTRAST = {
    "not", "no", "nor", "never", "neither", "none", "nobody", "nothing",
    "nowhere", "hardly", "barely", "scarcely", "without", "against",
    "but", "however", "although", "though", "yet", "very", "too",
    "more", "most", "less", "least", "cannot",
}

try:
    _EN_STOPWORDS = set(stopwords.words("english"))
except Exception:
    _EN_STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "of", "at", "by", "for",
        "with", "about", "to", "from", "in", "out", "on", "off", "over", "under",
        "and", "or", "it", "its", "this", "that", "these", "those", "i", "me",
        "my", "we", "our", "you", "your", "he", "him", "she", "her", "they", "them",
    }

STOP_WORDS_CLEAN = _EN_STOPWORDS - NEGATIONS_AND_CONTRAST

try:
    _LEMMATIZER = WordNetLemmatizer()
    _LEMMATIZER.lemmatize("tests")
except Exception:
    _LEMMATIZER = None


def _lemmatize(word: str) -> str:
    if _LEMMATIZER is None:
        return word
    try:
        return _LEMMATIZER.lemmatize(word)
    except Exception:
        return word


MAX_LEN_V1 = 150
DOMAIN_MAX_LEN: Dict[str, int] = {
    "AIRLINE": 64,
    "GOP": 64,
    "TECH_ENTITY": 80,
    "IMDB": 160,
    "80k": 128,
}
MAX_CHAR_LEN = 240
CHAR_ALPHABET = " abcdefghijklmnopqrstuvwxyz"
CHAR_VOCAB: Dict[str, int] = {ch: i + 1 for i, ch in enumerate(CHAR_ALPHABET)}


def expand_contractions(text: str) -> str:
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'re\b", " are", text)
    text = re.sub(r"'ve\b", " have", text)
    text = re.sub(r"'ll\b", " will", text)
    text = re.sub(r"'m\b", " am", text)
    text = re.sub(r"'d\b", " would", text)
    return text


def split_hashtags_and_caps(text: str) -> str:
    def _split_tag(match: re.Match) -> str:
        tag = match.group(1)
        parts = re.sub(r"([a-z])([A-Z])", r"\1 \2", tag)
        return " " + parts + " "

    text = re.sub(r"#([A-Za-z0-9_]+)", _split_tag, str(text))
    text = re.sub(r"\b([A-Z]{3,})\b", lambda m: " allcaps " + m.group(1).lower() + " ", text)
    return text


def preprocess_v1(text: str, max_len: int = MAX_LEN_V1) -> List[str]:
    """Exact V1 preprocessing (`preprocess_no_transformer_aug`)."""
    raw = str(text).lower()
    raw = expand_contractions(raw)
    raw = re.sub(r"(:\)|:-\)|:d|:-\]|=\))", " happy ", raw)
    raw = re.sub(r"(:\(|:-\(|:\[|=\()", " sad ", raw)
    raw = re.sub(r"!+", " exclam ", raw)
    raw = re.sub(r"\?+", " quest ", raw)
    raw = re.sub(r"http\S+|www\.\S+", " ", raw)
    raw = re.sub(r"<.*?>", " ", raw)
    raw = re.sub(r"@\w+", " usermention ", raw)
    raw = re.sub(r"#(\w+)", r" \1 ", raw)
    raw = re.sub(r"(.)\1{2,}", r"\1\1", raw)
    raw = re.sub(r"\b\d+\b", " digit ", raw)
    raw = re.sub(r"[^a-z\s]", " ", raw)

    tokens: List[str] = []
    for w in raw.split():
        if w in NEGATIONS_AND_CONTRAST or (w not in STOP_WORDS_CLEAN and len(w) > 1):
            lemma = w if w in NEGATIONS_AND_CONTRAST else _lemmatize(w)
            tokens.append(lemma)
    return tokens[:max_len]


def preprocess_v2(text: str, max_len: int = 128) -> Tuple[List[str], str]:
    """Exact V2 preprocessing (`preprocess_v2`) returning (tokens, clean_str)."""
    raw = split_hashtags_and_caps(text)
    raw = raw.lower()
    raw = expand_contractions(raw)
    raw = re.sub(r"(:\)|:-\)|:d|:-\]|=\))", " happy ", raw)
    raw = re.sub(r"(:\(|:-\(|:\[|=\()", " sad ", raw)
    raw = re.sub(r"!+", " exclam ", raw)
    raw = re.sub(r"\?+", " quest ", raw)
    raw = re.sub(r"http\S+|www\.\S+", " ", raw)
    raw = re.sub(r"<.*?>", " ", raw)
    raw = re.sub(r"@\w+", " usermention ", raw)
    raw = re.sub(r"(.)\1{2,}", r"\1\1", raw)
    raw = re.sub(r"\b\d+\b", " digit ", raw)
    clean_str = re.sub(r"[^a-z\s]", " ", raw)
    clean_str = re.sub(r"\s+", " ", clean_str).strip()

    tokens: List[str] = []
    for w in clean_str.split():
        if w in NEGATIONS_AND_CONTRAST or w == "allcaps" or (w not in STOP_WORDS_CLEAN and len(w) > 1):
            lemma = w if (w in NEGATIONS_AND_CONTRAST or w == "allcaps") else _lemmatize(w)
            tokens.append(lemma)
    return tokens[:max_len], clean_str[:MAX_CHAR_LEN]


def encode_v1(tokens: List[str], vocab: Dict[str, int], max_len: int = MAX_LEN_V1) -> List[int]:
    ids = [int(vocab.get(w, 1)) for w in tokens[:max_len]]
    ids += [0] * (max_len - len(ids))
    return ids


def encode_v2(
    tokens: List[str],
    clean_str: str,
    vocab: Dict[str, int],
    max_len: int,
) -> Tuple[List[int], List[int]]:
    w_ids = [int(vocab.get(w, 1)) for w in tokens[:max_len]]
    w_ids += [0] * (max_len - len(w_ids))

    c_ids = [CHAR_VOCAB.get(ch, 0) for ch in str(clean_str)[:MAX_CHAR_LEN]]
    c_ids += [0] * (MAX_CHAR_LEN - len(c_ids))
    return w_ids, c_ids

"""Normalizarea textului si extragerea de n-grame.

Aceeasi functie `normalize_term` se foloseste peste tot (CSO, candidati, holdout),
altfel "Neural Networks" si "neural network" ar parea concepte diferite.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Iterator

# Stopwords englezesti + cuvinte generice din abstracte stiintifice.
# Un n-gram NU are voie sa inceapa sau sa se termine cu unul dintre ele.
STOPWORDS = frozenset("""
a an the and or but if then else of in on at to for from by with without within into onto over under
between among through during before after above below up down out off than as is are was were be been
being have has had do does did can could may might must shall should will would this that these those
it its we our us you your they their them he she his her i my me not no nor so such very also only
both each either neither all any some many much more most other another same new novel recent
which who whom whose what when where why how there here via using use used uses based approach approaches
method methods paper propose proposed present presents show shows shown result results study studies
problem problems work works task tasks model models framework frameworks system systems technique techniques
performance experiments experimental state art existing different various several significant significantly
however moreover furthermore thus therefore while although even well first second one two three
baseline baselines benchmark benchmarks outperform outperforms outperforming improve improves improved
improvement improvements enable enables combine combines combined robust context application applications
advance advances challenge challenges open discuss discusses relate relates survey outline standard
demonstrate demonstrates achieve achieves effective efficient large small high low good better best
important key main general specific able allow allows provide provides including include includes
introduce introduces introduced across propose proposes novel new address addresses addressed
consider considers considered obtain obtains obtained achieve achieved leverage leverages
""".split())

INNER_OK = frozenset({"of"})

_LATEX_INLINE =re.compile(r"\$[^$]{0,200}\$")
_LATEX_CMD = re.compile(r"\\[a-zA-Z]+(\{[^}]*\})?")
_URL = re.compile(r"https?://\S+")
_NON_WORD = re.compile(r"[^a-z0-9\- ]+")
_SPACES = re.compile(r"\s+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]*[a-z0-9]|[a-z]")   # pastreaza "3d", "5g", "2d-3d"


def clean_abstract(text: str | None) -> str:
    """Curata un abstract arXiv: scoate LaTeX, URL-uri, spatii multiple."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = _URL.sub(" ", t)
    t = _LATEX_INLINE.sub(" ", t)
    t = _LATEX_CMD.sub(" ", t)
    t = t.replace("\n", " ")
    return _SPACES.sub(" ", t).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def tokenize(text: str) -> list[str]:
    """Tokenizare simpla, lowercase, pastreaza cratimele (ex. 'self-supervised')."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = _NON_WORD.sub(" ", t)
    return _TOKEN.findall(t)


def singularize(word: str) -> str:
    """Singularizare euristica, suficienta pentru termeni tehnici englezesti.

    networks -> network, queries -> query, analyses -> analysis, processes -> process.
    Nu atinge cuvinte scurte sau terminate in 'ss'/'us'/'is' (ex. 'analysis', 'bus').
    """
    w = word
    if len(w) <= 3 or w.endswith(("ss", "us", "is", "ics")):
        return w
    if w.endswith("yses"):
        return w[:-4] + "ysis"
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("s's"):
        return w[:-1]
    return w


def normalize_term(term: str) -> str:
    """Forma canonica a unui termen: lowercase, fara punctuatie, ultimul cuvant singularizat.

    'Neural Networks' -> 'neural network'; 'Large-Language Models' -> 'large-language model'.
    Underscore-urile din URI-urile CSO devin spatii.
    """
    t = term.replace("_", " ")
    toks = tokenize(t)
    if not toks:
        return ""
    toks[-1] = singularize(toks[-1])
    return " ".join(toks)


def iter_ngrams(tokens: list[str], n_min: int = 1, n_max: int = 4) -> Iterator[tuple[int, str]]:
    """Genereaza (n, ngram) valide: fara stopword la margini, fara token pur numeric."""
    L = len(tokens)
    for i in range(L):
        if tokens[i] in STOPWORDS or tokens[i].isdigit():
            continue
        for n in range(n_min, n_max + 1):
            j = i + n
            if j > L:
                break
            gram = tokens[i:j]
            if gram[-1] in STOPWORDS or gram[-1].isdigit():
                continue
            if any(g.isdigit() for g in gram):
                continue
            # in interior permitem doar "of" (ex. "internet of things")
            if any(g in STOPWORDS and g not in INNER_OK for g in gram[1:-1]):
                continue
            if n == 1 and len(gram[0]) < 4:
                continue
            yield n, " ".join(gram)


def doc_ngrams(text: str, n_min: int = 1, n_max: int = 4) -> set[str]:
    """Setul de n-grame normalizate dintr-un document (pentru frecventa pe documente)."""
    out: set[str] = set()
    for sent in split_sentences(text):
        for _, g in iter_ngrams(tokenize(sent), n_min, n_max):
            out.add(normalize_term(g))
    out.discard("")
    return out


def find_term_sentences(text: str, terms: set[str], n_max: int = 4) -> Iterator[tuple[str, str]]:
    """Pentru un document, intoarce (termen, propozitie) pentru fiecare termen din `terms` gasit.

    Cautarea se face prin n-grame normalizate, deci e O(lungime document), nu O(nr. termeni).
    """
    for sent in split_sentences(text):
        found = set()
        for _, g in iter_ngrams(tokenize(sent), 1, n_max):
            ng = normalize_term(g)
            if ng in terms and ng not in found:
                found.add(ng)
                yield ng, sent


def head_word(term: str) -> str:
    """Cuvantul-cap al unei sintagme nominale englezesti = ultimul cuvant."""
    toks = term.split()
    return toks[-1] if toks else ""


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

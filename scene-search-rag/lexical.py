"""BM25 из дипломного проекта. Русские слова приводим к начальной форме."""

import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pymorphy3

morph = pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=100_000)
def lemma(word: str):
    return morph.parse(word)[0].normal_form.replace("ё", "е")


def tokenize(text: str):
    words = re.findall(r"[а-яё0-9]+", text.lower())
    return [lemma(word) for word in words if len(word) > 1]


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = [Counter(tokenize(text)) for text in texts]
        self.lengths = np.array([sum(doc.values()) for doc in self.docs])
        self.avg_len = self.lengths.mean()
        n = len(self.docs)
        df = Counter()
        for doc in self.docs:
            df.update(doc.keys())
        self.idf = {word: np.log((n - freq + 0.5) / (freq + 0.5) + 1)
                    for word, freq in df.items()}

    def scores(self, query):
        results = np.zeros(len(self.docs))
        for term in sorted(set(tokenize(query))):
            if term not in self.idf:
                continue
            for i, doc in enumerate(self.docs):
                tf = doc.get(term, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                    results[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return results

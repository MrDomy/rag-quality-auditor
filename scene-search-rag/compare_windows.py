"""Проверка длины и перекрытия окон на 75 сценах с одним и тем же BM25."""

import csv
from collections import defaultdict
from statistics import mean

from corpus import load_corpus
from evaluate import DATA, ROOT, RUNS, query_metrics, read_jsonl, read_labels
from retriever import Retriever


def main():
    docs = read_jsonl(DATA / "corpus.jsonl", "doc_id")
    queries = read_jsonl(DATA / "queries.jsonl", "query_id")
    labels = read_labels(queries, docs)
    original = {(d["title"], d["number"]): did for did, d in docs.items()}
    # Индексы слов начинаются с нуля. Правая граница не входит в цитату.
    spans = defaultdict(list)
    with (DATA / "qrels/scene_spans.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            title = docs[row["book_id"] + "_c0001"]["title"]
            spans[row["query_id"]].append((title, int(row["start_word"]), int(row["end_word"])))
    if set(spans) != {q for q, item in queries.items() if item["scenario"] == "scene"}:
        raise ValueError("Проверьте соответствие сцен и запросов.")

    rows = []
    for size, overlap in [(150, 30), (100, 30), (200, 30), (150, 10), (150, 50)]:
        chunks = load_corpus(ROOT / "data", size, overlap)
        if (size, overlap) == (150, 30):
            for c in chunks:
                if docs[original[c.title, c.number]]["text"] != c.text:
                    raise ValueError("Библиотека изменилась. Проверьте смещения слов.")
        search = Retriever(chunks, ROOT / ".cache", "lexical")
        scores = []
        for qid, anchors in spans.items():
            # Подходит любое окно, целиком содержащее отмеченную часть сцены.
            gold = {}
            for c in chunks:
                left = (c.number - 1) * (size - overlap)
                if any(c.title == title and left <= start and end <= left + size
                       for title, start, end in anchors):
                    gold[c] = 1
            if not gold:
                raise ValueError(f"Потеряна сцена {qid}")
            if (size, overlap) == (150, 30):
                expected = {d for d, v in labels[qid].items() if v}
                if {original[c.title, c.number] for c in gold} != expected:
                    raise ValueError(f"Не совпадает исходная разметка для {qid}")
            results = search.search(queries[qid]["text"])
            scores.append(query_metrics([r.chunk for r in results], gold))
        rows.append([size, overlap, len(chunks), len(scores),
                     mean(s["Precision@5"] for s in scores),
                     mean(s["Recall@5"] for s in scores),
                     mean(s["RR@5"] for s in scores)])
        print(rows[-1])
    RUNS.mkdir(exist_ok=True)
    with (RUNS / "bm25_windows.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(["size", "overlap", "chunks", "queries", "Precision@5", "Recall@5", "MRR@5"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()

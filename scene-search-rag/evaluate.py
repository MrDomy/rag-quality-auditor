"""Локальная оценка поиска по фрагментам из зафиксированной библиотеки."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from corpus import Chunk

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "benchmark"
RUNS = DATA / "runs"
QRELS = DATA / "qrels" / "test_pooled.tsv"
K = 5


def read_jsonl(path, key):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row[key] in rows:
            raise ValueError(f"Повтор идентификатора {row[key]} в {path}")
        rows[row[key]] = row
    return rows


def read_labels(queries, docs, path=QRELS):
    labels = {qid: {} for qid in queries}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            qid, did = row["query_id"], row["doc_id"]
            if qid not in queries or did not in docs or row["score"] not in {"0", "1"}:
                raise ValueError(f"Некорректная строка Qrels: {row}")
            if did in labels[qid]:
                raise ValueError(f"Повтор пары {qid}, {did}")
            labels[qid][did] = int(row["score"])
    for qid, scores in labels.items():
        if 1 not in scores.values():
            raise ValueError(f"Нет эталонных фрагментов для {qid}")
    return labels


def query_metrics(ranking, labels):
    """Считаем совпадения с известными эталонами. Позиции начинаются с единицы."""
    relevant = {did for did, score in labels.items() if score == 1}
    ranks = [i for i, did in enumerate(ranking[:K], 1) if did in relevant]
    return {
        f"Precision@{K}": len(ranks) / K,
        f"Recall@{K}": len(ranks) / len(relevant),
        f"RR@{K}": 1 / ranks[0] if ranks else 0.0,
    }


def summarize(groups):
    summary = {}
    for scenario, items in groups.items():
        summary[scenario] = {
            "queries": len(items),
            "unjudged": sum(item["unjudged"] for item in items),
            f"Precision@{K}": mean(item[f"Precision@{K}"] for item in items),
            f"Recall@{K}": mean(item[f"Recall@{K}"] for item in items),
            f"MRR@{K}": mean(item[f"RR@{K}"] for item in items),
        }
    return summary


def main():
    from retriever import MODEL_NAME, Retriever

    docs = read_jsonl(DATA / "corpus.jsonl", "doc_id")
    queries = read_jsonl(DATA / "queries.jsonl", "query_id")
    labels = read_labels(queries, docs)
    chunks = [Chunk(d["title"], d["number"], d["text"]) for d in docs.values()]
    ids = dict(zip(chunks, docs))
    if len(ids) != len(docs) or len(docs) < K:
        raise ValueError("Проверьте уникальность и количество фрагментов.")
    retriever = Retriever(chunks, ROOT / ".cache")

    rows = []
    groups = defaultdict(list)
    per_query = {}
    for qid, query in queries.items():
        results = retriever.search(query["text"], k=K)
        ranking = [ids[result.chunk] for result in results]
        if len(results) != K or len(set(ranking)) != K:
            raise ValueError(f"Ожидалось {K} разных результатов для {qid}")
        for rank, result in enumerate(results, 1):
            did = ids[result.chunk]
            rows.append((qid, did, result.score, rank, labels[qid].get(did, "")))
        per_query[qid] = {
            "scenario": query["scenario"],
            "unjudged": sum(did not in labels[qid] for did in ranking),
            **query_metrics(ranking, labels[qid]),
        }
        groups[query["scenario"]].append(per_query[qid])

    summary = summarize(groups)

    report = {
        "model": MODEL_NAME,
        "k": K,
        "chunks": len(chunks),
        "sha256": {
            path.relative_to(DATA).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (DATA / "corpus.jsonl", DATA / "queries.jsonl", QRELS)
        },
        "summary": summary,
        "per_query": per_query,
    }
    RUNS.mkdir(exist_ok=True)
    with (RUNS / "v1_semantic.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(["query_id", "doc_id", "score", "rank", "relevance"])
        writer.writerows(rows)
    (RUNS / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

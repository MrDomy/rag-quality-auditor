"""Сравнение поиска. Запуск с --rescore повторяет расчёт по сохранённой выдаче."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict

from corpus import Chunk, load_corpus
from evaluate import DATA, K, ROOT, RUNS, query_metrics, read_jsonl, read_labels, summarize
from retriever import MODEL_NAME, RERANKER, RRF_CONSTANT, RRF_DEPTH, Reranker, Retriever, fuse

POOL = DATA / "qrels" / "test_comparison.tsv"
N = 20
OUTPUT = RUNS / "comparison.tsv"


def demo():
    folder = ROOT / "demo"
    chunks = load_corpus(folder)
    retriever = Retriever(chunks, ROOT / ".cache", "lexical")
    metrics = []
    with (folder / "queries.tsv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            target = int(row["chunk"])
            if not 1 <= target <= len(chunks):
                raise ValueError(f"Нет фрагмента {target} в демонстрационном рассказе.")
            hits = retriever.search(row["question"], k=K)
            ranking = [hit.chunk.number for hit in hits]
            print(f"{row['question']}\nЭталон: {target}. Выдача: {ranking}")
            metrics.append({"unjudged": 0, **query_metrics(ranking, {target: 1})})
    print(json.dumps(summarize({"scene": metrics}), indent=2))


def search(queries, docs):
    chunks = load_corpus(ROOT / "data")
    ids = {Chunk(d["title"], d["number"], d["text"]): i for i, d in docs.items()}
    if any(chunk not in ids for chunk in chunks):
        raise ValueError("Библиотека отличается от корпуса, по которому делали разметку.")
    retriever = Retriever(chunks, ROOT / ".cache", "hybrid")
    reranker = Reranker()
    rows = []
    for qid, query in queries.items():
        text = query["text"]
        semantic = retriever.search(text, RRF_DEPTH, "semantic")
        lexical = retriever.search(text, RRF_DEPTH, "lexical")
        hybrid = fuse(semantic, lexical)[:RRF_DEPTH]
        reranked = reranker.rerank(text, hybrid[:N], K)
        for method, hits in [("semantic", semantic), ("lexical", lexical),
                             ("hybrid", hybrid), ("hybrid_rerank", reranked)]:
            for rank, hit in enumerate(hits, 1):
                rows.append([method, qid, ids[hit.chunk], rank, hit.score])
        print(qid, flush=True)
    RUNS.mkdir(exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(["method", "query_id", "doc_id", "rank", "score"])
        writer.writerows(rows)


def score(queries, doc_ids, corpus_hash):
    labels = read_labels(queries, doc_ids, POOL)
    rankings = defaultdict(lambda: defaultdict(list))
    with OUTPUT.open(encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            ranking = rankings[row["method"]][row["query_id"]]
            did = row["doc_id"]
            if did not in doc_ids or did in ranking or int(row["rank"]) != len(ranking) + 1:
                raise ValueError(f"Ошибка в выдаче: {row}")
            ranking.append(did)

    if set(rankings) != {"semantic", "lexical", "hybrid", "hybrid_rerank"}:
        raise ValueError("Для сравнения нужны результаты четырёх методов поиска.")
    hashes = {"corpus.jsonl": corpus_hash}
    for path in (DATA / "queries.jsonl", POOL, OUTPUT):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {
        "semantic": MODEL_NAME, "reranker": RERANKER, "rerank_candidates": N,
        "rrf_constant": RRF_CONSTANT, "rrf_depth": RRF_DEPTH, "k": K,
        "sha256": hashes,
        "methods": {},
    }
    for method, results in rankings.items():
        groups = defaultdict(list)
        for qid, query in queries.items():
            top = results[qid][:K]
            if len(top) != K:
                raise ValueError(f"Короткая выдача для {method}, {qid}")
            item = query_metrics(top, labels[qid])
            item["unjudged"] = sum(d not in labels[qid] for d in top)
            if query["scenario"] == "recommendation" and item["unjudged"]:
                raise ValueError(f"Дополните разметку для {method}, {qid}")
            groups[query["scenario"]].append(item)
        report["methods"][method] = summarize(groups)
    (RUNS / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report["methods"], indent=2))


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Проверить BM25 на демонстрационном рассказе")
    mode.add_argument("--rescore", action="store_true", help="Прочитать готовую выдачу")
    args = parser.parse_args()
    if args.demo:
        demo()
        return

    queries = read_jsonl(DATA / "queries.jsonl", "query_id")
    if args.rescore:
        index = json.loads((DATA / "corpus_ids.json").read_text(encoding="utf-8"))
        score(queries, set(index["doc_ids"]), index["corpus_sha256"])
        return

    corpus = DATA / "corpus.jsonl"
    if not corpus.exists() or not (ROOT / "data").is_dir():
        parser.error("Для полного поиска нужны data/ и benchmark/corpus.jsonl. Доступны --demo и --rescore.")
    docs = read_jsonl(corpus, "doc_id")
    search(queries, docs)
    score(queries, set(docs), hashlib.sha256(corpus.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

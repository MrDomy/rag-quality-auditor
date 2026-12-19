"""Поиск по описанию сцены и подготовка запроса для RAG Quality Auditor."""

import argparse
import json
import sys
from pathlib import Path

import openai

from corpus import SNAPSHOT, load_corpus, read_jsonl, snapshot_chunks
from generator import generate_answer
from retriever import METHODS, RRF_DEPTH, Reranker, Retriever

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Поиск сцен в литературе")
    parser.add_argument("question", help="Описание сцены или вопрос о произведении")
    parser.add_argument("--data", type=Path, help="Папка с TXT для поиска по своей библиотеке")
    parser.add_argument("--method", choices=METHODS, default="hybrid", help="Метод поиска (по умолчанию hybrid)")
    parser.add_argument("--rerank", type=int, metavar="N", help="Переоценить N кандидатов и оставить до пяти")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env", help="Настройки генератора")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--search-only", action="store_true", help="Показать фрагменты без вызова LLM")
    mode.add_argument("--output", type=Path, help="Сохранить JSON для POST /evaluate в новый файл")
    args = parser.parse_args()
    question = args.question.strip()
    if not question:
        parser.error("Введите описание сцены.")
    if args.rerank is not None and not 5 <= args.rerank <= RRF_DEPTH:
        parser.error(f"Для реранжирования укажите от 5 до {RRF_DEPTH} кандидатов.")
    if args.output and args.output.exists():
        parser.error(f"Файл {args.output} уже существует. Укажите новое имя.")

    try:
        if args.data is not None:
            corpus = load_corpus(args.data)
        elif any((ROOT / "data").glob("*.txt")):
            corpus = load_corpus(ROOT / "data")
        else:
            corpus = snapshot_chunks(read_jsonl(SNAPSHOT, "doc_id"))
        retriever = Retriever(corpus, ROOT / ".cache", args.method)
        hits = retriever.search(question, args.rerank or 5)
        if not hits:
            print("Нет совпадений. Уточните запрос или попробуйте другой метод поиска.")
            return 0
        if args.rerank:
            hits = Reranker().rerank(question, hits)
        chunks = [hit.chunk.format_source() for hit in hits]
        print(f"В библиотеке {len(corpus)} фрагментов. Выбрано {len(hits)}.")
        for rank, (hit, block) in enumerate(zip(hits, chunks), 1):
            print(f"{rank}. {hit.score:.4f}  {block if args.search_only else block.splitlines()[0]}")
        if args.search_only:
            return 0

        print("Передаю найденные фрагменты генератору...", flush=True)
        answer = generate_answer(question, chunks, args.env_file)
        print(answer)
        if args.output:
            payload = {"question": question, "chunks": chunks, "rag_answer": answer}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as file:
                json.dump(payload, file, ensure_ascii=False, indent=2)
            print(f"Запрос для аудитора сохранён в {args.output}")
        return 0
    except openai.RateLimitError:
        print(f"HTTP 429. Прогон остановлен на генерации для запроса «{question}».", file=sys.stderr)
        return 1
    except openai.APIStatusError as error:
        print(f"Ошибка генерации. HTTP {error.status_code}.", file=sys.stderr)
        return 1
    except openai.OpenAIError as error:
        print(f"Ошибка подключения к генератору: {type(error).__name__}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

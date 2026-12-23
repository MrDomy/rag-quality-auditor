import argparse
import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from .data import load_documents, load_run
from .loop import Investigation
from .tools import Tools

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Расследование одного сохранённого прогона RAG")
    parser.add_argument("run", type=Path, help="JSON или CSV с ответами RAG")
    parser.add_argument("task", help="Вопрос инженера")
    parser.add_argument("--docs", type=Path, help="Каталог с TXT")
    parser.add_argument("--gold", type=Path, help="Эталонные оценки по ID")
    args = parser.parse_args()
    try:
        cases = load_run(args.run, args.gold)
        docs = load_documents(args.docs)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Проверь файлы и формат прогона ({type(exc).__name__})")
    load_dotenv(ROOT / ".env")
    for key in ("LLM_MODEL", "LLM_API_KEY", "LLM_BASE_URL"):
        if not os.getenv(key):
            parser.error(f"Отсутствует {key}")
    directory = ROOT / "reports" / uuid4().hex
    if directory.parent.resolve() != directory.parent:
        parser.error("reports не должен быть ссылкой")
    directory.mkdir(parents=True)
    investigation = Investigation(Tools(cases, docs, directory))
    print(f"Журнал и отчёт в {directory}")
    try:
        with OpenAI(
            api_key=os.environ["LLM_API_KEY"],
            base_url=os.environ["LLM_BASE_URL"],
            timeout=150,
            max_retries=0,
        ) as client:
            result = investigation.run(client, os.environ["LLM_MODEL"], args.task)
    except OpenAIError as exc:
        parser.exit(1, f"Ошибка сервиса модели ({type(exc).__name__})\n")
    print(result)
    print(f"Шагов {investigation.steps}, проверок {investigation.audits}")


if __name__ == "__main__":
    main()

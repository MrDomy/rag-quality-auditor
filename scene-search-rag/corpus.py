"""Загрузка произведений и разбиение на перекрывающиеся фрагменты."""

import json
from dataclasses import dataclass
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent / "benchmark" / "corpus.jsonl"
SNAPSHOT_STEP = 120


@dataclass(frozen=True)
class Chunk:
    title: str
    number: int
    text: str

    def format_source(self) -> str:
        return f"Произведение «{self.title}», фрагмент {self.number}\n{self.text}"


def read_jsonl(path, key):
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        if row[key] in rows:
            raise ValueError(f"Повтор идентификатора {row[key]} в {path}")
        rows[row[key]] = row
    return rows


def split_books(books, size: int, overlap: int) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Перекрытие должно быть от нуля до размера фрагмента минус один.")

    chunks = []
    for title, words in books:
        for number, start in enumerate(range(0, len(words), size - overlap), 1):
            text = " ".join(words[start : start + size])
            chunks.append(Chunk(title, number, text))
            if start + size >= len(words):
                break

    return chunks


def load_corpus(folder: Path, size: int = 150, overlap: int = 30) -> list[Chunk]:
    if not folder.is_dir():
        raise ValueError(f"Папка с текстами не найдена: {folder}")
    books = (
        (path.stem, path.read_text(encoding="utf-8-sig").split())
        for path in sorted(folder.glob("*.txt")) if path.is_file()
    )
    chunks = split_books(books, size, overlap)
    if not chunks:
        raise ValueError(f"Добавьте хотя бы один непустой файл TXT в {folder}.")
    return chunks


def snapshot_chunks(docs, size: int = 150, overlap: int = 30) -> list[Chunk]:
    """Собираем тексты без повторов на стыках, затем нарезаем с нужным шагом."""
    books = {}
    for doc_id, doc in docs.items():
        words = books.setdefault(doc["title"], [])
        part = doc["text"].split()
        start = (doc["number"] - 1) * SNAPSHOT_STEP
        common = len(words) - start
        if start < 0 or common < 0 or not part or words[start:] != part[:common]:
            raise ValueError(f"Нарушен порядок или перекрытие фрагментов у {doc_id}")
        words.extend(part[common:])
    if not books:
        raise ValueError("Снимок корпуса пуст.")
    return split_books(books.items(), size, overlap)

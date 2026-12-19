"""Загрузка произведений и разбиение на перекрывающиеся фрагменты."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    title: str
    number: int
    text: str

    def format_source(self) -> str:
        return f"Произведение «{self.title}», фрагмент {self.number}\n{self.text}"


def load_corpus(folder: Path, size: int = 150, overlap: int = 30) -> list[Chunk]:
    if not folder.is_dir():
        raise ValueError(f"Папка с текстами не найдена: {folder}")
    if not 0 <= overlap < size:
        raise ValueError("Перекрытие должно быть от нуля до размера фрагмента минус один.")

    chunks = []
    for path in sorted(folder.glob("*.txt")):
        if not path.is_file():
            continue
        words = path.read_text(encoding="utf-8-sig").split()
        for number, start in enumerate(range(0, len(words), size - overlap), 1):
            text = " ".join(words[start : start + size])
            chunks.append(Chunk(path.stem, number, text))
            if start + size >= len(words):
                break

    if not chunks:
        raise ValueError(f"Добавьте хотя бы один непустой файл TXT в {folder}.")
    return chunks

"""Маленький поиск по словам и генерация по одному найденному фрагменту."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

PROMPT = """Ты отвечаешь по справочнику вымышленной организации. Используй только переданный
фрагмент. Сверь точное название и номер объекта из вопроса с фрагментом. Если объект
другой или данных мало, скажи, что информации о запрошенном объекте недостаточно.
Отвечай по-русски одним предложением без рассуждений."""


def retrieve(question, entries, pattern=r"\w+"):
    def words(text):
        return set(re.findall(pattern, text.casefold()))

    terms = words(question)
    return max(entries, key=lambda entry: len(terms & words(entry)))


@dataclass(frozen=True)
class Pipeline:
    docs: tuple[str, ...]
    retrieve: Callable[[str, bool], str]
    prompt: Callable[[bool], str]
    # id, вопрос, эталонная деталь. Эталоны не передаются моделям.
    questions: tuple[tuple[str, str, str], ...]
    target: str

    def run(self, question: str, generate: Callable[[str, str], str], broken: bool = True):
        chunks = [self.retrieve(question, broken)]
        payload = {"question": question, "chunks": chunks}
        answer = generate(self.prompt(broken), json.dumps(payload, ensure_ascii=False))
        return {**payload, "rag_answer": answer}

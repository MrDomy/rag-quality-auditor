import argparse
import csv
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

URL = "http://127.0.0.1:8000/evaluate"

CLIENT_TIMEOUT = 150.0  # у провайдера 120 с на попытку
MAX_ATTEMPTS = 2
RETRY_WAIT_SEC = 5
PAUSE_SEC = 1.5  # пауза между примерами, чтобы не упереться в лимит запросов в минуту
METRICS = ("faithfulness", "answer_relevance", "context_relevance")
COLUMNS = [
    "id",
    "категория",
    "запрос",
    "результат",
    "статус",
    "время_сек",
    *METRICS,
    "reasoning",
    "эталон",
    "заметка",
]

def call_api(client, payload):
    """Отправляет один пример. Возвращает (статус, текст ответа, секунды последней попытки)."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = time.perf_counter()
        try:
            response = client.post(URL, json=payload, timeout=CLIENT_TIMEOUT)
        except httpx.HTTPError as e:
            elapsed = round(time.perf_counter() - start, 2)
            return "нет ответа", f"{type(e).__name__}: {e}", elapsed
        elapsed = round(time.perf_counter() - start, 2)
        if response.status_code == 502 and attempt < MAX_ATTEMPTS:
            print(f"  сервис вернул 502, повтор через {RETRY_WAIT_SEC} с...")
            time.sleep(RETRY_WAIT_SEC)
            continue
        return response.status_code, response.text, elapsed

def make_row(item, status, body, elapsed):
    row = {
        "id": item["id"],
        "категория": item.get("category", ""),
        "запрос": json.dumps(item["payload"], ensure_ascii=False),
        "результат": body,
        "статус": status,
        "время_сек": elapsed,
        "эталон": json.dumps(item["expected"], ensure_ascii=False) if "expected" in item else "",
        "заметка": item.get("note", ""),
    }
    if status == 200:
        result = json.loads(body)
        for name in (*METRICS, "reasoning"):
            row[name] = result[name]
    return row

def load_rows(path):
    """Сохраняем и успешные ответы, и ещё не повторённые ошибки."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def save(path, rows):
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8-sig", newline="", delete_on_close=False
    ) as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        f.close()
        Path(f.name).replace(path)

def reusable(row, item):
    if not row or str(row["статус"]) != "200":
        return False
    try:
        return json.loads(row["запрос"]) == item["payload"]
    except (TypeError, json.JSONDecodeError):
        return False


def print_agreement(rows, data):
    for metric in METRICS:
        differences = [
            abs(int(rows[str(item["id"])][metric]) - item["expected"][metric])
            for item in data
            if reusable(rows.get(str(item["id"])), item)
            and isinstance(item.get("expected"), dict)
            and type(item["expected"].get(metric)) is int
        ]
        if differences:
            exact = differences.count(0)
            close = sum(delta <= 1 for delta in differences)
            print(f"{metric}: совпало {exact}/{len(differences)}, в пределах ±1 {close}/{len(differences)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label", help="название файла, куда будет сохранена таблица. Например v1_baseline")
    parser.add_argument("--dataset", default="dataset.json")
    parser.add_argument("--limit", type=int, help="прогнать только первые N примеров")
    args = parser.parse_args()

    with open(args.dataset, encoding="utf-8") as f:
        data = json.load(f)[:args.limit]

    out_path = Path("result") / f"{args.label}.csv"
    out_path.parent.mkdir(exist_ok=True)
    rows = load_rows(out_path)

    with httpx.Client(timeout=CLIENT_TIMEOUT) as client:
        for i, item in enumerate(data, 1):
            key = str(item["id"])
            previous = rows.get(key)
            if reusable(previous, item):
                metadata = {
                    "эталон": json.dumps(item["expected"], ensure_ascii=False) if "expected" in item else "",
                    "категория": item.get("category", ""),
                    "заметка": item.get("note", ""),
                }
                if any(previous[k] != v for k, v in metadata.items()):
                    previous.update(metadata)
                    save(out_path, rows.values())
                print(f"[{i}/{len(data)}] {item['id']}: уже есть, пропускаю")
                continue
            status, body, elapsed = call_api(client, item["payload"])
            print(f"[{i}/{len(data)}] {item['id']}: {status}, {elapsed} с")
            rows[key] = make_row(item, status, body, elapsed)
            save(out_path, rows.values())

            if status == 429:
                print("Лимит провайдера исчерпан, останавливаюсь. Запустите позже с той же меткой.")
                break
            time.sleep(PAUSE_SEC)

    ok = sum(reusable(rows.get(str(item["id"])), item) for item in data)
    print_agreement(rows, data)
    print(f"Готово: {ok} из {len(data)} успешно, файл {out_path}")


if __name__ == "__main__":
    main()


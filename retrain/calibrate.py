"""Оценка вероятности ответа «Да» по разметке обучающих деталей."""
import argparse
import json
from pathlib import Path

from retrain.features import FEATURES, PARTS

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "03_final/agent"
TABLE = AGENT / "likelihoods.json"
FORMS = ("parts_a", "parts_b", "extra_topics")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_labels():
    """В каждой анкете свой список номеров. Объединяем по названиям деталей."""
    splits = read(ROOT / "01_rk1_sft/training/manifest.json")["splits"]
    train = set(splits["train"]["parts"])
    held_out = set(splits["val"]["parts"]) | set(splits["test"]["parts"])
    if train & held_out or train | held_out != set(PARTS):
        raise ValueError("Разбиение деталей не согласовано с каталогом")
    rows = {}
    for name in FORMS:
        form = read(AGENT / "labels" / f"{name}.json")
        labels = read(AGENT / "labels" / f"{name}_labels.json")
        parts = {int(i): part for i, part in form["parts"].items()}
        if len(set(parts.values())) != len(parts) or labels.keys() != form["features"].keys():
            raise ValueError(f"{name} — дубли деталей или неполный набор признаков")
        for tag, yes in labels.items():
            if form["features"][tag] != FEATURES[tag]:
                raise ValueError(f"{name} — изменилось определение {tag}")
            if (any(type(i) is not int or i not in parts for i in yes)
                    or len(yes) != len(set(yes))):
                raise ValueError(f"{name} — неверные номера в {tag}")
            row = rows.setdefault(tag, {})
            if row.keys() & set(parts.values()):
                raise ValueError(f"{name} — повторная разметка {tag}")
            row.update({part: int(i in yes) for i, part in parts.items()})
    if any(row.keys() != train for row in rows.values()):
        raise ValueError("Разметка должна покрывать только и все обучающие детали")
    return rows


def fit(rows):
    """Сглаживаем долю «Да» отдельно для каждой группы, затем учитываем метку детали."""
    result = {}
    for tag, row in rows.items():
        rates = {}
        for present in (False, True):
            group = [y for part, y in row.items() if (tag in PARTS[part][1]) == present]
            # Добавляем 10 условных ответов. Из них 9 «Да» при наличии тега и 1 без него.
            rates[present] = (sum(group) + (9 if present else 1)) / (len(group) + 10)
        values = {}
        for part, (_, tags) in PARTS.items():
            base = rates[tag in tags]
            estimate = 0.55 * base + 0.45 * row[part] if part in row else base
            values[part] = round(estimate, 5)
        result[tag] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Сверить таблицу без записи")
    args = parser.parse_args()
    table = fit(read_labels())
    raw = json.dumps(table, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8")
    if args.check:
        if TABLE.read_bytes() != raw:
            raise SystemExit("Таблица отличается от результата расчёта")
        print("Побайтовое совпадение", len(table), "×", len(PARTS))
    else:
        TABLE.write_bytes(raw)
        print("Записано", TABLE.relative_to(ROOT))


if __name__ == "__main__":
    main()

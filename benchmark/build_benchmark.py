#!/usr/bin/env python3

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from reli.actions import Catalog
from reli.config import ReLIConfig

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE.parent / "src" / "reli" / "benchmarks" / "paper.jsonl.gz"
TIERS = {"high": "HRL", "low": "LRL", "": "VUL"}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_items(catalog: Catalog) -> list[dict]:
    with open(HERE / "reference_plans.jsonl", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    for it in items:
        intents = [it["intent"]] if isinstance(it["intent"], str) else it["intent"]
        plans = ([it["gold"]] if it.get("gold") else []) + it.get("alternatives", [])
        if plans and "execute" not in intents:
            raise SystemExit(f"instruction {it['n']}: plans given but 'execute' not accepted")
        for plan in plans:
            _, errors = catalog.validate(plan, fill_defaults=False)
            if errors:
                raise SystemExit(f"instruction {it['n']}: {errors}")
    return items


def load_translations() -> dict[str, dict[str, str]]:
    """Language code -> {English text: translation}."""
    out = {}
    for path in sorted((DATA / "translations" / "gpt").glob("*_translations.csv")):
        rows = read_csv(path)
        out[path.name.split("_")[0]] = {
            r["text"].strip(): r["translated_text"].strip()
            for r in rows
            if r["translated_text"].strip()
        }
    return out


def main() -> None:
    cfg = ReLIConfig.load("sim")
    items = load_items(Catalog({"camera"}, list(cfg.destinations)))
    languages = {r["ISO 639-1 Code"].strip(): r for r in read_csv(DATA / "test_languages.csv")}

    records, missing = [], Counter()
    for code, table in [("en", None), *load_translations().items()]:
        meta = languages[code]
        for it in items:
            text = it["text"] if table is None else table.get(it["text"])
            if not text:
                missing[code] += 1
                continue
            rec = {
                "id": f"{code}-{it['n']:03d}",
                "language": code,
                "language_name": meta["Language Name"].strip(),
                "tier": TIERS[meta["Resources"].strip().lower()],
                "category": it["category"],
                "text": text,
                "intent": it["intent"],
            }
            for key in ("gold", "alternatives"):
                if it.get(key):
                    rec[key] = it[key]
            if table is not None:
                rec["source"] = it["text"]
            records.append(rec)

    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    print(f"{len(records)} items -> {OUT}; tiers: {dict(Counter(r['tier'] for r in records))}")
    if missing:
        print(f"untranslated items skipped: {dict(missing)}")


if __name__ == "__main__":
    main()

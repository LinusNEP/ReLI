#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from languages import LANGUAGES
from openai import OpenAI
from tqdm import tqdm

DATA = Path(__file__).resolve().parents[1] / "data" / "translations"

SYSTEM = (
    "You are a professional translator. Provide accurate translations that preserve the "
    "original meaning, tone, and technical terms when appropriate. Respond only with the "
    "translation, no additional commentary."
)
PROMPT = (
    "Translate the following English text to {language}.\n"
    "Preserve proper nouns, technical terms, and formatting.\n\n"
    "English: {text}\n\n"
    "{language} translation:"
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--languages", nargs="*", default=list(LANGUAGES), metavar="CODE")
    args = ap.parse_args()

    client = OpenAI(max_retries=5)
    source = pd.read_csv(DATA / "source.csv")
    out_dir = DATA / "gpt"
    out_dir.mkdir(parents=True, exist_ok=True)

    for code in args.languages:
        name = LANGUAGES[code][0]
        out = out_dir / f"{code}_translations.csv"
        if out.exists():
            continue
        translations = []
        for text in tqdm(source["text"], desc=name):
            response = client.chat.completions.create(
                model=args.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": PROMPT.format(language=name, text=text)},
                ],
            )
            translations.append((response.choices[0].message.content or "").strip())
        source.assign(translated_text=translations, language=name, language_code=code).to_csv(
            out, index=False, encoding="utf-8-sig"
        )


if __name__ == "__main__":
    main()

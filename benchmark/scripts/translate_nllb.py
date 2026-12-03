#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from languages import LANGUAGES
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DATA = Path(__file__).resolve().parents[1] / "data" / "translations"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--languages", nargs="*", default=list(LANGUAGES), metavar="CODE")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device).eval()
    source = pd.read_csv(DATA / "source.csv")
    texts = source["text"].tolist()
    out_dir = DATA / "nllb"
    out_dir.mkdir(parents=True, exist_ok=True)

    for code in args.languages:
        name, nllb_code = LANGUAGES[code]
        out = out_dir / f"{code}_translations.csv"
        if out.exists():
            continue
        target = tokenizer.convert_tokens_to_ids(nllb_code)
        translations = []
        for i in tqdm(range(0, len(texts), args.batch_size), desc=name):
            batch = tokenizer(
                texts[i : i + args.batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            with torch.inference_mode():
                generated = model.generate(**batch, forced_bos_token_id=target, max_length=512)
            translations += tokenizer.batch_decode(generated, skip_special_tokens=True)
        source.assign(translated_text=translations, language=name, language_code=code).to_csv(
            out, index=False, encoding="utf-8-sig"
        )


if __name__ == "__main__":
    main()

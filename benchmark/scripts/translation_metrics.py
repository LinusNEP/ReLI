#!/usr/bin/env python3

from __future__ import annotations

import argparse
import functools
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pyter
import torch
from bert_score import score as bert_score
from languages import LANGUAGES
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

DATA = Path(__file__).resolve().parents[1] / "data"
OUTPUT = {"mbert": "multilingual_tokenizer", "moses": "per_language_tokenizer"}
BERT = "bert-base-multilingual-cased"
NUMBER = re.compile(r"\d+\.?\d*")


@functools.cache
def _mbert():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(BERT)


def tokenizer_for(kind: str, code: str) -> tuple[Callable[[str], list[str]], Callable[[], None]]:
    if kind == "mbert":
        return _mbert().tokenize, lambda: None
    from mosestokenizer import MosesTokenizer

    tok = MosesTokenizer(code)
    return tok, tok.close


def parameter_error(ref: str, hyp: str) -> float:
    r, h = NUMBER.findall(ref), NUMBER.findall(hyp)
    if not r:
        return float(bool(h))
    return sum(a != b for a, b in zip(r, h, strict=False)) / len(r)


def score_pairs(refs, hyps, tokenize, device) -> pd.DataFrame:
    _, _, f1 = bert_score(hyps, refs, model_type=BERT, device=device, batch_size=16)
    rows = []
    for ref, hyp, f in zip(refs, hyps, f1.tolist(), strict=True):
        rt, ht = tokenize(ref.replace("\n", " ")), tokenize(hyp.replace("\n", " "))
        rows.append(
            {
                "BLEU": sentence_bleu([rt], ht, smoothing_function=SmoothingFunction().method1),
                "TER": pyter.ter(ht, rt),
                "BERTScore": f,
                "Param_Error_Rate": parameter_error(ref, hyp),
                "Verbs_Match": float(bool(rt) and bool(ht) and rt[0].lower() == ht[0].lower()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", choices=list(OUTPUT), default="mbert")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = []
    for code in LANGUAGES:
        gpt = pd.read_csv(DATA / "translations" / "gpt" / f"{code}_translations.csv")
        nllb = pd.read_csv(DATA / "translations" / "nllb" / f"{code}_translations.csv")
        if not gpt["text"].equals(nllb["text"]):
            raise SystemExit(f"{code}: GPT and NLLB files are not aligned")
        g, n = (
            gpt["translated_text"].fillna("").tolist(),
            nllb["translated_text"].fillna("").tolist(),
        )
        tokenize, close = tokenizer_for(args.tokenizer, code)
        try:
            for kind, refs, hyps in (("GPT", n, g), ("NLLB", g, n)):
                scores = score_pairs(refs, hyps, tokenize, device)
                meta = gpt[["text", "language", "language_code"]].assign(translation_type=kind)
                results.append(pd.concat([meta, scores], axis=1))
        finally:
            close()

    out = DATA / "translation_metrics" / OUTPUT[args.tokenizer]
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat(results, ignore_index=True)
    table.to_csv(out / "translation_metrics.csv", index=False)
    metrics = ["BLEU", "TER", "BERTScore", "Param_Error_Rate", "Verbs_Match"]
    table.groupby("translation_type")[metrics].agg(["mean", "std"]).to_csv(
        out / "summary_stats.csv"
    )
    print(f"{len(table)} rows -> {out}")


if __name__ == "__main__":
    main()

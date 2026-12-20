"""benchmarks/nolima_tasks.py — Adobe Research NoLiMa (Zero-Lexical-Overlap) loader & scorer.

Loads the official `amodaresi/NoLiMa` needle sets (`needlesets/needle_set_hard.json`,
`needlesets/needle_set.json`, etc.) and official shuffled book haystacks
(`haystack/rand_shuffle_long/rand_book_1..5.txt`) from HuggingFace Hub, wrapping items
into the unified `BenchmarkSample` format with ~chunk_tokens chunking so sequential,
QSA-10 paging, contrastive stubs, and external RAG backends evaluate on identical inputs.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from benchmarks.ruler_tasks import (
    BenchmarkSample,
    _chunk_paragraphs,
    _insert_needles_into_paragraphs,
    _locate_needle_chunks,
    _sample_haystack,
    _stable_seed,
)

_SUBSET_FILES = {
    "hard": "needlesets/needle_set_hard.json",
    "default": "needlesets/needle_set.json",
    "standard": "needlesets/needle_set.json",
    "direct": "needlesets/needle_set_ONLYDirect.json",
    "distractor": "needlesets/needle_set_w_Distractor.json",
}

_HAYSTACK_CACHE: list[list[str]] | None = None


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _fill_template(tpl: str, char_name: str, input_args: list[str]) -> str:
    out = tpl.replace("{CHAR}", char_name)
    for i, arg in enumerate(input_args, 1):
        out = out.replace(f"{{{i}}}", str(arg))
    return out.strip()


def load_nolima_needle_set(subset: str = "hard") -> list[dict[str, Any]]:
    """Load and expand official NoLiMa needle/question/answer pairs from `amodaresi/NoLiMa`.

    Returns pairs ordered round-robin across `(template, test, question)` so small `n`
    (e.g. `n=25`) evenly covers every reasoning template rather than repeating one test.
    """
    from huggingface_hub import hf_hub_download

    rel_path = _SUBSET_FILES.get(subset, f"needlesets/needle_set_{subset}.json")
    local_path = hf_hub_download("amodaresi/NoLiMa", rel_path, repo_type="dataset")
    raw_items = json.loads(Path(local_path).read_text(encoding="utf-8"))

    # Group by (item_id, test_id, q_type) so we can interleave evenly across templates
    # and rotate character names across buckets so consecutive samples vary both template and answer.
    buckets: list[list[dict[str, Any]]] = []
    for item in raw_items:
        needle_tpl = item["needle"]
        char_set = item["character_set"]
        for test_id, test_cfg in item["tests"].items():
            input_args = test_cfg["input_args"]
            for q_type, q_tpl in item["questions"].items():
                b_idx = len(buckets)
                bucket: list[dict[str, Any]] = []
                for c_idx in range(len(char_set)):
                    char_name = char_set[(c_idx + b_idx) % len(char_set)]
                    needle = _fill_template(needle_tpl, char_name, input_args)
                    question = _fill_template(q_tpl, char_name, input_args)
                    bucket.append(
                        {
                            "item_id": item["id"],
                            "test_id": test_id,
                            "q_type": q_type,
                            "reasoning_type": item.get("reasoning_type", ""),
                            "needle": needle,
                            "question": question,
                            "answers": [char_name],
                        }
                    )
                buckets.append(bucket)

    expanded: list[dict[str, Any]] = []
    max_len = max((len(b) for b in buckets), default=0)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                expanded.append(b[i])
    return expanded


def _load_nolima_haystack_books() -> list[list[str]]:
    """Load official NoLiMa shuffled book haystacks (cached in-process)."""
    global _HAYSTACK_CACHE
    if _HAYSTACK_CACHE is not None:
        return _HAYSTACK_CACHE

    from huggingface_hub import hf_hub_download

    books: list[list[str]] = []
    for i in range(1, 6):
        p = hf_hub_download(
            "amodaresi/NoLiMa",
            f"haystack/rand_shuffle_long/rand_book_{i}.txt",
            repo_type="dataset",
        )
        text = Path(p).read_text(encoding="utf-8", errors="ignore")
        paras = [line.strip() for line in text.splitlines() if line.strip()]
        if paras:
            books.append(paras)
    _HAYSTACK_CACHE = books
    return books


def _sample_nolima_haystack(
    rng: random.Random,
    target_tokens: int,
    tokenizer=None,
) -> list[str]:
    """Sample paragraphs from NoLiMa's official shuffled book haystacks."""
    try:
        books = _load_nolima_haystack_books()
    except Exception:
        books = []
    if not books:
        return _sample_haystack(rng, target_tokens, tokenizer)

    book = books[rng.randrange(len(books))]
    target_words = int(target_tokens / 1.32)
    start = rng.randrange(len(book))
    paras: list[str] = []
    words = 0
    pos = start
    while words < target_words:
        p = book[pos % len(book)]
        paras.append(p)
        words += len(p.split())
        pos += 1
    return paras


def generate_nolima_dataset(
    lengths: list[int],
    n_per_length: int = 25,
    subset: str = "hard",
    seed: int = 42,
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> list[BenchmarkSample]:
    pairs = load_nolima_needle_set(subset=subset)
    samples: list[BenchmarkSample] = []

    for length in lengths:
        for idx in range(n_per_length):
            pair = pairs[idx % len(pairs)]
            needle = pair["needle"]
            question = pair["question"]
            answers = pair["answers"]
            rng = random.Random(_stable_seed(seed, "nolima", subset, length, idx))
            depth = rng.uniform(0.05, 0.95)
            paras = _sample_nolima_haystack(rng, max(256, length - 128), tokenizer)
            paras, _ = _insert_needles_into_paragraphs(paras, [(depth, needle)])
            chunks = _chunk_paragraphs(paras, chunk_tokens=chunk_tokens)
            context = "\n\n".join(chunks)
            samples.append(
                BenchmarkSample(
                    sample_id=f"nolima_{subset}_{length}_{idx:03d}",
                    suite="nolima",
                    task=f"nolima_{subset}",
                    target_length=length,
                    context=context,
                    chunks=chunks,
                    query=(
                        f"{question}\n"
                        "Use the information provided in the text to answer the question. "
                        "Return only the character name with no additional explanation."
                    ),
                    answers=answers,
                    needle_chunk_indices=_locate_needle_chunks(chunks, [needle]),
                    needle_texts=[needle],
                    meta={
                        "depth": round(depth, 3),
                        "needle": needle,
                        "subset": subset,
                        "item_id": pair["item_id"],
                        "test_id": pair["test_id"],
                        "q_type": pair["q_type"],
                    },
                )
            )
    return samples


def score_nolima_sample(sample: BenchmarkSample, prediction: str) -> dict[str, Any]:
    pred_norm = _normalize(prediction)
    hits = [a for a in sample.answers if _normalize(a) in pred_norm]
    score = 1.0 if hits else 0.0
    return {
        "score": score,
        "exact": score == 1.0,
        "matched": hits,
        "expected": sample.answers,
    }

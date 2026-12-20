"""benchmarks/ruler_tasks.py — Deterministic NVIDIA-RULER task generator & scorer.

Implements the 4 core RULER categories (scalable from 4k to 2M+ tokens):
  1. Retrieval (NIAH):
     - niah_single_2   : 1 magic number needle in real prose haystack
     - niah_multikey_2 : many distractor needles with identical template + 1 target key
     - niah_multivalue : 4 values bound to the same key scattered across context
  2. Multi-hop Tracing:
     - vt              : Variable Tracking (4-hop assignment chain scattered in noise)
  3. Aggregation:
     - cwe             : Common Words Extraction (10 common words x 30 vs uncommon x 3)
     - fwe             : Frequent Words Extraction (Zipfian distribution, top-3 words)
  4. Real Multi-Doc QA:
     - qa_1            : SQuAD gold passage + distractor passages
     - qa_2            : HotpotQA 2-hop gold passages + distractor passages

Every sample exposes BOTH:
  - `context`: full sequential string (for stock / full-context baselines)
  - `chunks`: list[str] (chunked segments of ~chunk_tokens each, or document boundaries for QA)
  - `needle_chunk_indices`: ground-truth chunk indices containing the answer evidence
so sequential, independent-chunk PIC, zero-context paging, and external RAG backends
operate on identical inputs and chunk boundaries.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
import string
from dataclasses import dataclass, field
from typing import Any


def _stable_seed(*parts: Any) -> int:
    """Cross-process deterministic 32-bit seed (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(repr(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")

# Rich deterministic wordlists (matching RULER's adjective-noun / word-bag style)
_ADJECTIVES = [
    "amber", "ancient", "arctic", "ashen", "azure", "bitter", "blazing", "brazen",
    "brisk", "bronze", "calm", "cedar", "cerulean", "chalky", "cinder", "cobalt",
    "copper", "coral", "crimson", "crisp", "crystal", "dappled", "dark", "deep",
    "distant", "dusky", "earthen", "emerald", "faded", "feral", "fiery", "flint",
    "frosted", "gilded", "glacial", "golden", "granite", "hollow", "humble", "indigo",
    "iron", "ivory", "jade", "jagged", "keen", "lanky", "leaden", "lively",
    "lofty", "lucid", "lunar", "marble", "mellow", "misty", "molten", "mossy",
    "muted", "narrow", "nimble", "noble", "ochre", "olive", "onyx", "opaque",
    "pale", "pebble", "placid", "polished", "quiet", "radiant", "rapid", "ragged",
    "redwood", "resolute", "robust", "rosy", "rugged", "russet", "sable", "saffron",
    "salted", "scarlet", "serene", "shadow", "sharp", "silken", "silver", "slate",
    "slender", "smoky", "solar", "solid", "somber", "spare", "speckled", "stark",
    "steady", "steel", "stony", "stormy", "stout", "subtle", "sunken", "swift",
    "tawny", "tender", "tepid", "thorn", "timber", "tinted", "tranquil", "umber",
    "velvet", "verdant", "vivid", "warm", "weathered", "wild", "windy", "wooden",
]

_NOUNS = [
    "anchor", "anvil", "arch", "arrow", "aspen", "atlas", "badge", "banner",
    "barge", "basin", "beacon", "belfry", "bellows", "birch", "blade", "blossom",
    "boulder", "bridge", "brook", "buckle", "cairn", "canopy", "canyon", "caravan",
    "cask", "cavern", "cedar", "chalice", "chapel", "chariot", "chimney", "chisel",
    "citadel", "cliff", "cloak", "clover", "cobble", "compass", "conduit", "corridor",
    "courtyard", "cradle", "crater", "crest", "crown", "crucible", "current", "cypress",
    "dagger", "delta", "depot", "derrick", "ditch", "dome", "drift", "drum",
    "dune", "ember", "engine", "estuary", "falcon", "ferry", "field", "fjord",
    "flagon", "flare", "flute", "forge", "fortress", "fountain", "furnace", "gable",
    "gallery", "garden", "garnet", "gate", "glacier", "glade", "goblet", "granary",
    "gravel", "grotto", "grove", "harbor", "hearth", "heather", "helm", "heron",
    "hollow", "horizon", "island", "ivory", "jetty", "journal", "junction", "keel",
    "kettle", "kiln", "knoll", "ladder", "lagoon", "lantern", "latch", "laurel",
    "ledge", "ledger", "levee", "lighthouse", "linden", "lintel", "locket", "loom",
    "mallet", "manor", "mantle", "marsh", "mast", "meadow", "mill", "mirror",
]

_FALLBACK_HAYSTACK_PARAGRAPHS = [
    (
        "The history of maritime navigation is largely a story of incremental improvements in "
        "timekeeping and celestial observation. Before marine chronometers became reliable in the "
        "late eighteenth century, determining longitude at sea remained a persistent hazard that "
        "cost fleets both cargo and lives. Coastal pilots relied on soundings, compass bearings, "
        "and dead reckoning, each of which accumulated drift whenever currents shifted unexpectedly."
    ),
    (
        "Architectural acoustics developed as a quantitative discipline only after researchers "
        "began measuring reverberation decay times in concert halls and lecture theaters. Early "
        "designers discovered that plaster walls, heavy curtains, and wooden balconies absorbed "
        "different frequency bands at dramatically different rates, shaping speech intelligibility "
        "far more than ceiling height alone."
    ),
    (
        "Botanical expeditions of the nineteenth century depended on portable Wardian cases to "
        "keep living specimens hydrated during months-long ocean crossings. These sealed glass "
        "terrariums recycled transpired moisture internally, allowing ferns, orchids, and tea "
        "seedlings to survive salt spray and wide temperature swings between hemispheres."
    ),
    (
        "Modern municipal water systems balance pressure across elevation zones using gravity-fed "
        "standpipes, booster stations, and pressure-reducing valves. When demand spikes during "
        "early morning hours, automated telemetry adjusts pump schedules to prevent pipe fatigue "
        "and avoid transient pressure drops in outlying residential mains."
    ),
    (
        "Printmaking workshops in Renaissance Europe operated as tightly coordinated enterprises "
        "combining type founders, paper mills, pressmen, and proofreaders. Paper represented the "
        "largest single cost of an edition, so master printers calculated imposition layouts with "
        "exacting precision to minimize offcut waste on every folio sheet."
    ),
    (
        "High-altitude weather stations record barometric pressure, solar irradiance, and wind "
        "shear at regular intervals to calibrate regional forecasting models. Because rime ice "
        "quickly encrusts unheated anemometers, engineers mount redundant ultrasonic sensors "
        "housed inside hydrophobic composite shrouds."
    ),
    (
        "Railroad signaling evolved from manual flagmen and mechanical semaphores toward track "
        "circuits capable of detecting broken rails automatically. By passing a low-voltage current "
        "through insulated rail segments, dispatchers gained continuous confirmation of block "
        "occupancy even through dense fog or mountain tunnels."
    ),
    (
        "Ceramic glazes owe their color and surface sheen to trace metal oxides suspended inside "
        "a silicate matrix during firing. Small variations in kiln atmosphere—whether oxidizing "
        "or reducing—can shift a copper-bearing glaze from bright turquoise to deep oxblood red "
        "within the same firing cycle."
    ),
]


@dataclass
class BenchmarkSample:
    sample_id: str
    suite: str
    task: str
    target_length: int
    context: str
    chunks: list[str]
    query: str
    answers: list[str]
    needle_chunk_indices: list[int] = field(default_factory=list)
    needle_texts: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


_HAYSTACK_CACHE: list[str] | None = None


def _load_haystack_paragraphs(min_paragraphs: int = 500) -> list[str]:
    """Load real prose paragraphs from cached HF wikitext if available, else rich fallback."""
    global _HAYSTACK_CACHE
    if _HAYSTACK_CACHE is not None and len(_HAYSTACK_CACHE) >= min_paragraphs:
        return _HAYSTACK_CACHE

    paras: list[str] = []
    try:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
        for row in ds:
            txt = (row.get("text") or "").strip()
            if len(txt) >= 220 and not txt.startswith("="):
                paras.append(txt)
                if len(paras) >= max(min_paragraphs, 4000):
                    break
    except Exception:
        pass

    if len(paras) < 20:
        paras = list(_FALLBACK_HAYSTACK_PARAGRAPHS)

    _HAYSTACK_CACHE = paras
    return paras


def _approx_tokens(text: str, tokenizer=None) -> int:
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    # Fast accurate approximation (~1.32 tokens per whitespace word)
    return max(1, int(len(text.split()) * 1.32))


def _chunk_paragraphs(
    paragraphs: list[str],
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> list[str]:
    """Group paragraphs into ~chunk_tokens chunks without splitting mid-paragraph."""
    chunks: list[str] = []
    buf: list[str] = []
    buf_toks = 0
    for p in paragraphs:
        pt = _approx_tokens(p, tokenizer)
        if buf and buf_toks + pt > chunk_tokens:
            chunks.append("\n\n".join(buf))
            buf = [p]
            buf_toks = pt
        else:
            buf.append(p)
            buf_toks += pt
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _sample_haystack(
    rng: random.Random,
    target_tokens: int,
    tokenizer=None,
) -> list[str]:
    pool = _load_haystack_paragraphs()
    chosen: list[str] = []
    tok_count = 0
    # Precompute approximate token lengths for fast sampling at 1M-2M scale
    # (never tokenize 2M tokens one paragraph at a time in a loop!)
    while tok_count < target_tokens:
        p = pool[rng.randrange(len(pool))]
        chosen.append(p)
        tok_count += max(1, int(len(p.split()) * 1.32))
    # If tokenizer is given and length <= 128k, fine-tune exact length
    if tokenizer is not None and target_tokens <= 131_072:
        joined = "\n\n".join(chosen)
        cur = len(tokenizer.encode(joined, add_special_tokens=False))
        while cur < int(target_tokens * 0.96):
            p = pool[rng.randrange(len(pool))]
            chosen.append(p)
            cur += len(tokenizer.encode(p, add_special_tokens=False))
        while len(chosen) > 2 and cur > int(target_tokens * 1.04):
            dropped = chosen.pop()
            cur -= len(tokenizer.encode(dropped, add_special_tokens=False))
    return chosen


def _rand_key(rng: random.Random, used: set[str]) -> str:
    while True:
        k = f"{rng.choice(_ADJECTIVES)}-{rng.choice(_NOUNS)}"
        if k not in used:
            used.add(k)
            return k


def _rand_digits(rng: random.Random, n: int = 7) -> str:
    return "".join(str(rng.randrange(10)) for _ in range(n))


def _insert_needles_into_paragraphs(
    paragraphs: list[str],
    needles: list[tuple[float, str]],
) -> tuple[list[str], list[int]]:
    """Insert (depth_fraction, text) into paragraphs; return (new_paras, inserted_indices)."""
    out = list(paragraphs)
    # Sort descending by position so insertions don't shift earlier targets
    plan = sorted(
        [(min(len(out), max(0, int(round(d * len(out))))), text, idx) for idx, (d, text) in enumerate(needles)],
        key=lambda x: x[0],
        reverse=True,
    )
    pos_map: dict[int, int] = {}
    for pos, text, orig_idx in plan:
        out.insert(pos, text)
        # Shift already-recorded indices >= pos
        for k in list(pos_map.keys()):
            if pos_map[k] >= pos:
                pos_map[k] += 1
        pos_map[orig_idx] = pos
    return out, [pos_map[i] for i in range(len(needles))]


def _locate_needle_chunks(chunks: list[str], needle_texts: list[str]) -> list[int]:
    hits: set[int] = set()
    for ci, ch in enumerate(chunks):
        for nt in needle_texts:
            if nt in ch:
                hits.add(ci)
    return sorted(hits)


# ---------------------------------------------------------------------------
# Individual RULER Task Generators
# ---------------------------------------------------------------------------

def gen_niah_single_2(
    rng: random.Random,
    sample_idx: int,
    target_length: int,
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> BenchmarkSample:
    key = _rand_key(rng, set())
    val = _rand_digits(rng, 7)
    needle = f"One of the special magic numbers for {key} is: {val}."
    depth = rng.uniform(0.05, 0.95)

    paras = _sample_haystack(rng, max(256, target_length - 128), tokenizer)
    paras, _ = _insert_needles_into_paragraphs(paras, [(depth, needle)])
    chunks = _chunk_paragraphs(paras, chunk_tokens=chunk_tokens)
    context = "\n\n".join(chunks)
    query = (
        f"Some special magic numbers are hidden within the following text. "
        f"Make sure to memorize them. I will quiz you about the magic number afterwards.\n"
        f"What is the special magic number for {key} mentioned in the provided text? "
        f"Answer with just the number."
    )
    return BenchmarkSample(
        sample_id=f"niah_single_2_{target_length}_{sample_idx:03d}",
        suite="ruler",
        task="niah_single_2",
        target_length=target_length,
        context=context,
        chunks=chunks,
        query=query,
        answers=[val],
        needle_chunk_indices=_locate_needle_chunks(chunks, [needle]),
        needle_texts=[needle],
        meta={"key": key, "depth": round(depth, 3)},
    )


def gen_niah_multikey_2(
    rng: random.Random,
    sample_idx: int,
    target_length: int,
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> BenchmarkSample:
    """Identical-template distractor needles filling the context + 1 target key."""
    n_distractors = max(16, min(200, target_length // 512))
    used: set[str] = set()
    target_key = _rand_key(rng, used)
    target_val = _rand_digits(rng, 7)
    target_needle = f"One of the special magic numbers for {target_key} is: {target_val}."
    target_depth = rng.uniform(0.05, 0.95)

    needles: list[tuple[float, str]] = [(target_depth, target_needle)]
    for i in range(n_distractors):
        dk = _rand_key(rng, used)
        dv = _rand_digits(rng, 7)
        needles.append((rng.uniform(0.01, 0.99), f"One of the special magic numbers for {dk} is: {dv}."))

    paras = _sample_haystack(rng, max(256, target_length - n_distractors * 18 - 128), tokenizer)
    paras, _ = _insert_needles_into_paragraphs(paras, needles)
    chunks = _chunk_paragraphs(paras, chunk_tokens=chunk_tokens)
    context = "\n\n".join(chunks)
    query = (
        f"What is the special magic number for {target_key} mentioned in the provided text? "
        f"Answer with just the number."
    )
    return BenchmarkSample(
        sample_id=f"niah_multikey_2_{target_length}_{sample_idx:03d}",
        suite="ruler",
        task="niah_multikey_2",
        target_length=target_length,
        context=context,
        chunks=chunks,
        query=query,
        answers=[target_val],
        needle_chunk_indices=_locate_needle_chunks(chunks, [target_needle]),
        needle_texts=[target_needle],
        meta={"key": target_key, "n_distractors": n_distractors, "depth": round(target_depth, 3)},
    )


def gen_niah_multivalue(
    rng: random.Random,
    sample_idx: int,
    target_length: int,
    n_values: int = 4,
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> BenchmarkSample:
    key = _rand_key(rng, set())
    vals = [_rand_digits(rng, 7) for _ in range(n_values)]
    depths = sorted(rng.uniform(0.05, 0.95) for _ in range(n_values))
    needles = [(d, f"One of the special magic numbers for {key} is: {v}.") for d, v in zip(depths, vals)]

    paras = _sample_haystack(rng, max(256, target_length - 160), tokenizer)
    paras, _ = _insert_needles_into_paragraphs(paras, needles)
    chunks = _chunk_paragraphs(paras, chunk_tokens=chunk_tokens)
    context = "\n\n".join(chunks)
    query = (
        f"What are all the special magic numbers for {key} mentioned in the provided text? "
        f"List all {n_values} numbers."
    )
    return BenchmarkSample(
        sample_id=f"niah_multivalue_{target_length}_{sample_idx:03d}",
        suite="ruler",
        task="niah_multivalue",
        target_length=target_length,
        context=context,
        chunks=chunks,
        query=query,
        answers=vals,
        needle_chunk_indices=_locate_needle_chunks(chunks, [t for _, t in needles]),
        needle_texts=[t for _, t in needles],
        meta={"key": key, "depths": [round(d, 3) for d in depths]},
    )


def gen_vt(
    rng: random.Random,
    sample_idx: int,
    target_length: int,
    num_hops: int = 4,
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> BenchmarkSample:
    """RULER Variable Tracking (4-hop assignment chain + distractor chains)."""
    def rand_var(used: set[str]) -> str:
        while True:
            v = "".join(rng.choices(string.ascii_uppercase, k=5))
            if v not in used:
                used.add(v)
                return v

    used: set[str] = set()
    target_val = _rand_digits(rng, 5)
    chain_vars = [rand_var(used) for _ in range(num_hops + 1)]
    chain_stmts = [f"VAR {chain_vars[0]} = {target_val}"] + [
        f"VAR {chain_vars[i]} = {chain_vars[i - 1]}" for i in range(1, len(chain_vars))
    ]
    # Add 2 distractor chains
    all_needles: list[tuple[float, str]] = []
    chain_depths = sorted(rng.uniform(0.05, 0.95) for _ in range(len(chain_stmts)))
    for d, s in zip(chain_depths, chain_stmts):
        all_needles.append((d, s))
    for _ in range(2):
        dv = _rand_digits(rng, 5)
        dvars = [rand_var(used) for _ in range(num_hops + 1)]
        dstmts = [f"VAR {dvars[0]} = {dv}"] + [f"VAR {dvars[i]} = {dvars[i - 1]}" for i in range(1, len(dvars))]
        ddepths = sorted(rng.uniform(0.05, 0.95) for _ in range(len(dstmts)))
        for d, s in zip(ddepths, dstmts):
            all_needles.append((d, s))

    paras = _sample_haystack(rng, max(256, target_length - 256), tokenizer)
    paras, _ = _insert_needles_into_paragraphs(paras, all_needles)
    chunks = _chunk_paragraphs(paras, chunk_tokens=chunk_tokens)
    context = "\n\n".join(chunks)
    query = (
        f"Memorize and track the chain(s) of variable assignment hidden in the text.\n"
        f"Find all variables that are assigned the value {target_val} in the text above. "
        f"List all {len(chain_vars)} variable names."
    )
    return BenchmarkSample(
        sample_id=f"vt_{target_length}_{sample_idx:03d}",
        suite="ruler",
        task="vt",
        target_length=target_length,
        context=context,
        chunks=chunks,
        query=query,
        answers=chain_vars,
        needle_chunk_indices=_locate_needle_chunks(chunks, chain_stmts),
        needle_texts=chain_stmts,
        meta={"target_val": target_val, "chain": chain_vars},
    )


def _load_cwe_vocab(min_words: int = 3000) -> list[str]:
    """Build a clean list of single lowercase alphabetic words (no underscores/hyphens)."""
    words: set[str] = set()
    # Pull clean single words from cached wikitext or NLTK
    for p in _load_haystack_paragraphs(200):
        for w in re.findall(r"\b[a-z]{5,10}\b", p.lower()):
            words.add(w)
            if len(words) >= min_words:
                break
        if len(words) >= min_words:
            break
    # Fallback synthetic pronounceable single words if offline
    if len(words) < 500:
        for a in _ADJECTIVES:
            for b in _NOUNS:
                words.add(f"{a[:3]}{b[:4]}")
    return sorted(words)


def gen_cwe(
    rng: random.Random,
    sample_idx: int,
    target_length: int,
    n_common: int = 10,
    freq_common: int = 30,
    freq_uncommon: int = 3,
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> BenchmarkSample:
    """RULER Common Words Extraction (global frequency aggregation, single unique words)."""
    vocab = _load_cwe_vocab(min_words=3500)
    rng.shuffle(vocab)
    common = vocab[:n_common]
    n_uncommon = max(30, min(len(vocab) - n_common, (target_length - n_common * freq_common * 3) // (freq_uncommon * 3)))
    uncommon = vocab[n_common : n_common + n_uncommon]

    bag = common * freq_common + uncommon * freq_uncommon
    rng.shuffle(bag)

    # Format as numbered word list lines (~40 words per paragraph)
    paras: list[str] = []
    for i in range(0, len(bag), 40):
        line = " ".join(f"{i + j + 1}. {w}" for j, w in enumerate(bag[i : i + 40]))
        paras.append(line)

    chunks = _chunk_paragraphs(paras, chunk_tokens=chunk_tokens)
    context = "\n\n".join(chunks)
    query = (
        f"Below is a numbered list of words. In these words, some appear more often than others. "
        f"What are the {n_common} most common words in the list above? List them."
    )
    return BenchmarkSample(
        sample_id=f"cwe_{target_length}_{sample_idx:03d}",
        suite="ruler",
        task="cwe",
        target_length=target_length,
        context=context,
        chunks=chunks,
        query=query,
        answers=common,
        needle_chunk_indices=list(range(len(chunks))),  # global aggregation spans all chunks
        meta={"n_common": n_common, "freq_common": freq_common, "freq_uncommon": freq_uncommon},
    )


def gen_fwe(
    rng: random.Random,
    sample_idx: int,
    target_length: int,
    alpha: float = 2.0,
    top_k: int = 3,
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> BenchmarkSample:
    """RULER Frequent Words Extraction (Zipfian coded words, top-3 most frequent)."""
    # Generate 200 synthetic 6-letter coded words
    words_set: set[str] = set()
    while len(words_set) < 200:
        w = "".join(rng.choices(string.ascii_lowercase, k=6))
        words_set.add(w)
    vocab = sorted(words_set)
    rng.shuffle(vocab)

    total_words = max(400, target_length // 3)
    weights = [1.0 / ((r + 1) ** alpha) for r in range(len(vocab))]
    wsum = sum(weights)
    counts = [max(1, int(round(total_words * w / wsum))) for w in weights]
    # Ensure strict separation for top_k
    for r in range(top_k):
        counts[r] = max(counts[r], counts[top_k] + (top_k - r) * 8)

    bag: list[str] = []
    for w, c in zip(vocab, counts):
        bag.extend([w] * c)
    rng.shuffle(bag)

    paras = [" ".join(bag[i : i + 60]) for i in range(0, len(bag), 60)]
    chunks = _chunk_paragraphs(paras, chunk_tokens=chunk_tokens)
    context = "\n\n".join(chunks)
    top_words = vocab[:top_k]
    query = (
        f"Read the coded text above and identify the {top_k} most frequently appearing words. "
        f"List the {top_k} words."
    )
    return BenchmarkSample(
        sample_id=f"fwe_{target_length}_{sample_idx:03d}",
        suite="ruler",
        task="fwe",
        target_length=target_length,
        context=context,
        chunks=chunks,
        query=query,
        answers=top_words,
        needle_chunk_indices=list(range(len(chunks))),
        meta={"top_counts": {w: c for w, c in zip(vocab[: top_k + 2], counts[: top_k + 2])}},
    )


_SQUAD_CACHE: list[dict[str, Any]] | None = None
_HOTPOT_CACHE: list[dict[str, Any]] | None = None


def _load_squad() -> list[dict[str, Any]]:
    global _SQUAD_CACHE
    if _SQUAD_CACHE is not None:
        return _SQUAD_CACHE
    try:
        from datasets import load_dataset

        ds = load_dataset("rajpurkar/squad", split="validation")
        _SQUAD_CACHE = [
            {
                "context": r["context"],
                "question": r["question"],
                "answers": list(dict.fromkeys(r["answers"]["text"])),
            }
            for r in ds
            if r["answers"]["text"]
        ]
    except Exception:
        _SQUAD_CACHE = []
    return _SQUAD_CACHE


def _load_hotpot() -> list[dict[str, Any]]:
    global _HOTPOT_CACHE
    if _HOTPOT_CACHE is not None:
        return _HOTPOT_CACHE
    try:
        from datasets import load_dataset

        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        rows = []
        for r in ds:
            sf_titles = set(r["supporting_facts"]["title"])
            gold_docs = []
            dist_docs = []
            for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
                doc = f"{title}\n" + " ".join(sents)
                if title in sf_titles:
                    gold_docs.append(doc)
                else:
                    dist_docs.append(doc)
            if gold_docs:
                rows.append(
                    {
                        "gold_docs": gold_docs,
                        "dist_docs": dist_docs,
                        "question": r["question"],
                        "answers": [r["answer"]],
                    }
                )
            if len(rows) >= 1000:
                break
        _HOTPOT_CACHE = rows
    except Exception:
        _HOTPOT_CACHE = []
    return _HOTPOT_CACHE


def gen_qa_1(
    rng: random.Random,
    sample_idx: int,
    target_length: int,
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> BenchmarkSample:
    """RULER QA-1 (SQuAD gold passage embedded among distractor documents)."""
    squad = _load_squad()
    if not squad:
        raise RuntimeError("Could not load rajpurkar/squad from HuggingFace datasets.")
    item = squad[sample_idx % len(squad)]
    gold_doc = f"Document [GOLD]:\n{item['context']}"

    docs: list[str] = []
    tok_count = _approx_tokens(gold_doc)
    while tok_count < max(256, target_length - 128):
        d = squad[rng.randrange(len(squad))]
        if d["context"] == item["context"]:
            continue
        doc_txt = f"Document:\n{d['context']}"
        docs.append(doc_txt)
        tok_count += _approx_tokens(doc_txt)

    depth = rng.uniform(0.05, 0.95)
    ins = int(round(depth * len(docs)))
    docs.insert(ins, f"Document:\n{item['context']}")
    chunks = _chunk_paragraphs(docs, chunk_tokens=chunk_tokens)
    context = "\n\n".join(chunks)
    query = (
        f"Answer the question based on the given documents. "
        f"Only give me the answer and do not output any other words.\n"
        f"Question: {item['question']}"
    )
    return BenchmarkSample(
        sample_id=f"qa_1_{target_length}_{sample_idx:03d}",
        suite="ruler",
        task="qa_1",
        target_length=target_length,
        context=context,
        chunks=chunks,
        query=query,
        answers=item["answers"],
        needle_chunk_indices=_locate_needle_chunks(chunks, [item["context"]]),
        needle_texts=[item["context"]],
        meta={"depth": round(depth, 3), "n_docs": len(docs)},
    )


def gen_qa_2(
    rng: random.Random,
    sample_idx: int,
    target_length: int,
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> BenchmarkSample:
    """RULER QA-2 (HotpotQA 2-hop gold passages embedded among distractors)."""
    hotpot = _load_hotpot()
    if not hotpot:
        raise RuntimeError("Could not load hotpotqa/hotpot_qa from HuggingFace datasets.")
    item = hotpot[sample_idx % len(hotpot)]
    gold_docs = list(item["gold_docs"])

    docs: list[str] = list(item["dist_docs"])
    tok_count = sum(_approx_tokens(d) for d in gold_docs + docs)
    while tok_count < max(256, target_length - 128):
        other = hotpot[rng.randrange(len(hotpot))]
        for d in other["dist_docs"]:
            docs.append(d)
            tok_count += _approx_tokens(d)
            if tok_count >= target_length - 128:
                break

    depths = sorted(rng.uniform(0.05, 0.95) for _ in range(len(gold_docs)))
    docs, _ = _insert_needles_into_paragraphs(docs, list(zip(depths, gold_docs)))
    chunks = _chunk_paragraphs(docs, chunk_tokens=chunk_tokens)
    context = "\n\n".join(chunks)
    query = (
        f"Answer the question based on the given documents. "
        f"Only give me the answer and do not output any other words.\n"
        f"Question: {item['question']}"
    )
    return BenchmarkSample(
        sample_id=f"qa_2_{target_length}_{sample_idx:03d}",
        suite="ruler",
        task="qa_2",
        target_length=target_length,
        context=context,
        chunks=chunks,
        query=query,
        answers=item["answers"],
        needle_chunk_indices=_locate_needle_chunks(chunks, gold_docs),
        needle_texts=gold_docs,
        meta={"depths": [round(d, 3) for d in depths], "n_docs": len(docs)},
    )


RULER_TASK_REGISTRY = {
    "niah_single_2": gen_niah_single_2,
    "niah_multikey_2": gen_niah_multikey_2,
    "niah_multivalue": gen_niah_multivalue,
    "vt": gen_vt,
    "cwe": gen_cwe,
    "fwe": gen_fwe,
    "qa_1": gen_qa_1,
    "qa_2": gen_qa_2,
}


def generate_ruler_dataset(
    tasks: list[str],
    lengths: list[int],
    n_per_cell: int = 10,
    seed: int = 42,
    chunk_tokens: int = 2048,
    tokenizer=None,
) -> list[BenchmarkSample]:
    samples: list[BenchmarkSample] = []
    for task in tasks:
        if task not in RULER_TASK_REGISTRY:
            raise ValueError(f"Unknown RULER task {task!r}. Available: {sorted(RULER_TASK_REGISTRY)}")
        fn = RULER_TASK_REGISTRY[task]
        for length in lengths:
            for idx in range(n_per_cell):
                cell_seed = _stable_seed(seed, task, length, idx)
                rng = random.Random(cell_seed)
                samples.append(fn(rng, idx, length, chunk_tokens=chunk_tokens, tokenizer=tokenizer))
    return samples


# ---------------------------------------------------------------------------
# Official RULER Scoring
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def score_ruler_sample(sample: BenchmarkSample, prediction: str) -> dict[str, Any]:
    """Official RULER recall/match scoring:
    - For QA (qa_1, qa_2): match_part = 1.0 if ANY gold answer alias appears in prediction.
    - For NIAH / VT / CWE / FWE: match_all = fraction of required answers present in prediction.
    """
    pred_norm = _normalize(prediction)
    if sample.task in ("qa_1", "qa_2"):
        hits = [a for a in sample.answers if _normalize(a) in pred_norm]
        score = 1.0 if hits else 0.0
        exact = score == 1.0
    else:
        hits = [a for a in sample.answers if _normalize(a) in pred_norm]
        score = len(hits) / max(1, len(sample.answers))
        exact = len(hits) == len(sample.answers)
    return {
        "score": round(score, 4),
        "exact": exact,
        "matched": hits,
        "expected": sample.answers,
    }

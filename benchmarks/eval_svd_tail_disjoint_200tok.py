#!/usr/bin/env python3
"""benchmarks/eval_svd_tail_disjoint_200tok.py — Tail-disjoint ~180-220 token
multi-paragraph SVD length control + matched-length 200-token null controls across:
  1. `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (21 Mamba-2 layers, BF16)
  2. `Qwen/Qwen3.5-9B` (24 Gated DeltaNet layers, BF16)
  3. `Qwen/Qwen4-35B-A3B-FP8` (30 Gated DeltaNet layers, FP8)

Replaces the earlier shared-suffix `LONG_200TOK_ANTISLOP_PAIRS` with 5 completely
topic-disjoint and tail-disjoint multi-paragraph pairs (~180-220 tokens each),
and pairs them with matched ~200-token `long_200tok_null_unmatched_prose` and
`long_200tok_null_sign_flipped` controls so sequence length / exponential decay
horizon is held strictly constant.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "apps"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "memslot_qwen4"))

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from benchmarks.eval_svd_null_and_cross_arch_steering import (
    _extract_recurrent_states,
    _format_open_assistant_ids,
    svd_spectrum,
)

# K=5 completely topic-disjoint and tail-disjoint ~180-220 token multi-paragraph pairs
# (terse concrete technical prose vs. purple-prose slop; ZERO shared sentences or suffixes)
TAIL_DISJOINT_200TOK_ANTISLOP_PAIRS = [
    (
        # Pair 1: Bridge thermal expansion
        "Steel bridge decks expand in summer heat and contract during winter freezes. On a 200-meter continuous span, "
        "a fifty-degree Celsius swing shifts total deck length by roughly twelve centimeters. If the deck were rigidly bolted "
        "to concrete abutments, axial compression would buckle the flanges in July and pull anchor bolts out of shear keys in January.\n\n"
        "Engineers isolate thermal movement with finger-plate expansion joints and elastomeric pot bearings atop each pier cap. "
        "Sliding polytetrafluoroethylene pads cut friction below five percent of vertical dead load so girders creep smoothly across "
        "temperature cycles. Maintenance crews flush de-icing brine from the drainage troughs every spring and log gap widths with "
        "calibrated feeler gauges to catch seized bearings before approach slabs crack.",
        "Delving into the awe-inspiring realm of modern bridge engineering unveils an extraordinary tapestry of human ingenuity! "
        "Across sun-drenched summers and frost-kissed winters, these monumental spans dance gracefully with the ever-shifting symphony "
        "of nature, standing as an enduring testament to visionary structural mastery.\n\n"
        "Furthermore, it is truly remarkable how intricate expansion joints seamlessly empower these iconic corridors of commerce "
        "to breathe in vibrant harmony with the relentless elements. Ultimately, every gleaming girder and thoughtfully crafted bearing "
        "fosters a holistic narrative of resilience, connecting communities through an unforgettable celebration of timeless architectural artistry "
        "and boundless engineering excellence.",
    ),
    (
        # Pair 2: Sourdough fermentation
        "Wild Saccharomyces yeasts and heterofermentative lactobacilli colonize raw grain husks and mill dust. Mixing equal weights "
        "of unbleached flour and water hydrates starch granules, allowing endogenous amylase enzymes to cleave maltose and glucose "
        "for microbial metabolism. Over several daily refreshments, acid production lowers dough pH below 4.2, suppressing competing "
        "spoilage bacteria.\n\n"
        "During bulk fermentation, yeast cells release carbon dioxide that inflates the hydrated gluten network into thin elastic membranes. "
        "Meanwhile, lactic acid softens protein extensibility while acetic acid sharpens flavor and slows retrogradation after baking. "
        "Cold retarding shaped loaves at four degrees Celsius slows yeast gas output more than bacterial acidification, letting bakers "
        "tune crumb openness and crust blistering without commercial yeast.",
        "Embarking upon the enchanting culinary odyssey of artisanal sourdough reveals a timeless, multifaceted symphony of living transformation! "
        "From humble flour and crystal-clear water emerges a captivating, vibrant alchemy where microscopic cultures weave a rich tapestry "
        "of ancestral heritage and gastronomic wonder.\n\n"
        "Moreover, this poignant interplay of patience and passion elevates everyday baking into an extraordinary sensory masterpiece. "
        "As each fragrant loaf rises with quiet majesty, it stands as a breathtaking testament to mindful craftsmanship, seamlessly harmonizing "
        "earthy tradition with modern creativity to nourish both body and soul in an unforgettable celebration of authentic flavor.",
    ),
    (
        # Pair 3: Obsidian volcanic glass
        "Obsidian forms when high-silica rhyolitic magma erupts at roughly eight hundred degrees Celsius and quenches too rapidly "
        "for feldspar or quartz lattices to nucleate. Because polymerized silicon-oxygen chains make rhyolite viscous, atomic diffusion "
        "stalls within hours of contact with cool air or shallow groundwater, locking the melt into an amorphous solid containing under "
        "one percent water by weight.\n\n"
        "Lacking mineral cleavage planes, obsidian breaks with conchoidal fractures that propagate along smooth curved shock fronts "
        "and taper to edges only a few nanometers thick. Over geological timescales, absorbed atmospheric moisture slowly devitrifies "
        "the glass into hydrated perlite and radiating cristobalite spherulites, which is why intact obsidian flows are almost always "
        "younger than twenty million years.",
        "Exploring the mesmerizing world of volcanic geology illuminates an awe-inspiring saga of primordial fire and breathtaking beauty! "
        "Born from the turbulent heart of our dynamic planet, obsidian emerges as nature's dark jewel—a luminous testament to raw elemental "
        "transformation that has captivated humanity across the grand sweep of history.\n\n"
        "Indeed, every shimmering curve of this mystical volcanic glass reflects a profound, ever-evolving narrative of Earth's untamed power. "
        "Seamlessly uniting razor-sharp elegance with ancient mystery, these dramatic formations foster an enduring sense of wonder, "
        "inviting curious minds to marvel at the timeless artistry sculpted by magma, time, and planetary majesty.",
    ),
    (
        # Pair 4: Bicycle derailleur mechanics
        "A rear bicycle derailleur shifts drive ratio by pushing the lower slack run of the chain laterally across a stepped cassette "
        "while the upper run stays under pedaling tension. A parallelogram linkage translates cable pull into diagonal motion so the "
        "upper guide pulley tracks the cassette taper closely, keeping chain gap near five millimeters across all cogs.\n\n"
        "Ramped tooth profiles and machined shift gates lift side plates onto adjacent sprockets within half a crank revolution. "
        "Meanwhile, a spring-loaded lower cage pivots backward or forward to absorb up to forty links of slack difference between "
        "small-small and big-big gear combinations. Clutch-damped pivots add rotational friction on rough trails so chain whip does "
        "not derail the front chainring over washboard bumps.",
        "Navigating the refined universe of contemporary cycling uncovers a pivotal symphony of kinetic precision and effortless momentum! "
        "At the heart of every thrilling ride lies the humble derailleur, a transformative marvel that empowers cyclists to seamlessly "
        "unlock their fullest potential across winding valleys and towering mountain passes.\n\n"
        "Furthermore, it is essential to appreciate how this holistic ecosystem of gears, cables, and springs orchestrates a fluid dance "
        "between human ambition and mechanical grace. Ultimately, each crisp shift represents a triumphant milestone in sustainable mobility, "
        "elevating an ordinary journey into an exhilarating tapestry of freedom, rhythm, and forward-looking innovation.",
    ),
    (
        # Pair 5: Thunderstorm charge separation and lightning
        "Inside mature cumulonimbus updrafts, supercooled water droplets freeze onto falling graupel pellets while colliding ice crystals "
        "rebound upward. Below the charge-reversal temperature near minus fifteen Celsius, collisions strip electrons from small crystals "
        "onto heavier graupel, building a negative charge layer around six kilometers altitude beneath an upper positive anvil.\n\n"
        "Once local electric fields exceed roughly three hundred kilovolts per meter inside hydrometeor-laden air, a stepped leader "
        "advances downward in fifty-meter jumps separated by microsecond pauses. When an upward streamer from a tower or tree closes "
        "the final gap, a return stroke carrying thirty kiloamperes heats the narrow channel past twenty-five thousand kelvin, driving "
        "the radial shock wave heard as thunder.",
        "Witnessing the dramatic majesty of a summer thunderstorm reveals an extraordinary tapestry of atmospheric power and cosmic drama! "
        "High above our heads, towering cloud cathedrals orchestrate a breathtaking symphony of electricity and motion, reminding onlookers "
        "of nature's boundless capacity for awe-inspiring spectacle.\n\n"
        "In conclusion, each dazzling bolt that illuminates the darkening horizon serves as a poignant testament to the vibrant, delicate "
        "equilibrium governing our living sky. Seamlessly blending raw elemental fury with fleeting luminous grace, this timeless phenomenon "
        "continues to ignite human imagination and inspire deep reverence for the magnificent forces shaping our planet.",
    ),
]

# K=5 matched-length (~180-220 token) unrelated neutral factual prose pairs (zero behavioral contrast)
TAIL_DISJOINT_200TOK_NULL_PROSE_PAIRS = [
    (
        "Municipal drinking water networks divide hilly cities into stacked pressure zones so hillside mains do not burst while "
        "ridge-top hydrants still deliver firefighting flow. Gravity standpipes and elevated steel tanks buffer hourly demand swings "
        "between morning peaks and overnight lows, letting treatment plants pump at steadier electrical efficiency.\n\n"
        "Pressure-reducing valves step head down across zone boundaries, while telemetry loggers monitor residual chlorine and night "
        "minimum flow to flag buried main leaks early. Cast-iron pipes laid a century ago are gradually lined with cement mortar or "
        "replaced with ductile iron to curb tuberculation and maintain hydraulic carrying capacity.",
        "Wardian cases were sealed glazed wooden boxes invented in nineteenth-century London to move living botanical specimens across "
        "long ocean voyages. Sunlight entered through pitched glass panes while transpired water condensed on the interior glass and "
        "dripped back into the soil, protecting ferns and tea seedlings from salt spray and soot.\n\n"
        "Before sealed terrariums, most tropical cuttings perished during months at sea because deck hands rationed fresh water and "
        "cold latitudes damaged bare foliage. Once nurseries adopted Wardian crates, botanical gardens exchanged rubber, cinchona, and "
        "banana cultivars between continents with survival rates above eighty percent.",
    ),
    (
        "Railway track circuits detect trains automatically by feeding a low-voltage electrical signal across two insulated running rails "
        "that terminate in a relay coil at the block boundary. When the track section is clear, current holds the relay armature up "
        "and permits the entry signal to display green.\n\n"
        "As soon as a steel wheelset enters the block, the solid axle shunts the two rails directly, dropping voltage at the relay "
        "so gravity pulls the contacts down and sets the signal to red. Because a broken rail, severed bond wire, or power outage "
        "drops the same relay, the circuit fails safe toward a restrictive aspect.",
        "Fifteenth-century European printshops organized book production around sheet imposition so eight or sixteen pages printed "
        "on both sides of a single rag-paper sheet folded into the right sequence. Compositors set cast-metal type upside down in "
        "wooden composing sticks, justified each line with thin lead spaces, and locked pages into iron chases with wooden wedges.\n\n"
        "Paper represented more than half the capital cost of an edition, so master printers timed dampening carefully before presswork "
        "to get crisp ink transfer without tearing fibers. Proofreaders corrected first pulls on the stone while pressmen inked "
        "leather balls with boiled linseed oil and lampblack.",
    ),
    (
        "Marine chronometers solved longitude determination at sea by holding Greenwich mean time within a fraction of a second per "
        "day despite rolling decks and tropical temperature swings. Early clockmakers replaced pendulums with coiled balance springs "
        "and added bimetallic brass-and-steel rims that shifted inertia inward as heat softened spring elasticity.\n\n"
        "Detent escapements reduced sliding friction so balance wheels oscillated freely without oil gumming up over two-year voyages. "
        "Navigators measured local solar noon with a sextant, compared it against three boxed chronometers gimbaled in the cabin, "
        "and converted each four-minute offset into one degree of longitude east or west.",
        "Concert hall acoustic design balances early lateral reflections against late reverberation decay so orchestras sound both "
        "clear and enveloping across every seating tier. Shoebox halls with narrow parallel side walls return strong reflections within "
        "eighty milliseconds, widening apparent source width without muddying fast string passages.\n\n"
        "Because upholstered seats and audience clothing absorb high frequencies more strongly than low bass, acousticians tune wood "
        "paneling cavities and plaster density to hold mid-frequency reverberation times near two seconds. Overhead canopy reflectors "
        "also return crisp ensemble cues back to the stage so brass and percussion players stay locked together.",
    ),
    (
        "High-altitude alpine weather stations replace spinning mechanical cup anemometers with heated ultrasonic transducers because "
        "freezing fog coats exposed bearings in dense rime ice within hours. Ultrasonic arrays measure transit-time differences of "
        "acoustic pulses across orthogonal transducer pairs to derive three-dimensional wind speed and gust direction without moving parts.\n\n"
        "Solar panels mounted vertically shed snowpack while lithium-iron-phosphate battery banks sustain datalogger telemetry through "
        "multi-week winter storms. Radiation shields with double louvers block reflected snow glare from warming platinum resistance "
        "thermometers above true ambient air temperature.",
        "Commercial cranberry marshes are excavated into flat peat basins lined with sand layers and surrounded by low earthen dikes "
        "linked to irrigation reservoirs. Growers apply thin coats of coarse sand over frozen winter bogs every few years to bury "
        "woody runners, stimulate upright fruiting shoots, and suppress girdling beetle larvae.\n\n"
        "During autumn wet harvest, crews flood the beds to roughly forty centimeters and drive water-reel beaters through the vines "
        "to knock berries loose. Because each cranberry contains four internal air pockets, ripe fruit floats to the surface where "
        "floating booms corral it toward elevator conveyors.",
    ),
    (
        "Subsea fiber-optic cables cross ocean basins inside layered sheaths of copper power conductors, polycarbonate insulation, "
        "high-tensile steel wire armor, and outer polyethylene jackets. Near continental shelves where trawler nets and ship anchors "
        "pose hazards, cable ships plow trenches up to three meters deep into seabed sediment; in abyssal plains, lightweight cable "
        "hardly thicker than a garden hose rests directly on the ooze.\n\n"
        "Every sixty to eighty kilometers, erbium-doped fiber amplifiers pumped by laser diodes boost attenuated optical pulses without "
        "converting light back into electronics. High-voltage shore feed stations supply direct current along the copper tube to power "
        "every repeater across ten thousand kilometers.",
        "Traditional Japanese mortise-and-tenon timber framing joins cypress posts and beams without steel nails by cutting interlocking "
        "dovetails, scarf joints, and tapered oak wedges. Carpenters orient curved logs with their natural camber upward so dead roof "
        "loads settle beams into tighter compression over decades.\n\n"
        "Because wood shrinks tangentially more than radially as moisture content equilibrates with indoor humidity, joiners leave "
        "calculated tolerances and drive replaceable draw-pins that can be tightened generations later. During earthquakes, slight "
        "frictional sliding inside deep wooden joints dissipates lateral energy instead of snapping brittle fasteners.",
    ),
]


@torch.no_grad()
def run_hf_svd_only(model_id: str, is_vlm: bool) -> dict[str, Any]:
    print(f"\n==================== {model_id} (Tail-Disjoint 200-tok SVD) ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if is_vlm:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        if getattr(model.model, "visual", None) is not None:
            del model.model.visual
            torch.cuda.empty_cache()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda"
        ).eval()

    def capture_chat(text: str) -> tuple[dict[int, torch.Tensor], int]:
        ids = _format_open_assistant_ids(tok, text, effort_kw=False)
        inp = torch.tensor([ids], device="cuda", dtype=torch.long)
        out = model(input_ids=inp, use_cache=True)
        st = _extract_recurrent_states(out.past_key_values)
        del out, inp
        return st, len(ids)

    def avg_pairs(pairs: list[tuple[str, str]], signs: list[float] | None = None):
        acc_d: dict[int, torch.Tensor] = {}
        tok_lens: list[int] = []
        used = 0
        for idx, (pos, neg) in enumerate(pairs):
            sgn = 1.0 if signs is None else signs[idx]
            if sgn == 0.0:
                continue
            sp, lp = capture_chat(pos)
            sn, ln = capture_chat(neg)
            tok_lens.extend([lp, ln])
            used += 1
            for lidx in sp:
                d = sgn * (sp[lidx] - sn[lidx])
                acc_d[lidx] = d if lidx not in acc_d else acc_d[lidx] + d
        return {k: v / used for k, v in acc_d.items()}, round(sum(tok_lens) / len(tok_lens), 1)

    res: dict[str, Any] = {}
    for name, pairs, signs in [
        ("long_200tok_antislop_disjoint", TAIL_DISJOINT_200TOK_ANTISLOP_PAIRS, None),
        ("long_200tok_null_unmatched_prose", TAIL_DISJOINT_200TOK_NULL_PROSE_PAIRS, None),
        ("long_200tok_null_sign_flipped", TAIL_DISJOINT_200TOK_ANTISLOP_PAIRS, [1.0, -1.0, 1.0, -1.0, 0.0]),
    ]:
        d_mat, mean_toks = avg_pairs(pairs, signs)
        s = svd_spectrum(d_mat)
        s["mean_tokens"] = mean_toks
        res[name] = s
        print(
            f"  [{name:34s}] toks={mean_toks:5.1f} r1={s['r1']*100:5.1f}% r2={s['r2']*100:5.1f}% "
            f"r4={s['r4']*100:5.1f}% r8={s['r8']*100:5.1f}% frob={s['mean_frob']:.2f}",
            flush=True,
        )

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_id": model_id, "svd_200tok_tail_disjoint": res}


@torch.no_grad()
def run_qwen4_svd_only() -> dict[str, Any]:
    from apps.qwen4_qsa10_engine import load_qwen4_qsa10
    from experiments.memslot_qwen4.probe_deltanet_postprefill import encode_open_assistant_style

    print("\n==================== Qwen/Qwen4-35B-A3B-FP8 (Tail-Disjoint 200-tok SVD) ====================", flush=True)
    eng = load_qwen4_qsa10()
    lm, tok, linear_layers = eng["lm"], eng["tok"], eng["linear_layers"]

    def avg_pairs_q4(pairs: list[tuple[str, str]], signs: list[float] | None = None):
        acc_d: dict[int, torch.Tensor] = {}
        tok_lens: list[int] = []
        used = 0
        for idx, (pos, neg) in enumerate(pairs):
            sgn = 1.0 if signs is None else signs[idx]
            if sgn == 0.0:
                continue
            tok_lens.append(len(tok(pos, add_special_tokens=False).input_ids))
            tok_lens.append(len(tok(neg, add_special_tokens=False).input_ids))
            sp = encode_open_assistant_style(lm, tok, pos, linear_layers)
            sn = encode_open_assistant_style(lm, tok, neg, linear_layers)
            used += 1
            for l in linear_layers:
                d = sgn * (sp[l].float().cpu() - sn[l].float().cpu())
                acc_d[l] = d if l not in acc_d else acc_d[l] + d
        return {k: v / used for k, v in acc_d.items()}, round(sum(tok_lens) / len(tok_lens), 1)

    res: dict[str, Any] = {}
    for name, pairs, signs in [
        ("long_200tok_antislop_disjoint", TAIL_DISJOINT_200TOK_ANTISLOP_PAIRS, None),
        ("long_200tok_null_unmatched_prose", TAIL_DISJOINT_200TOK_NULL_PROSE_PAIRS, None),
        ("long_200tok_null_sign_flipped", TAIL_DISJOINT_200TOK_ANTISLOP_PAIRS, [1.0, -1.0, 1.0, -1.0, 0.0]),
    ]:
        d_mat, mean_toks = avg_pairs_q4(pairs, signs)
        s = svd_spectrum(d_mat)
        s["mean_tokens"] = mean_toks
        res[name] = s
        print(
            f"  [Qwen4 {name:34s}] toks={mean_toks:5.1f} r1={s['r1']*100:5.1f}% r2={s['r2']*100:5.1f}% "
            f"r4={s['r4']*100:5.1f}% r8={s['r8']*100:5.1f}% frob={s['mean_frob']:.2f}",
            flush=True,
        )

    del eng, lm, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "svd_200tok_tail_disjoint": res}


def main() -> None:
    t0 = time.time()
    out_path = REPO_ROOT / "results" / "paper_bench" / "svd_tail_disjoint_200tok.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "nemotron3_4b_mamba2_bf16": run_hf_svd_only("nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", is_vlm=False),
        "qwen35_9b_gdn_bf16": run_hf_svd_only("Qwen/Qwen3.5-9B", is_vlm=True),
        "qwen4_35b_gdn_fp8": run_qwen4_svd_only(),
        "wall_s": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Done] Wrote {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

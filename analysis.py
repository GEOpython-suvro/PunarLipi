"""Test-set statistics reported in the paper, computed from saved predictions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import unicodedata

from punarlipi import corpus
from punarlipi.data import DATASET
from punarlipi.evaluation import score

TASKS = ("partial_letter", "partial_word", "whole_word_gap", "contiguous_span")
LENGTHS = (1, 2, 3, 4)
SYSTEMS = {
    "known_length": {
        "PunarLipi-C": "combined/test_known_length_combined.predictions.jsonl",
        "PunarLipi": "punarlipi/test_known_length.predictions.jsonl",
        "KN-9": "ngram/ngram9kn_bi_b100_test_known_length.predictions.jsonl",
        "WB-7": "ngram/ngram7wb_b100_test_known_length.predictions.jsonl",
        "BiLSTM": "bilstm/test_known_length.predictions.jsonl",
        "BanglaBERT": "banglabert/test_known_length.predictions.jsonl",
        "ByT5-small": "byt5_small/test_known_length.predictions.jsonl",
        "BanglaByT5": "banglabyt5/test_known_length.predictions.jsonl",
    },
    "unknown_length": {
        "PunarLipi-C": "combined/test_unknown_length_combined.predictions.jsonl",
        "PunarLipi": "punarlipi/test_unknown_length.predictions.jsonl",
        "KN-9": "ngram/ngram9kn_bi_b20_test_unknown_length.predictions.jsonl",
        "BanglaBERT": "banglabert/test_unknown_length.predictions.jsonl",
        "ByT5-small": "byt5_small/test_unknown_length.predictions.jsonl",
        "BanglaByT5": "banglabyt5/test_unknown_length.predictions.jsonl",
    },
}
FINE_TUNED = ("BanglaBERT", "ByT5-small", "BanglaByT5")
BANDS = {"unseen": (0, 0), "1-10": (1, 10), "11-100": (11, 100), ">100": (101, 10 ** 9)}


def nfc(text):
    return unicodedata.normalize("NFC", text)


def load_predictions(path, keep):
    return {r["id"]: [nfc(c) for c in r["candidates"]] for r in corpus.jsonl(path) if r["id"] in keep}


def interval(values):
    values = sorted(values)
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


def macro_top1(rows):
    """rows: (gap length, hit) pairs. Mean over lengths of the hit rate."""
    bins = defaultdict(list)
    for length, hit in rows:
        bins[length].append(hit)
    return sum(sum(v) / len(v) for v in bins.values()) / len(bins)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    m, running, adjusted = len(pvalues), 0.0, [0.0] * len(pvalues)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def bootstrap_interval(gold, hits, groups, samples):
    """95% interval of macro top-1 (%) when whole sections are resampled."""
    index = {g: k for k, g in enumerate(groups)}
    table = [[[0, 0] for _ in LENGTHS] for _ in groups]
    for g in gold:
        cell = table[index[g["group_id"]]][g["target_graphemes"] - 1]
        cell[0] += 1
        cell[1] += hits[g["id"]]
    values = []
    for sample in samples:
        rates = []
        for li in range(len(LENGTHS)):
            n = sum(table[s][li][0] for s in sample)
            if n:
                rates.append(sum(table[s][li][1] for s in sample) / n)
        values.append(100 * sum(rates) / len(rates))
    return interval(values)


def paired_bootstrap(gold, a, b, replicates, seed):
    """Difference in macro top-1 (A - B) and its 95% interval, resampling sections."""
    sections = defaultdict(list)
    for g in gold:
        sections[g["group_id"]].append((g["target_graphemes"], a[g["id"]], b[g["id"]]))
    keys = sorted(sections)

    def difference(sample):
        rows = [row for s in sample for row in sections[s]]
        return macro_top1([(n, x) for n, x, _ in rows]) - macro_top1([(n, y) for n, _, y in rows])

    rng = random.Random(seed)
    boots = sorted(difference([rng.choice(keys) for _ in keys]) for _ in range(replicates))
    return difference(keys), boots[int(0.025 * (replicates - 1))], boots[int(0.975 * (replicates - 1))]


def compare(gold_all, hits, regime, reference, others, replicates, seed):
    rows = []
    for other in others:
        for task in TASKS:
            gold = [g for g in gold_all if g["task"] == task]
            diff, low, high = paired_bootstrap(gold, hits[reference], hits[other], replicates, seed)
            b = sum(hits[reference][g["id"]] and not hits[other][g["id"]] for g in gold)
            c = sum(hits[other][g["id"]] and not hits[reference][g["id"]] for g in gold)
            rows.append({"regime": regime, "reference": reference, "versus": other, "task": task,
                         "difference": 100 * diff, "ci": [100 * low, 100 * high],
                         "reference_only": b, "other_only": c, "mcnemar_p": mcnemar_exact(b, c)})
    return rows


def calibration(path, gold):
    """Confidence of the first candidate: a softmax over the beam scores."""
    points = []
    for row in corpus.jsonl(path):
        g = gold.get(row["id"])
        if g is None or not row["beam"]:
            continue
        scores = [s for _, s in row["beam"]]
        top = max(scores)
        confidence = math.exp(scores[0] - top) / sum(math.exp(s - top) for s in scores)
        points.append((confidence, int(nfc(row["beam"][0][0]) == nfc(g["target_text"]))))
    bins = [[] for _ in range(10)]
    for c, h in points:
        bins[min(9, int(c * 10))].append((c, h))
    ece = sum(len(b) / len(points) * abs(sum(c for c, _ in b) / len(b) - sum(h for _, h in b) / len(b))
              for b in bins if b)
    selective = []
    for threshold in (0.3, 0.5, 0.7, 0.9):
        kept = [h for c, h in points if c >= threshold]
        selective.append({"threshold": threshold, "coverage": 100 * len(kept) / len(points),
                          "accuracy": 100 * sum(kept) / len(kept) if kept else None})
    return {"gaps": len(points), "ece": 100 * ece, "bin_sizes": [len(b) for b in bins], "selective": selective}


def length_accuracy(path, gold):
    """How often the first candidate, and any of the 20, has the reference length in code points."""
    stats = defaultdict(lambda: [0, 0, 0])
    for row in corpus.jsonl(path):
        g = gold.get(row["id"])
        if g is None:
            continue
        n = len(nfc(g["target_text"]))
        lengths = [len(nfc(c)) for c in row["candidates"]]
        s = stats[g["task"]]
        s[0] += 1
        s[1] += int(bool(lengths) and lengths[0] == n)
        s[2] += int(n in lengths)
    return {task: {"gaps": s[0], "first_has_length": 100 * s[1] / s[0], "any_has_length": 100 * s[2] / s[0]}
            for task, s in stats.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results/test")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--out", default="results/analysis.json")
    args = parser.parse_args()
    results = Path(args.results)

    gold_all = [g for g in corpus.jsonl(DATASET / "evaluation/test.gold.jsonl") if g["target_graphemes"] in LENGTHS]
    gold_by_id = {g["id"]: g for g in gold_all}
    groups = sorted({g["group_id"] for g in gold_all})
    rng = random.Random(args.seed)
    samples = [[rng.randrange(len(groups)) for _ in groups] for _ in range(args.replicates)]
    report = {"scope": "test gaps of 1-4 EGCs", "gaps": dict(Counter(g["task"] for g in gold_all)),
              "systems": {}, "comparisons": [], "network_vs_fine_tuned": []}

    for regime, systems in SYSTEMS.items():
        predictions = {label: load_predictions(results / path, gold_by_id)
                       for label, path in systems.items() if (results / path).exists()}
        missing = [label for label in systems if label not in predictions]
        if missing:
            print(f"{regime}: no predictions for {', '.join(missing)}")
        hits = {label: {g["id"]: p[g["id"]][:1] == [nfc(g["target_text"])] for g in gold_all}
                for label, p in predictions.items()}
        report["systems"][regime] = {}
        for label, p in predictions.items():
            metrics = score(gold_all, p)
            report["systems"][regime][label] = {
                task: {"top1": 100 * m["top_1_macro_over_observed_length_bins"],
                       "top1_ci": bootstrap_interval([g for g in gold_all if g["task"] == task],
                                                     hits[label], groups, samples),
                       "top20": 100 * m["top_20_macro_over_observed_length_bins"],
                       "cer": 100 * m["codepoint_cer_macro_over_grapheme_length_bins"],
                       "top1_by_length": {n: 100 * v["top_1_exact_match"]
                                          for n, v in m["by_target_graphemes"].items()}}
                for task, m in metrics["by_task"].items()}
        if "PunarLipi-C" in predictions:
            report["comparisons"] += compare(gold_all, hits, regime, "PunarLipi-C",
                                             [x for x in predictions if x != "PunarLipi-C"],
                                             args.replicates, args.seed)
        if "PunarLipi" in predictions:
            report["network_vs_fine_tuned"] += compare(gold_all, hits, regime, "PunarLipi",
                                                       [x for x in FINE_TUNED if x in predictions],
                                                       args.replicates, args.seed)
        if regime == "known_length":
            counts = Counter(m.group() for w in corpus.jsonl(DATASET / "windows/train.jsonl")
                             for m in corpus.word_matches(w["text"]))
            words = [g for g in gold_all if g["task"] == "whole_word_gap"]
            report["whole_words_by_training_frequency"] = {
                band: {"gaps": len(chosen), **{label: 100 * sum(hits[label][g["id"]] for g in chosen) / len(chosen)
                                              for label in predictions}}
                for band, (low, high) in BANDS.items()
                for chosen in [[g for g in words if low <= counts[nfc(g["target_text"])] <= high]] if chosen}
    for family in (report["comparisons"], report["network_vs_fine_tuned"]):
        for row, adjusted in zip(family, holm([r["mcnemar_p"] for r in family])):
            row["mcnemar_p_holm"] = adjusted
    beam_file = results / "punarlipi/test_known_length.beam.jsonl"
    if beam_file.exists():
        report["calibration"] = calibration(beam_file, gold_by_id)
    unknown_file = results / SYSTEMS["unknown_length"]["PunarLipi"]
    if unknown_file.exists():
        report["length_accuracy"] = length_accuracy(unknown_file, gold_by_id)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for regime, systems in report["systems"].items():
        print(f"\n{regime}: top-1 [95% CI] / top-20 / CER (%)")
        for label, tasks in systems.items():
            cells = [f"{t['top1']:.1f} [{t['top1_ci'][0]:.1f}, {t['top1_ci'][1]:.1f}] / {t['top20']:.1f} / {t['cer']:.1f}"
                     for t in (tasks[task] for task in TASKS)]
            print(f"  {label:<12} " + " | ".join(cells))
    print(f"\nPunarLipi-C minus other systems, top-1 points (Holm over {len(report['comparisons'])} tests)")
    for r in report["comparisons"]:
        print(f"  {r['regime']:<14} {r['versus']:<11} {r['task']:<16} {r['difference']:+5.1f} "
              f"[{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]  p_holm={r['mcnemar_p_holm']:.3g}")
    if "calibration" in report:
        print(f"\nECE {report['calibration']['ece']:.1f}%; selective: {report['calibration']['selective']}")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()

"""Build the restoration benchmark from the annotated source text."""
from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import random
import unicodedata

import regex

from punarlipi.corpus import (MARKERS, SPECIALS, Tokenizer, corruption, known_length_input,
                              normalize, units, word_matches)

ROOT = Path(__file__).resolve().parent
PAGE = regex.compile(r"\[page\s+(\d+)\s+ends\s+here\]", regex.I)
DAMAGE = regex.compile(r"\[(lu|wu|gap)(?::([^\]]*))?\]", regex.I)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def scan_annotations(raw):
    """Bracketed tags: chapter, theme and page markers, and the damage tags lu, wu and gap."""
    stack, nodes = [], []
    for i, c in enumerate(raw):
        if c == "[":
            stack.append(i)
        elif c == "]":
            if not stack:
                raise ValueError(f"Unmatched closing bracket at code point {i}")
            start = stack.pop()
            tag = raw[start:i + 1]
            if "\n" in tag or "\r" in tag:
                raise ValueError(f"Tag spans several lines at code point {start}")
            damage = DAMAGE.fullmatch(tag)
            page = PAGE.fullmatch(tag)
            name = regex.split(r"[:\s\]]", tag[1:].strip())[0].lower()
            node = {"id": f"a{start:08d}", "raw_span": [start, i + 1], "raw_tag": tag,
                    "depth": len(stack), "kind": name}
            if damage:
                hints = {}
                params = damage.group(2)
                if params:
                    for item in regex.split(r"[,;]", params):
                        match = regex.fullmatch(r"\s*(u|cp)\s*=\s*([1-9]\d*)\s*", item)
                        if not match or match.group(1) in hints:
                            raise ValueError(f"Invalid tag parameters: {tag}")
                        hints[match.group(1)] = int(match.group(2))
                node.update(hints=hints, scope="poetry" if not stack else "metadata")
            elif page:
                node["page_number"] = int(page.group(1))
            nodes.append(node)
    if stack:
        raise ValueError(f"Unclosed brackets at {stack}")
    return sorted(nodes, key=lambda node: (node["raw_span"][0], -node["raw_span"][1]))


def line_issues(text):
    plain = MARKERS.sub("", text)
    flags = []
    foreign = sorted({c for c in plain if unicodedata.category(c)[0] in "LM"
                      and not "\u0980" <= c <= "\u09ff"})
    if foreign:
        flags.append({"kind": "non_bengali_letter_or_mark", "characters": foreign})
    controls = sorted({c for c in plain if unicodedata.category(c)[0] == "C" and c not in "\u200c\u200d"})
    if controls:
        flags.append({"kind": "unexpected_control", "characters": controls})
    if any(c in plain for c in "[]<>\ufffd"):
        flags.append({"kind": "unparsed_delimiter_or_replacement_character"})
    for cluster in regex.findall(r"\X", plain):
        if cluster and unicodedata.category(cluster[0])[0] == "M":
            flags.append({"kind": "orphan_combining_mark", "cluster": cluster})
            break
    return flags


def parse_corpus(raw):
    nodes = scan_annotations(raw)
    top = [n for n in nodes if n["depth"] == 0]
    pages = [n for n in top if n["kind"] == "page"]
    nums = [n["page_number"] for n in pages]
    if nums != sorted(set(nums)):
        raise ValueError("Page markers must be unique and increasing")
    page_starts = [n["raw_span"][0] for n in pages]
    lines, sections, review = [], [], []
    active_section = {"id": "section0000", "theme_annotation_id": None}
    sections.append(active_section)
    cursor = 0

    def emit(start, end, raw_parts, damage_ids, reasons):
        text = normalize("".join(raw_parts))
        if not text:
            return
        block = bisect.bisect_left(page_starts, start)
        end_page = nums[block] if block < len(nums) else None
        lower = nums[block - 1] + 1 if block else None
        issues = line_issues(text) + reasons
        # Damaged or flagged lines are used only for the natural-gap file.
        row = {"id": f"line{len(lines) + 1:06d}", "raw_span": [start, end], "text": text,
               "group_id": active_section["id"], "page_block_id": f"pageblock{block + 1:04d}",
               "possible_page_range": [lower, end_page],
               "damage_annotation_ids": damage_ids[:], "quality_flags": issues,
               "eligible_observed_text": not damage_ids and not issues}
        if issues:
            review.append({"line_id": row["id"], "raw_span": row["raw_span"],
                           "text": text, "issues": issues})
        lines.append(row)

    offset = 0
    for raw_line in raw.splitlines(keepends=True):
        end = offset + len(raw_line.rstrip("\r\n"))
        pos, start = offset, offset
        parts, damage_ids, reasons = [], [], []
        while cursor < len(top) and top[cursor]["raw_span"][0] < end:
            node = top[cursor]
            a, b = node["raw_span"]
            if a < offset:
                raise ValueError("Tag crosses a line break")
            parts.append(raw[pos:a])
            if node["kind"] in {"lu", "wu", "gap"}:
                parts.append(f"<{node['kind'].upper()}>")
                damage_ids.append(node["id"])
            else:
                emit(start, a, parts, damage_ids, reasons)
                parts, damage_ids, reasons = [], [], []
                start = b
                if node["kind"] == "theme":
                    active_section = {"id": f"section{len(sections):04d}",
                                      "theme_annotation_id": node["id"]}
                    sections.append(active_section)
                elif node["kind"] not in {"page", "cite", "chapter"}:
                    reasons.append({"kind": "unrecognized_tag", "annotation_id": node["id"]})
            pos = b
            cursor += 1
        parts.append(raw[pos:end])
        emit(start, end, parts, damage_ids, reasons)
        offset += len(raw_line)
    if cursor != len(top):
        raise ValueError("Some tags were not processed")
    used = {line["group_id"] for line in lines}
    sections = [section for section in sections if section["id"] in used]
    return nodes, lines, sections, review


def split_sections(sections, lines, config):
    """Assign whole theme sections to splits and exclude lines that repeat across splits."""
    ids = sorted(section["id"] for section in sections)
    random.Random(config["seed"]).shuffle(ids)
    ntest = max(1, round(len(ids) * config["split_fractions"]["test"]))
    nvalid = max(1, round(len(ids) * config["split_fractions"]["validation"]))
    mapping = {group: ("test" if i < ntest else "validation" if i < ntest + nvalid else "train")
               for i, group in enumerate(ids)}
    grouped = defaultdict(list)
    for i, line in enumerate(lines):
        line["split"] = mapping[line["group_id"]]
        grouped[line["group_id"]].append(i)
    guard = config["boundary_guard_lines"]
    for indices in grouped.values():
        for i in set(indices[:guard] + indices[-guard:]) if guard else []:
            lines[i]["supervision_exclusion"] = "theme_boundary_guard"
    # Drop lines already seen in an earlier split (train, validation, test).
    owner = {}
    excluded = []
    for split in ("train", "validation", "test"):
        for line in lines:
            if line["split"] != split or not line["eligible_observed_text"] or line.get("supervision_exclusion"):
                continue
            key = line["text"]
            if key in owner and owner[key] != split:
                line["supervision_exclusion"] = "exact_line_in_earlier_split"
                excluded.append({"line_id": line["id"], "split": split, "owner_split": owner[key],
                                 "sha256": digest(key.encode())})
            else:
                owner[key] = split
    for section in sections:
        section["split"] = mapping[section["id"]]
    return excluded


def build_windows(lines, config):
    windows, exclusions, pending = [], [], []
    # Room for <BOS>, <EOS> and the extra marker of an unknown-length gap.
    limit = config["encoder_max_tokens"] - 3

    def flush():
        if not pending:
            return
        text = "\n".join(line["text"] for line in pending)
        if len(text) >= config["minimum_window_codepoints"]:
            first = pending[0]
            windows.append({"id": f"window_{first['id']}_{pending[-1]['id']}",
                            "text": text, "group_id": first["group_id"], "split": first["split"],
                            "page_block_id": first["page_block_id"],
                            "source_line_ids": [line["id"] for line in pending],
                            "text_sha256": digest(text.encode())})
        else:
            exclusions.append({"line_ids": [line["id"] for line in pending], "reason": "short_clean_run"})
        pending.clear()

    for line in lines:
        if not line["eligible_observed_text"] or line.get("supervision_exclusion"):
            flush()
            continue
        if len(line["text"]) > limit:
            flush()
            exclusions.append({"line_ids": [line["id"]], "reason": "line_exceeds_context_limit"})
            continue
        if pending and (line["group_id"] != pending[0]["group_id"] or
                        line["page_block_id"] != pending[0]["page_block_id"] or
                        sum(len(x["text"]) + 1 for x in pending) + len(line["text"]) > limit):
            flush()
        pending.append(line)
    flush()
    return windows, exclusions


def shingles(text, size):
    words = [m.group() for m in word_matches(text)]
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def filter_window_duplicates(windows, config):
    """Drop windows that repeat, or nearly repeat, a window of the same or an earlier split."""
    accepted, removed, inverted, sets, exact = [], [], defaultdict(set), {}, {}
    threshold = config["near_duplicate_jaccard_threshold"]
    for split in ("train", "validation", "test"):
        for window in windows:
            if window["split"] != split:
                continue
            key = window["text_sha256"]
            previous = exact.get(key)
            sim = 1.0 if previous else None
            sh = shingles(window["text"], config["near_duplicate_word_shingle_size"])
            if previous is None and sh:
                candidates = set().union(*(inverted[s] for s in sh))
                for candidate in sorted(candidates):
                    other = sets[candidate]
                    if min(len(sh), len(other)) / max(len(sh), len(other)) < threshold:
                        continue
                    score = len(sh & other) / len(sh | other)
                    if score >= threshold:
                        previous, sim = candidate, score
                        break
            if previous is not None:
                removed.append({"window_id": window["id"], "split": split,
                                "duplicate_of": previous, "jaccard": sim,
                                "reason": "exact_or_near_duplicate_window"})
                continue
            accepted.append(window)
            exact[key] = window["id"]
            sets[window["id"]] = sh
            for item in sh:
                inverted[item].add(window["id"])
    return accepted, removed


def vocabularies(windows, config):
    train = [w for w in windows if w["split"] == "train"]
    frequency = Counter(m.group() for w in train for m in word_matches(w["text"]))
    ordered = sorted(frequency, key=lambda word: (-frequency[word], word))
    # The whole Bengali block, so the vocabulary does not depend on held-out text.
    fixed = {chr(i) for i in range(0x980, 0xa00) if unicodedata.category(chr(i)) != "Cn"}
    fixed.update("\n \u0964\u0965\u200c\u200d")
    observed = {c for window in train for c in window["text"]}
    tokens = SPECIALS + sorted(fixed | observed, key=ord)
    chars = {"id_to_token": tokens, "token_to_id": {t: i for i, t in enumerate(tokens)}}
    words = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"] + [w for w in ordered if frequency[w] >= config["word_min_frequency"]]
    word_vocab = {"minimum_frequency": config["word_min_frequency"], "id_to_token": words,
                  "token_to_id": {w: i for i, w in enumerate(words)}}
    return chars, word_vocab, frequency


def natural_gap_cases(lines, annotations, config):
    """Tagged damage in the verse with its surrounding lines. These gaps are not scored."""
    by_id = {node["id"]: node for node in annotations}
    groups = defaultdict(list)
    for line in lines:
        groups[line["group_id"]].append(line)
    result = []
    for group in groups.values():
        for position, line in enumerate(group):
            markers = list(MARKERS.finditer(line["text"]))
            if len(markers) != len(line["damage_annotation_ids"]):
                raise AssertionError("Damage tags and markers do not match")
            for index, annotation_id in enumerate(line["damage_annotation_ids"]):
                annotation = by_id[annotation_id]
                m = markers[index]
                focus = line["text"][:m.start()] + "<TARGET>" + line["text"][m.start():]
                context = [focus]
                context_ids = [line["id"]]
                left, right = position - 1, position + 1
                # Add whole lines from the same section and page while they fit.
                while left >= 0 or right < len(group):
                    changed = False
                    for side in ("left", "right"):
                        j = left if side == "left" else right
                        if not 0 <= j < len(group):
                            continue
                        neighbor = group[j]
                        allowed = neighbor["page_block_id"] == line["page_block_id"]
                        trial = ([neighbor["text"]] + context) if side == "left" else (context + [neighbor["text"]])
                        if allowed and len(units("\n".join(trial))) + 2 <= config["encoder_max_tokens"]:
                            context = trial
                            context_ids = ([neighbor["id"]] + context_ids) if side == "left" else context_ids + [neighbor["id"]]
                            changed = True
                            if side == "left":
                                left -= 1
                            else:
                                right += 1
                        elif side == "left":
                            left = -1
                        else:
                            right = len(group)
                    if not changed:
                        break
                input_text = "\n".join(context)
                if len(units(input_text)) + 2 > config["encoder_max_tokens"]:
                    raise ValueError("A line with a natural gap exceeds the input limit")
                result.append({"id": annotation_id, "input_text": input_text, "type": annotation["kind"],
                               "hints": annotation["hints"], "group_id": line["group_id"],
                               "source_split": line["split"], "source_line_ids": context_ids,
                               "focus_line_id": line["id"], "possible_page_range": line["possible_page_range"],
                               "raw_span": annotation["raw_span"], "raw_tag": annotation["raw_tag"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="data/mahabharat.txt")
    parser.add_argument("--config", default="configs/dataset.json")
    parser.add_argument("--output", default="dataset")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out} is not empty; pass --overwrite to rebuild it")
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    raw_bytes = (ROOT / args.source).read_bytes()
    raw = raw_bytes.decode("utf-8-sig")
    annotations, lines, sections, review = parse_corpus(raw)
    print(f"Parsed {len(lines)} lines and {len(annotations)} tags", flush=True)
    duplicates = split_sections(sections, lines, config)
    windows, exclusions = build_windows(lines, config)
    windows, removed_windows = filter_window_duplicates(windows, config)
    print(f"Kept {len(windows)} windows", flush=True)
    chars, word_vocab, frequency = vocabularies(windows, config)
    tokenizer = Tokenizer(chars, word_vocab)
    natural = natural_gap_cases(lines, annotations, config)
    examples = {}
    skipped = Counter()
    for split in ("validation", "test"):
        rows = []
        for window in windows:
            if window["split"] != split:
                continue
            seen = set()
            for replicate in range(config["evaluation_replicates"]):
                for task in config["tasks"]:
                    row = corruption(window, task, config["seed"], replicate=replicate,
                                     max_span=config["span_graphemes_max"])
                    if row is None:
                        skipped[f"{split}:{task}:no_eligible_span"] += 1
                        continue
                    if row["target_codepoints"] + 1 > config["decoder_max_tokens"]:
                        skipped[f"{split}:{task}:too_long"] += 1
                        continue
                    key = (task, tuple(row["target_span_codepoints"]))
                    if key in seen:
                        skipped[f"{split}:{task}:repeated_gap"] += 1
                        continue
                    seen.add(key)
                    assert len(tokenizer.encode(row["input_text"], bos=True, eos=True)) <= config["encoder_max_tokens"]
                    assert tokenizer.c2i["<UNK>"] not in tokenizer.encode(row["target_text"])
                    rows.append(row)
        examples[split] = rows

    write_json(out / "build_config.json", config)
    write_json(out / "splits.json", {"seed": config["seed"], "sections": sections,
                                    "window_ids": {split: [w["id"] for w in windows if w["split"] == split]
                                                   for split in ("train", "validation", "test")}})
    write_json(out / "vocab/characters.json", chars)
    write_json(out / "vocab/words.json", word_vocab)
    for split in ("train", "validation", "test"):
        write_jsonl(out / f"windows/{split}.jsonl", [w for w in windows if w["split"] == split])
    for split, rows in examples.items():
        write_jsonl(out / f"evaluation/{split}.known_length.inputs.jsonl", [
            {"id": row["id"], "input_text": known_length_input(row), "task": row["task"]} for row in rows])
        write_jsonl(out / f"evaluation/{split}.inputs.jsonl", [
            {key: row[key] for key in ("id", "input_text", "task")} for row in rows])
        write_jsonl(out / f"evaluation/{split}.gold.jsonl", [
            {key: row[key] for key in ("id", "target_text", "task", "group_id", "window_id",
                                       "target_codepoints", "target_graphemes", "target_words")}
            for row in rows])
    write_jsonl(out / "natural_gaps.jsonl", natural)
    write_jsonl(out / "audit/review_queue.jsonl", review)
    write_jsonl(out / "audit/cross_split_duplicate_lines.jsonl", duplicates)
    write_jsonl(out / "audit/excluded_windows.jsonl", exclusions + removed_windows)

    stats = {}
    for split in ("train", "validation", "test"):
        ws = [w for w in windows if w["split"] == split]
        words = [m.group() for w in ws for m in word_matches(w["text"])]
        rows = examples.get(split, [])
        stats[split] = {
            "sections": sum(s["split"] == split for s in sections), "windows": len(ws),
            "codepoints": sum(len(w["text"]) for w in ws),
            "word_occurrences": len(words), "unique_words": len(set(words)),
            "words_outside_vocabulary": sum(w not in tokenizer.w2i for w in words),
            "gaps": len(rows), "gaps_by_task": dict(Counter(r["task"] for r in rows)),
            "span_gaps_by_length": dict(sorted(Counter(r["target_graphemes"] for r in rows
                                                       if r["task"] == "contiguous_span").items()))}
    found_pages = [n["page_number"] for n in annotations if n["kind"] == "page"]
    write_json(out / "audit/statistics.json", {
        "source_codepoints": len(raw), "lines": len(lines), "theme_sections": len(sections),
        "page_markers": len(found_pages),
        "missing_page_markers": [i for i in range(min(found_pages, default=0), max(found_pages, default=-1) + 1)
                                 if i not in found_pages],
        "damage_tags_in_verse": dict(Counter(r["type"] for r in natural)),
        "damage_tags_in_headings": dict(Counter(a["kind"] for a in annotations if a.get("scope") == "metadata")),
        "lines_for_review": len(review),
        "lines_with_damage_tags": sum(bool(l["damage_annotation_ids"]) for l in lines),
        "section_boundary_lines_excluded": sum(l.get("supervision_exclusion") == "theme_boundary_guard" for l in lines),
        "cross_split_duplicate_lines_excluded": len(duplicates),
        "duplicate_windows_excluded": len(removed_windows),
        "window_exclusion_reasons": dict(Counter(r["reason"] for r in exclusions + removed_windows)),
        "character_vocabulary": len(chars["id_to_token"]),
        "word_vocabulary": len(word_vocab["id_to_token"]),
        "training_word_types": len(frequency), "skipped_gaps": dict(skipped), "splits": stats})
    write_json(out / "manifest.json", {
        "source": args.source, "source_sha256": digest(raw_bytes),
        "python": platform.python_version(), "regex": regex.__version__,
        "unicode": unicodedata.unidata_version,
        "files_sha256": {p.relative_to(out).as_posix(): digest(p.read_bytes())
                         for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"}})
    print(json.dumps({"output": str(out), "characters": len(chars["id_to_token"]),
                      "words": len(word_vocab["id_to_token"]), "natural_gaps": len(natural),
                      "gaps": {key: len(value) for key, value in examples.items()}}, indent=2))


if __name__ == "__main__":
    main()

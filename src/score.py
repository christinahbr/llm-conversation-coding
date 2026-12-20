"""Score LLM codes against human (gold) codes at the instance level.

Matching follows the held-out validation in the README:
  - Spans are ranges of transcript units (turns). Only instances whose first turn starts before 8:00 count.
  - Precision: an LLM instance is a true positive when a gold instance covers at least 50% of the LLM span
    and has the same code. It is a false positive otherwise (gold codes are assumed to cover every
    instance a reviewer accepted, as they did in the validation, where every LLM instance was adjudicated).
  - Recall: a gold instance is caught when an LLM instance of the same code covers at least 50% of it.
  - Detection recall ignores the code: any LLM instance covering at least 50% of the gold span.

Gold codes: CSV with columns conversation, code, start_unit_id, end_unit_id (conversation = transcript
file stem). LLM codes: one JSON per conversation from code_transcript.py.

    python src/score.py --gold example/demo_gold.csv --llm output/ --transcripts example/
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

CODES = ["TS", "EA", "SS", "CCI"]
WINDOW_S = 480.0
MIN_COVER = 0.5
UNIT = re.compile(r"^\[(\S+)\] \S+ \((\d+(?:\.\d+)?)s")


def load_units(path: Path) -> dict[str, tuple[int, float]]:
    """unit_id -> (position in transcript, start time in seconds)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = UNIT.match(line)
        if m:
            out[m.group(1)] = (len(out), float(m.group(2)))
    return out


def cover(span: tuple[int, int], other: tuple[int, int]) -> float:
    """Share of `span`'s units that fall inside `other`."""
    lo, hi = max(span[0], other[0]), min(span[1], other[1])
    return max(0, hi - lo + 1) / (span[1] - span[0] + 1)


def to_spans(rows, units):
    out = []
    for code, s, e in rows:
        if s in units and e in units and units[s][1] < WINDOW_S:
            out.append((units[s][0], units[e][0], code))
    return out


def score(gold: dict, llm: dict) -> dict:
    """gold, llm: conversation -> list of (start_pos, end_pos, code)."""
    tp, fp, caught, missed, detected = (defaultdict(int) for _ in range(5))
    for conv in set(gold) | set(llm):
        G, L = gold.get(conv, []), llm.get(conv, [])
        for s, e, c in L:
            best = max(G, key=lambda g: cover((s, e), g[:2]), default=None)
            hit = best is not None and cover((s, e), best[:2]) >= MIN_COVER and best[2] == c
            (tp if hit else fp)[c] += 1
        for a, b, c in G:
            near = [l for l in L if cover((a, b), l[:2]) >= MIN_COVER]
            (caught if any(l[2] == c for l in near) else missed)[c] += 1
            detected[c] += bool(near)
    return dict(tp=tp, fp=fp, caught=caught, missed=missed, detected=detected)


def prf(tp, fp, caught, missed):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = caught / (caught + missed) if caught + missed else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
    return p, r, f


def report(m: dict) -> None:
    print(f"{'code':5} {'precision':>10} {'recall':>8} {'F1':>6} {'detection recall':>18}")
    tot = defaultdict(int)
    for c in CODES + ["ALL"]:
        if c == "ALL":
            vals = [tot[k] for k in ("tp", "fp", "caught", "missed", "detected")]
        else:
            vals = [m[k][c] for k in ("tp", "fp", "caught", "missed", "detected")]
            for k, v in zip(("tp", "fp", "caught", "missed", "detected"), vals):
                tot[k] += v
        tp, fp, caught, missed, det = vals
        if c != "ALL" and not (tp + fp + caught + missed):
            continue
        p, r, f = prf(tp, fp, caught, missed)
        n = caught + missed
        print(f"{c:5} {p:10.2f} {r:8.2f} {f:6.2f} {det / n if n else float('nan'):18.2f}   (gold n = {n})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--llm", type=Path, required=True, help="folder of LLM JSON outputs")
    ap.add_argument("--transcripts", type=Path, required=True, help="folder of transcript .txt files")
    a = ap.parse_args()
    rows = defaultdict(list)
    with open(a.gold, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["conversation"]].append((r["code"], r["start_unit_id"], r["end_unit_id"]))
    gold, llm = {}, {}
    for conv in rows:
        units = load_units(a.transcripts / f"{conv}.txt")
        gold[conv] = to_spans(rows[conv], units)
        f = a.llm / f"{conv}.json"
        if f.exists():
            inst = json.loads(f.read_text(encoding="utf-8"))["instances"]
            llm[conv] = to_spans([(i["code"], i["start_unit_id"], i["end_unit_id"]) for i in inst], units)
        else:
            print(f"no LLM output for {conv}; its gold instances count as missed")
    report(score(gold, llm))


if __name__ == "__main__":
    main()

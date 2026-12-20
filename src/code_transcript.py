"""Code conversation transcripts for shared-reality behaviors with Claude.

Two passes per conversation:
  1. The model codes the whole transcript (instances plus rejected candidates).
  2. A gap check: the model sees pass 1's instances and looks only for what pass 1 missed.
Pass-2 instances that overlap a pass-1 instance are dropped, so pass 1 wins where both coded.

The system prompt is cached (1-hour TTL), so every call after the first reads it at a fraction of the
input price. Output is parsed straight into the pydantic schema in schema.py.

Usage:
    export ANTHROPIC_API_KEY=...
    python src/code_transcript.py example/demo_affiliation.txt --out-dir output/

The validation reported in the README used claude-opus-4-8 with this exact pipeline (--model to change it).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).parent))
from schema import CodedInstance, CodingResult

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT_PATH = ROOT / "prompt" / "system_prompt.md"
PASS2_ADDENDUM_PATH = ROOT / "prompt" / "pass2_addendum.md"
DEFAULT_MODEL = "claude-opus-4-8"
MAX_ATTEMPTS = 3
# The model codes the first 8 minutes; it sees up to 9 minutes as context (see the prompt).
CONTEXT_CUTOFF_S = 540.0

START_TIME = re.compile(r"(\d+(?:\.\d+)?)s[–\-]")
VALID_UNIT_ID = re.compile(r"_(\d+)$")
# Rare generation glitch: a stray JSON fragment ("},") at the end of a free-text field.
SUSPICIOUS = re.compile(r"[{}]|,\s*$")
TRAILING_ARTIFACT = re.compile(r"[\s{}\[\],]+$")


def truncate_to_context(text: str, cutoff_s: float = CONTEXT_CUTOFF_S) -> str:
    """Drop turns (and laughter lines) that begin at or after the context cutoff."""
    kept = []
    for line in text.splitlines():
        m = START_TIME.search(line)
        if m and float(m.group(1)) >= cutoff_s:
            continue
        kept.append(line)
    return "\n".join(kept)


def call_model(client, model, system_prompt, user_content, addendum="") -> CodingResult | None:
    # The base prompt is identical across passes and conversations, so it is the cached block;
    # the pass-2 addendum goes in a second, uncached block so the cached bytes never change.
    system = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    if addendum:
        system.append({"type": "text", "text": addendum})
    response = client.messages.parse(
        model=model,
        max_tokens=16000,  # larger budgets let thinking run long and the JSON degrade
        system=system,
        thinking={"type": "adaptive"},
        messages=[{"role": "user", "content": user_content}],
        output_format=CodingResult,
    )
    u = response.usage
    print(f"    tokens: in={u.input_tokens} cache_write={u.cache_creation_input_tokens or 0} "
          f"cache_read={u.cache_read_input_tokens or 0} out={u.output_tokens}")
    return response.parsed_output


def drop_invalid_unit_ids(result: CodingResult) -> None:
    """Drop items whose unit IDs aren't real IDs (an occasional placeholder such as "x")."""
    ok = lambda x: VALID_UNIT_ID.search(x.start_unit_id) and VALID_UNIT_ID.search(x.end_unit_id)
    result.instances[:] = [i for i in result.instances if ok(i)]
    result.rejected_candidates[:] = [c for c in result.rejected_candidates if ok(c)]


def suspicious_fields(result: CodingResult) -> list[str]:
    return ([i.rationale for i in result.instances if SUSPICIOUS.search(i.rationale)]
            + [c.reason_rejected for c in result.rejected_candidates if SUSPICIOUS.search(c.reason_rejected)])


def strip_artifacts(result: CodingResult) -> None:
    for i in result.instances:
        i.rationale = TRAILING_ARTIFACT.sub("", i.rationale)
    for c in result.rejected_candidates:
        c.reason_rejected = TRAILING_ARTIFACT.sub("", c.reason_rejected)


def code_once(client, model, system_prompt, user_content, addendum="") -> CodingResult:
    """One pass, retried on parse failures, truncated output or stray JSON fragments."""
    fallback = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = call_model(client, model, system_prompt, user_content, addendum)
        except Exception as e:  # parse or API error: keep any earlier result and retry
            print(f"    attempt {attempt} failed ({type(e).__name__}: {e}); retrying")
            continue
        if result is None:  # hit max_tokens
            print(f"    attempt {attempt} returned no parsed output; retrying")
            continue
        drop_invalid_unit_ids(result)
        if not suspicious_fields(result):
            return result
        fallback = result
        print(f"    attempt {attempt} had stray JSON fragments in a rationale; retrying")
    if fallback is None:
        raise RuntimeError(f"no valid output after {MAX_ATTEMPTS} attempts")
    strip_artifacts(fallback)
    return fallback


def position(unit_id: str) -> int:
    return int(unit_id.rsplit("_", 1)[-1])


def overlaps(a: CodedInstance, b: CodedInstance) -> bool:
    return position(a.start_unit_id) <= position(b.end_unit_id) and position(b.start_unit_id) <= position(a.end_unit_id)


def code_two_pass(client, model, system_prompt, addendum, transcript) -> CodingResult:
    p1 = code_once(client, model, system_prompt, transcript)
    found = "\n".join(f"- {i.code.value} {i.start_unit_id}-{i.end_unit_id}: {i.rationale}" for i in p1.instances)
    p2 = code_once(client, model, system_prompt,
                   f"{transcript}\n\n## First-pass instances already found (do not repeat these):\n"
                   f"{found or '(none -- the first pass found no instances at all)'}", addendum)
    new = [i for i in p2.instances if not any(overlaps(i, j) for j in p1.instances)]
    print(f"    pass 1: {len(p1.instances)} instances; pass 2: {len(new)} new")
    return CodingResult(instances=p1.instances + new,
                        rejected_candidates=p1.rejected_candidates + p2.rejected_candidates)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcripts", nargs="+", type=Path, help="transcript .txt files (format: see example/)")
    ap.add_argument("--out-dir", type=Path, default=Path("output"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    addendum = PASS2_ADDENDUM_PATH.read_text(encoding="utf-8")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    client = anthropic.Anthropic()
    for path in a.transcripts:
        print(f"coding {path.name}")
        result = code_two_pass(client, a.model, system_prompt, addendum,
                               truncate_to_context(path.read_text(encoding="utf-8")))
        out = a.out_dir / f"{path.stem}.json"
        out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(f"  -> {len(result.instances)} instances, {len(result.rejected_candidates)} rejected candidates: {out}")


if __name__ == "__main__":
    main()

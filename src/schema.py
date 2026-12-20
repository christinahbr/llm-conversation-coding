"""Structured output schema for shared-reality behavior coding.

Matches the RAs' actual annotation unit: a discrete instance of one of the
four behaviors, spanning one or more transcript turns -- not a per-turn label.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Code(str, Enum):
    TS = "TS"    # Thought Similarity
    EA = "EA"    # Explicit Agreement
    SS = "SS"    # Synchronous Speech
    CCI = "CCI"  # Co-Construct Ideas


class Confidence(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class CodedInstance(BaseModel):
    code: Code
    start_unit_id: str
    end_unit_id: str
    confidence: Confidence
    alternative_codes: list[Code] = Field(default_factory=list)
    rationale: str


class RejectedCandidate(BaseModel):
    """A span seriously considered as a possible instance of one of the four
    codes, but ultimately left out of `instances`. Distinct from
    `alternative_codes` on a CodedInstance (which is for instances that WERE
    included, where the model was torn between two codes) -- this is for
    moments looked at and deliberately excluded, kept for human review of
    near-misses and recall gaps.
    """
    code: Code
    start_unit_id: str
    end_unit_id: str
    reason_rejected: str


class CodingResult(BaseModel):
    instances: list[CodedInstance]
    rejected_candidates: list[RejectedCandidate] = Field(default_factory=list)

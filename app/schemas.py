"""Validated contracts shared by planning, tools, reports and the API."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

Aspect = Literal['problem', 'method', 'data', 'results', 'limitations', 'cost']


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Budget(Contract):
    max_tools: int = Field(default=24, ge=1, le=60)
    max_model_calls: int = Field(default=6, ge=0, le=12)
    max_tokens: int = Field(default=20000, ge=512, le=80000)
    max_seconds: int = Field(default=300, ge=5, le=900)
    max_context_chars: int = Field(default=24000, ge=1000, le=50000)


class ResearchRequest(Contract):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal['research', 'compare'] = 'research'
    paper_ids: list[str] = Field(default_factory=list, max_length=5)
    session_id: str | None = None
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=128)
    budget: Budget = Field(default_factory=Budget)


class PlanOutput(Contract):
    goal: str = Field(max_length=2000)
    aspects: list[Aspect] = Field(min_length=1, max_length=6)
    assumptions: list[str] = Field(default_factory=list, max_length=6)


class ClaimDraft(Contract):
    aspect: Aspect
    statement: str = Field(min_length=1, max_length=1500)
    evidence_ids: list[str] = Field(default_factory=list, max_length=8)
    kind: Literal['fact', 'inference', 'recommendation', 'quote'] = 'fact'
    conditions: str = Field(default='', max_length=1000)
    # Values must be evidenced; missing conditions stay null/absent.
    experiment_conditions: dict[str, dict[str, str | None]] = Field(default_factory=dict)


class ReportDraft(Contract):
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(default='', max_length=1500)
    claims: list[ClaimDraft] = Field(default_factory=list, max_length=30)
    open_questions: list[str] = Field(default_factory=list, max_length=12)
    next_steps: list[str] = Field(default_factory=list, max_length=8)


class Verdict(Contract):
    claim_id: str
    status: Literal['supported', 'contradicted', 'insufficient']
    reason: str = Field(max_length=800)


class VerificationOutput(Contract):
    verdicts: list[Verdict] = Field(default_factory=list, max_length=30)


class ReportEdit(Contract):
    revision: int = Field(ge=1)
    claim_id: str
    statement: str = Field(min_length=1, max_length=1500)

"""Decision models (System One decision class).

Decision models evaluate a shared ``state`` against named typed ``questions``
and return typed answers with calibrated probabilities. Cloudflare defines
this as the "decision" branch of System One models, alongside extraction
models.
"""

from msgflux.models.decision.adapter import (
    build_decision_request,
    build_output_from_answers,
    build_state_from_agent_inputs,
    materialize_messages,
    questions_from_generation_schema,
)
from msgflux.models.decision.api import (
    DecisionAPIAdapter,
    PreparedDecisionRequest,
    canonical_questions,
    decode_answer_map,
    normalize_questions,
    validate_question_name,
)
from msgflux.models.decision.base import DecisionHTTPModel
from msgflux.models.decision.primitives import (
    Box,
    BoxAnswer,
    Choice,
    ChoiceAnswer,
    DecisionAnswer,
    DecisionQuestion,
    Locate,
    LocateAnswer,
    Noul,
    NoulAnswer,
    RawAnswer,
    RefusalAnswer,
    Score,
    ScoreAnswer,
    answer_from_payload,
    is_decision_annotation,
    question_from_annotation,
    question_from_payload,
    unwrap_annotation,
)

__all__ = [
    "Box",
    "BoxAnswer",
    "Choice",
    "ChoiceAnswer",
    "DecisionAPIAdapter",
    "DecisionAnswer",
    "DecisionHTTPModel",
    "DecisionQuestion",
    "Locate",
    "LocateAnswer",
    "Noul",
    "NoulAnswer",
    "PreparedDecisionRequest",
    "RawAnswer",
    "RefusalAnswer",
    "Score",
    "ScoreAnswer",
    "answer_from_payload",
    "build_decision_request",
    "build_output_from_answers",
    "build_state_from_agent_inputs",
    "canonical_questions",
    "decode_answer_map",
    "is_decision_annotation",
    "materialize_messages",
    "normalize_questions",
    "question_from_annotation",
    "question_from_payload",
    "questions_from_generation_schema",
    "unwrap_annotation",
    "validate_question_name",
]

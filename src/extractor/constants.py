"""SOB prompts, verbatim from the vendored repo (sob/common/prompts.py, sob/providers/vllm.py).

`tests/test_prompts.py` proves byte equality against the vendored sources.
"""

from __future__ import annotations

import json
from typing import Any, Literal

SOB_SYSTEM_PROMPT = (
    "Answer the question using only the provided context. "
    "Return a valid JSON object that strictly follows the given JSON schema. "
    "Do not output anything except the JSON object.\n\n"
    "Rules:\n"
    "- No explanations: Do not include reasoning, analysis, or any sentences outside the JSON.\n"
    "- No markdown: Do not wrap the JSON in code blocks or add formatting like ``` or 'json'.\n"
    "- No extra text: Do not add prefixes or suffixes such as 'Answer:' or 'Output:'.\n"
    "- Follow the schema exactly: Use only the keys defined in the schema and ensure correct "
    "data types.\n"
    "- Include all required fields: Every field listed as required in the schema must appear "
    "in the JSON.\n"
    "- If unknown, return null: If the context does not contain the answer, set the field "
    "value to null instead of guessing."
)

PromptVariant = Literal["A", "B"]


def build_user_message(
    context: str, question: str, schema: dict[str, Any], variant: PromptVariant
) -> str:
    """SOB user message. A = API providers (prompts.py); B = vLLM provider (vllm.py)."""
    msg = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Respond with JSON matching this schema:\n{json.dumps(schema, indent=2)}"
    )
    if variant == "B":
        msg += "\n\nReturn ONLY the JSON object.\n\n"
    return msg


def build_messages(
    context: str,
    question: str,
    schema: dict[str, Any],
    variant: PromptVariant = "B",
    system_prompt: str = SOB_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Chat messages exactly as SOB sends them."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_user_message(context, question, schema, variant)},
    ]


# SOB vLLM decoding defaults (utils/config.py InferenceConfig).
SOB_TEMPERATURE = 0.0
SOB_MAX_TOKENS = 2048
SOB_MAX_MODEL_LEN = 8192
# §5.1b difficulty-tier item weights (default), multiplied by SOB's complexity weight in
# aggregation only.
TIER_WEIGHTS = {"L1": 1, "L2": 1, "L3": 2, "L4": 3, "L5": 4}

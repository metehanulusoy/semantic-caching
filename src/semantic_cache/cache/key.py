"""Cache key composition.

A cache **key** is the deterministic identity of an entry. Two requests with
the same key are byte-identical and should always hit. A cache **fingerprint**
is the semantic identity used for embedding lookup — two requests with the
same fingerprint differ only in surface form.

Spec calls for: `prompt embedding + system_prompt_hash + temperature + model + max_tokens`.

We split that into:
- `key`: sha256 over the full normalized payload. Used for exact-match hits.
- `fingerprint`: the bag of user-message text we embed for similarity. The
  system prompt + temperature + model are NOT in the fingerprint because we
  want similarity to operate at the user-question level; the rest is matched
  on the `system_prompt_hash` and model equality during lookup.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from ..models import ChatCompletionRequest, ChatMessage, Role


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@dataclass(slots=True, frozen=True)
class CacheKey:
    key: str
    fingerprint_text: str
    system_prompt_hash: str
    model: str
    temperature: float
    max_tokens: int | None


def fingerprint_messages(messages: list[ChatMessage]) -> str:
    """Text we embed. System messages are excluded — they're matched by hash."""
    user_assistant = [m for m in messages if m.role in (Role.USER, Role.ASSISTANT, Role.TOOL)]
    return "\n".join(_normalize_ws(m.content) for m in user_assistant)


def system_prompt_hash(messages: list[ChatMessage]) -> str:
    """SHA-256 of all system messages joined. Empty system → empty hash."""
    system = [m.content for m in messages if m.role is Role.SYSTEM]
    if not system:
        return "no-system"
    return _sha256("\n\n".join(_normalize_ws(s) for s in system))[:16]


def compose_key(req: ChatCompletionRequest) -> CacheKey:
    fp_text = fingerprint_messages(req.messages)
    sys_hash = system_prompt_hash(req.messages)
    parts = [
        f"model={req.model}",
        f"sys={sys_hash}",
        f"temp={req.temperature:.3f}",
        f"max={req.max_tokens or 'none'}",
        f"fp={_sha256(fp_text)[:16]}",
    ]
    key = "sem:" + _sha256("|".join(parts))[:32]
    return CacheKey(
        key=key,
        fingerprint_text=fp_text,
        system_prompt_hash=sys_hash,
        model=req.model,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
    )

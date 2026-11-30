"""
context.py — Smart context management for Hive chat conversations.

Features:
  - Optional exact model tokenization via tokenize_fn (falls back to len // 3)
  - Per-message chat template overhead accounting
  - Block-eviction truncation to preserve llama.cpp KV prefix cache across turns
  - Target response headroom to prevent 128-token response starvation in long chats
"""

from typing import Callable, Optional

from backend.config import (
    MIN_RESPONSE_TOKENS,
    PER_MESSAGE_TOKEN_OVERHEAD,
    SAFETY_BUFFER,
)


def estimate_tokens(
    text: str,
    tokenize_fn: Optional[Callable[[str], int]] = None,
) -> int:
    """Count tokens using tokenize_fn when available, else safe ~3 chars/token fallback."""
    if not text:
        return 1
    if tokenize_fn is not None:
        try:
            count = int(tokenize_fn(text))
            if count > 0:
                return count
        except Exception:
            pass
    return max(1, len(text) // 3)


def _message_cost(
    msg: dict,
    tokenize_fn: Optional[Callable[[str], int]] = None,
) -> int:
    return estimate_tokens(msg.get("content", ""), tokenize_fn) + PER_MESSAGE_TOKEN_OVERHEAD


def truncate_messages_to_fit(
    messages: list[dict],
    max_context_tokens: int,
    reserved_for_response: int,
    tokenize_fn: Optional[Callable[[str], int]] = None,
    evict_target_ratio: float = 0.75,
) -> list[dict]:
    """
    Truncate message history to fit within max_context_tokens - reserved_for_response.

    Uses block-eviction when the window overflows: instead of trimming down to 99.9%
    (which shifts the prompt prefix and busts the KV cache on every single turn),
    evicts a chunk down toward evict_target_ratio so subsequent turns enjoy KV prefix hits.
    """
    if not messages:
        return []

    available = max_context_tokens - reserved_for_response - SAFETY_BUFFER
    if available <= 0:
        return messages[-1:]

    msg_tokens = [(msg, _message_cost(msg, tokenize_fn)) for msg in messages]
    total = sum(t for _, t in msg_tokens)

    if total <= available:
        return messages

    result = []
    has_system = messages[0].get("role") == "system"
    if has_system:
        result.append(msg_tokens[0])
        msg_tokens = msg_tokens[1:]

    # Always keep the latest user message (and any trailing assistant messages)
    protected_tail = []
    for msg, tok in reversed(msg_tokens):
        protected_tail.insert(0, (msg, tok))
        if msg.get("role") == "user":
            break
    msg_tokens = msg_tokens[: len(msg_tokens) - len(protected_tail)]

    protected_cost = sum(t for _, t in result) + sum(t for _, t in protected_tail)
    remaining_budget = available - protected_cost
    if remaining_budget <= 0:
        return [msg for msg, _ in result] + [msg for msg, _ in protected_tail]

    # Target budget for middle history leaves ~25% breathing room for future turns
    target_total = int(available * evict_target_ratio)
    target_middle_budget = max(0, target_total - protected_cost)

    middle = []
    used_middle = 0
    for msg, tok in reversed(msg_tokens):
        # Always allow at least the most recent prior message if it fits remaining_budget
        budget_cap = remaining_budget if not middle else min(remaining_budget, target_middle_budget)
        if used_middle + tok <= budget_cap:
            middle.insert(0, (msg, tok))
            used_middle += tok
        else:
            break

    return [msg for msg, _ in result] + [msg for msg, _ in middle] + [msg for msg, _ in protected_tail]


def calculate_max_tokens(
    messages: list[dict],
    context_window: int,
    tokenize_fn: Optional[Callable[[str], int]] = None,
) -> int:
    """Dynamically calculate max_tokens from remaining context space."""
    history_tokens = sum(_message_cost(m, tokenize_fn) for m in messages)
    remaining = context_window - history_tokens - SAFETY_BUFFER

    if remaining <= MIN_RESPONSE_TOKENS:
        return MIN_RESPONSE_TOKENS

    history_fraction = history_tokens / context_window if context_window > 0 else 1.0
    if history_fraction < 0.15:
        ratio = 0.92
    elif history_fraction < 0.40:
        ratio = 0.85
    else:
        ratio = 0.75

    budget = int(remaining * ratio)
    return max(MIN_RESPONSE_TOKENS, budget)


def prepare_chat_context(
    messages: list[dict],
    context_window: int,
    tokenize_fn: Optional[Callable[[str], int]] = None,
) -> tuple[list[dict], int]:
    """
    Prepare truncated messages and balanced response max_tokens in one coherent pass.
    Reserves a sensible response headroom floor before truncating so long chats
    never collapse to MIN_RESPONSE_TOKENS (128).
    """
    desired_headroom = max(MIN_RESPONSE_TOKENS, min(2048, int(context_window * 0.25)))
    truncated = truncate_messages_to_fit(
        messages=messages,
        max_context_tokens=context_window,
        reserved_for_response=desired_headroom,
        tokenize_fn=tokenize_fn,
    )
    max_tokens = calculate_max_tokens(
        messages=truncated,
        context_window=context_window,
        tokenize_fn=tokenize_fn,
    )
    return truncated, max_tokens

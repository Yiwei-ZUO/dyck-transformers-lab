from __future__ import annotations

from .config import CLOSE_TO_OPEN, OPENERS, OPEN_TO_CLOSE


def is_dyck(text: str) -> bool:
    stack: list[str] = []
    for ch in text:
        if ch in OPENERS:
            stack.append(ch)
        elif not stack or stack[-1] != CLOSE_TO_OPEN[ch]:
            return False
        else:
            stack.pop()
    return not stack


def first_error_position(text: str) -> int:
    stack: list[tuple[str, int]] = []
    for i, ch in enumerate(text):
        if ch in OPENERS:
            stack.append((ch, i))
        elif not stack or OPEN_TO_CLOSE[stack[-1][0]] != ch:
            return i
        else:
            stack.pop()
    return stack[-1][1] if stack else -1

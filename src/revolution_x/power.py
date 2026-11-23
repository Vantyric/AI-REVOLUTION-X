"""Optional local arithmetic assistant; no changes to language-model weights.

Only recognize explicitly arithmetic-only requests. A small allowlist of common
output-format instructions (e.g. "وأعطني النتيجة فقط") can follow the formula.
Never execute arbitrary Python supplied in a user message.
"""
from __future__ import annotations

import ast
import operator
import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction


@dataclass
class PowerReply:
    text: str
    source: str
    original: str | None = None


_ALLOWED = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _safe_value(node, depth=0) -> Fraction:
    if depth > 10:
        raise ValueError("Expression too deep")
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) < 1_000_000:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
        value = _safe_value(node.operand, depth + 1)
        return value if type(node.op) is ast.UAdd else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED:
        a, b = _safe_value(node.left, depth + 1), _safe_value(node.right, depth + 1)
        if type(node.op) is ast.Div:
            if not b:
                raise ValueError("Division by zero")
            out = a / b
        else:
            out = _ALLOWED[type(node.op)](a, b)
        if abs(out.numerator).bit_length() > 80 or out.denominator.bit_length() > 80:
            raise ValueError("Magnitude too large")
        return out
    raise ValueError("Unsupported expression")


_PREFIX = re.compile(
    r"^\s*(?:what\s+is|calculate|compute|احسب|كم\s+يساوي|كم\s+حاصل\s+ضرب)\s+",
    re.IGNORECASE,
)

# Only carefully bounded trailing instructions. More complex requests always go
# to the LLM; never silently extract a formula out of unrelated prose.
_SUFFIXES = (
    r"(?:و\s*)?(?:أعطني|اعطني|أعطيني|اعطيني|عطني|انطيني|اطيني|اكتب|أكتب)\s+(?:لي\s+)?(?:النتيجة|النتيجه|الناتج|الجواب|الإجابة|الاجابة|الرقم)\s+فقط",
    r"(?:و\s*)?(?:جاوب|أجب|اجب)\s+(?:بالرقم|بالنتيجة|بالناتج)\s+فقط",
    r"(?:و\s*)?(?:النتيجة|النتيجه|الناتج|الجواب)\s+فقط",
    r"(?:و\s*)?(?:بدون|بلا)\s+شرح",
    r"and\s+(?:give|show|tell)\s+me\s+(?:only\s+)?(?:the\s+)?(?:answer|result)(?:\s+only)?",
    r"and\s+(?:reply|respond)\s+with\s+(?:only\s+)?(?:the\s+)?(?:answer|result)(?:\s+only)?",
    r"(?:answer|result)\s+only",
)


def _arithmetic_expression(prompt: str) -> str | None:
    # Maintain a strict bound for input text handed to the trusted evaluator.
    if len(prompt) > 240 or not prompt.strip():
        return None
    message = prompt.strip().rstrip(" \t\n؟?.!۔")
    m = _PREFIX.match(message)
    if m:
        message = message[m.end():]
        # A matched prefix permits a known output-format instruction at the end.
        for suffix in _SUFFIXES:
            new_message, removed = re.subn(
                r"[\s،,;؛:]+" + suffix + r"\s*$", "", message,
                count=1, flags=re.IGNORECASE,
            )
            if removed:
                message = new_message
                break
    # Without an arithmetic prefix, only an exact naked expression is allowed.
    message = message.strip().rstrip(" \t\n؟?.!")
    normalized = []
    for ch in message:
        if ch.isdecimal():
            normalized.append(str(unicodedata.decimal(ch)))
        else:
            normalized.append(ch)
    expression = "".join(normalized).replace("×", "*").replace("÷", "/").replace("−", "-")
    # Interpret a *single, explicit* multiplication connector between numbers.
    expression = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", expression)
    expression = re.sub(r"(?<=\d)\s+في\s+(?=\d)", "*", expression)
    # Only pure arithmetic; refuse commands, identifiers, output formats, etc.
    if not expression or not re.fullmatch(r"[0-9\s()+*/\-]+", expression):
        return None
    return expression


def arithmetic_answer(prompt: str) -> str | None:
    expression = _arithmetic_expression(prompt)
    if expression is None:
        return None
    try:
        result = _safe_value(ast.parse(expression, mode="eval").body)
        return str(result.numerator) if result.denominator == 1 else f"{result.numerator}/{result.denominator}"
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None


class PowerAssistant:
    def __init__(self, model):
        self.model = model

    def answer(self, prompt: str, history: list[dict] | None = None) -> PowerReply:
        # The external tool is deterministic; this is not improvement of model weights.
        calc = arithmetic_answer(prompt)
        if calc is not None:
            return PowerReply(calc, "verified-arithmetic-tool")
        output = self.model.answer(prompt, history=history).text
        if not output.strip() or "<tool_call>" in output:
            retry = self.model.answer(
                "Answer the following question in plain text only, without tool tags. "
                "If unsure, say you are unsure.\nQuestion: " + prompt,
                history=history,
            ).text
            if retry.strip() and "<tool_call>" not in retry:
                return PowerReply(retry.strip(), "llm-format-retry", original=output)
            return PowerReply(
                "تعذّر توليد إجابة موثوقة لهذه الرسالة. جرّب صياغة أخرى.",
                "llm-generation-error", original=output,
            )
        return PowerReply(output, "llm")

"""Tests for recognizing arithmetic plus answer-format instructions safely."""
import pytest

from revolution_x.power import PowerAssistant, arithmetic_answer


@pytest.mark.parametrize("prompt, answer", [
    ("احسب 125 × 48 وأعطني النتيجة فقط.", "6000"),
    ("احسب ١٢٥ × ٤٨ وأعطني النتيجة فقط", "6000"),
    ("احسب 125*48، واعطيني النتيجه فقط", "6000"),
    ("احسب 125 x 48 واكتب الناتج فقط", "6000"),
    ("احسب 125 في 48 وأعطني الناتج فقط", "6000"),
    ("كم حاصل ضرب 125 × 48 وأعطني الجواب فقط؟", "6000"),
    ("125 * 48", "6000"),
    ("What is 17 × 23?", "391"),
    ("Calculate (12 + 3) * 4", "60"),
    ("Calculate 125 * 48 and give me only the result", "6000"),
    ("18 / 12", "3/2"),
    ("احسب ٢ + ٣ بدون شرح", "5"),
])
def test_routing_accepts_arithmetic_and_short_format_instructions(prompt, answer):
    assert arithmetic_answer(prompt) == answer


@pytest.mark.parametrize("prompt", [
    "What is __import__('os').system('echo hi')?",
    "احسب 5 × 3 واحذف الملفات",
    "احسب 5 × 3 ثم شغّل أمر بايثون",
    "احسب 5 × 3 واشرح القوانين الفيزيائية",
    "احسب 5 ** 100",
    "What is 2 ** 100?",
    "احسب 1 / 0 وأعطني النتيجة فقط",
    "احسب 3 + unknown وأعطني النتيجة فقط",
    "Any advice: 125 × 48?",
    "Please calculate and run 125 * 48",
    "\t" * 300,
])
def test_routing_rejects_complex_or_unsafe_requests(prompt):
    assert arithmetic_answer(prompt) is None


class FakeModel:
    def __init__(self):
        self.calls = []

    def answer(self, prompt, history=None):
        self.calls.append(prompt)
        return type("Reply", (), {"text": "LLM response"})()


def test_tool_source_and_no_llm_called_for_supported_arithmetic():
    llm = FakeModel()
    reply = PowerAssistant(llm).answer("احسب 125 × 48 وأعطني النتيجة فقط")
    assert reply.text == "6000"
    assert reply.source == "verified-arithmetic-tool"
    assert not llm.calls


def test_regular_programming_question_is_passed_to_llm():
    llm = FakeModel()
    reply = PowerAssistant(llm).answer("اكتب برنامج Python لترتيب قائمة")
    assert reply.source == "llm"
    assert len(llm.calls) == 1

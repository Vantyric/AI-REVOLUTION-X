"""Local UI contracts, no Metal, no training or user data."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import omega_web as web


def test_scope_and_history():
    blank = {"mode": "base", "text": "  مرحباً  "}
    req = web.validate(blank)
    assert req["text"] == "مرحباً" and req["history"] == []
    previous = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    assert web.validate({**blank, "history": previous})["history"] == previous
    with pytest.raises(web.RequestProblem):
        web.validate(dict(blank, history=previous * 3))
    with pytest.raises(web.RequestProblem):
        web.validate(dict(blank, text="x"*6001))


def test_ordinary_chat_never_invokes_training():
    req = web.validate(dict(mode="hybrid", text="طور نفسك في الرياضيات"))
    assert req["action"] == "chat"
    req.update(action="learn")
    with pytest.raises(web.RequestProblem):
        web.validate(req)
    req.update(text="addition-0-31", confirm=True)
    assert web.validate(req)["action"] == "learn"


def test_skip_second_learning_request():
    class Used:
        used = True
    with pytest.raises(web.RequestProblem):
        web.tool("learn","addition-0-31",Used())


def test_actual_integer_methods():
    assert "352" in web.tool("paths", "(75+13) * 4", None)["text"]
    assert "444" in web.tool("paths", "٣٧ × ١٢", None)["text"]
    assert web.tool("parallel", "\n".join(f"{i}+1" for i in range(10)), None)["text"].endswith("9+1 = 10")
    with pytest.raises(web.RequestProblem):
        web.tool("parallel","3+1",None)
    assert "المطابقة 2" in web.tool("read","6 * 7 | ١٢ ٤٢ ٤٢",None)["text"]


def test_repetition_limit():
    assert web.repetitive([123]*10)
    assert web.repetitive([123,124,125]*7)
    assert not web.repetitive([123,124,125]*2)
    assert not web.repetitive(list(range(130)))

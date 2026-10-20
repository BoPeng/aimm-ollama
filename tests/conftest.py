"""Fixtures for all tests: no Ollama settings from the environment, and a fake openai client.

aimm keeps nothing global: answers are cached only in a store the test gives. A test marked
``live`` talks to a real Ollama server instead (see test_live.py).
"""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import openai
import pytest

# aimm reads where it keeps its files when it is imported: never the user's
os.environ["AIMM_HOME"] = tempfile.mkdtemp(prefix="aimm-ollama-tests-")

KEY = "olk-test-" + "a1" * 24
ENVIRONMENT = ("OLLAMA_HOST", "OLLAMA_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "live: talks to a real Ollama server")


def completion(text: str = "Rating 4: Good match.", **usage: int) -> Any:
    """What ``chat.completions.create`` returns."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(role="assistant", content=text))],
        usage=SimpleNamespace(**usage) if usage else None,
    )


class FakeOpenAI:
    """``openai.OpenAI``: records how it was made and each request; answers from a list.

    An answer is a completion or an exception to raise; then ``reply(request)``.
    """

    reply: Callable[[Dict[str, Any]], Any] = staticmethod(lambda request: completion())

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.requests: List[Dict[str, Any]] = []
        self.answers: List[Any] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        answer = self.answers.pop(0) if self.answers else type(self).reply(kwargs)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """Tests set the Ollama settings they use themselves, and never see the user's aimm."""
    for name in ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AIMM_HOME", str(tmp_path / "aimm"))


@pytest.fixture(autouse=True)
def clients(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> List[FakeOpenAI]:
    """The clients the backends make, in order; none reaches the network (unless live)."""
    made: List[FakeOpenAI] = []
    if request.node.get_closest_marker("live"):
        return made

    class Client(FakeOpenAI):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            made.append(self)

    monkeypatch.setattr(openai, "OpenAI", Client)
    return made


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """A photo download a test did not fake fails (unless live)."""
    if request.node.get_closest_marker("live"):
        return
    import requests  # type: ignore

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(requests, "get", refuse)

"""What Ollama adds to the configure chat: its tools (the server faked) and its playbook."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest
import requests  # type: ignore

from aimm_ollama import OllamaBackend
from aimm_ollama.configure import list_models, show_model
from tests.conftest import KEY

TAGS = {
    "models": [
        {
            "name": "gemma3:latest",
            "model": "gemma3:latest",
            "modified_at": "2026-09-01T10:00:00.1-05:00",
            "size": 3338801804,
            "details": {"family": "gemma3", "parameter_size": "4.3B"},
            "capabilities": ["completion", "vision"],
        },
        {
            "name": "qwen3-coder:30b",
            "modified_at": "2026-02-01T16:18:10-06:00",
            "size": 18556700707,
            "details": {"family": "qwen3moe", "parameter_size": "30.5B"},
            "capabilities": ["completion", "tools"],
        },
        # an older server says nothing of capabilities
        {"name": "llava:7b", "size": 4733363377, "details": {}},
    ]
}

SHOW = {
    "gemma3": {
        "details": {"family": "gemma3", "parameter_size": "4.3B", "quantization_level": "Q4_K_M"},
        "model_info": {"gemma3.context_length": 131072},
        "capabilities": ["completion", "vision"],
    },
    "qwen3-coder:30b": {"details": {}, "model_info": {}, "capabilities": ["completion"]},
}


class Response:
    def __init__(self, status: int, body: Any) -> None:
        self.status_code = status
        self.ok = status < 400
        self.body = body
        self.text = str(body)

    def json(self) -> Any:
        return self.body


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> List[Dict[str, Any]]:
    """A fake Ollama server: the requests it is sent."""
    sent: List[Dict[str, Any]] = []

    def request(method: str, url: str, **kwargs: Any) -> Response:
        sent.append({"method": method, "url": url, **kwargs})
        if url.endswith("/api/tags"):
            return Response(200, TAGS)
        model = kwargs["json"]["model"]
        if model in SHOW:
            return Response(200, SHOW[model])
        return Response(404, {"error": f"model '{model}' not found"})

    monkeypatch.setattr(requests, "request", request)
    return sent


def test_the_tools_are_offered() -> None:
    tools = {t["name"]: t for t in OllamaBackend.configure_tools("ollama")}
    assert set(tools) == {"list_models", "show_model"}
    assert tools["list_models"]["run"] is list_models and not tools["list_models"].get("confirm")
    assert set(tools["show_model"]["args"]) == {"model"}


def test_list_models(server: List[Dict[str, Any]]) -> None:
    result = list_models({})
    assert result["server"] == "http://127.0.0.1:11434"
    assert server[0]["url"] == "http://127.0.0.1:11434/api/tags"
    assert server[0]["headers"] == {} and server[0]["timeout"] == 15
    gemma, qwen, llava = result["models"]
    assert gemma == {
        "name": "gemma3:latest",
        "size_gb": 3.3,
        "modified": "2026-09-01",
        "parameters": "4.3B",
        "family": "gemma3",
        "vision": True,
    }
    assert qwen["vision"] is False and "vision" not in llava
    assert [m["name"] for m in list_models({}, match="QWEN")["models"]] == ["qwen3-coder:30b"]
    assert "ollama pull gemma3" in list_models({}, match="mistral")["hint"]


@pytest.mark.parametrize(
    ("section", "env", "url"),
    [
        ({"base_url": "http://nas:11434/v1"}, None, "http://nas:11434/api/tags"),
        ({"base_url": "nas"}, "gpu", "http://nas:11434/api/tags"),
        ({"base_url": " "}, "gpu:11500", "http://gpu:11500/api/tags"),
        ({}, "https://proxy.example.com/ollama", "https://proxy.example.com:443/ollama/api/tags"),
    ],
)
def test_the_server_of_the_section(
    monkeypatch: pytest.MonkeyPatch,
    server: List[Dict[str, Any]],
    section: Dict[str, Any],
    env: str | None,
    url: str,
) -> None:
    if env:
        monkeypatch.setenv("OLLAMA_HOST", env)
    list_models(section)
    assert server[0]["url"] == url


def test_a_key_only_if_there_is_one(
    monkeypatch: pytest.MonkeyPatch, server: List[Dict[str, Any]]
) -> None:
    list_models({"api_key": KEY})
    monkeypatch.setenv("OLLAMA_API_KEY", "other")
    list_models({})
    assert [s["headers"] for s in server] == [
        {"Authorization": f"Bearer {KEY}"},
        {"Authorization": "Bearer other"},
    ]


def test_show_model(server: List[Dict[str, Any]]) -> None:
    result = show_model({"model": "gemma3"})
    assert server[0]["method"] == "POST" and server[0]["json"] == {"model": "gemma3"}
    assert result == {
        "model": "gemma3",
        "vision": True,
        "capabilities": ["completion", "vision"],
        "parameters": "4.3B",
        "family": "gemma3",
        "quantization": "Q4_K_M",
        "context_length": 131072,
    }
    # a model the AI names wins over the section's
    other = show_model({"model": "gemma3"}, model="qwen3-coder:30b")
    assert other["vision"] is False and "use_images = false" in other["hint"]


def test_show_model_errors(server: List[Dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="Name the model"):
        show_model({})
    with pytest.raises(RuntimeError, match='no model mistral: pull it with "ollama pull mistral"'):
        show_model({}, model="mistral")


def test_a_server_that_does_not_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(method: str, url: str, **kwargs: Any) -> None:
        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr(requests, "request", refuse)
    with pytest.raises(RuntimeError, match=r"No Ollama server answers at http://127.0.0.1:11434"):
        list_models({})


def test_an_error_of_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(requests, "request", lambda *a, **k: Response(500, "boom"))
    with pytest.raises(RuntimeError, match="returned 500: boom"):
        list_models({})


def test_the_playbook() -> None:
    text = OllamaBackend.playbook("ai")
    for words in ("ollama pull gemma3", "ollama.list_models", "ollama.show_model", "OLLAMA_HOST"):
        assert words in text
    assert "use_images = false" in text and "host.docker.internal" in text
    assert OllamaBackend.playbook("item") == ""


# ------------------------------------------------------------- through aimm-configure


async def test_the_tools_through_aimm_configure(
    tmp_path: Path, server: List[Dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    configure = pytest.importorskip("aimm_configure")
    monkeypatch.setenv("NAS_OLLAMA", "http://nas:11434")
    path = tmp_path / "config.toml"
    path.write_text(
        '[ai.home]\nprovider = "ollama"\nmodel = "gemma3"\nbase_url = "${NAS_OLLAMA}"\n'
    )
    tools = configure.ConfigTools(path)
    assert {"ollama.list_models", "ollama.show_model"} <= set(tools.plugin_tools)
    listed = await tools.call("ollama.list_models", {"match": "gemma"})
    assert listed["tool"] == "ollama.list_models"
    assert [m["name"] for m in listed["models"]] == ["gemma3:latest"]
    assert server[0]["url"] == "http://nas:11434/api/tags"
    shown = await tools.call("ollama.show_model", {})
    assert shown["model"] == "gemma3" and shown["vision"] is True
    missing = await tools.call("ollama.show_model", {"model": "mistral"})
    assert "ollama pull mistral" in missing["error"]
    guide = tools.guide("ai")
    assert "ollama.show_model" in guide["tools"] and "ollama pull gemma3" in guide["playbook"]

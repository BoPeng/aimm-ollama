"""Ollama: [ai.*] sections, where requests go, and requests (faked)."""

from __future__ import annotations

import base64
import subprocess
import sys
from typing import Any, List

import httpx2
import openai
import pytest
from aimm_core import ai as core_ai
from aimm_core.ai import (
    EVALUATE_SYSTEM,
    IMAGE_NOTE,
    SUMMARY_SYSTEM,
    SUMMARY_TIMEOUT,
    ListingImage,
    ai_backend_class,
    ai_section,
    retry_after,
    supported_ai_backends,
)
from aimm_core.marketplaces.base import ItemConfig, MarketplaceConfig
from aimm_core.testing import demo_listing

from aimm_ollama import OllamaBackend, OllamaConfig, RequestError
from aimm_ollama.ai import DEFAULT_TIMEOUT, ollama_host, openai_url
from tests.conftest import KEY, FakeOpenAI, completion

URL = "http://127.0.0.1:11434/v1/chat/completions"
LOCAL = "http://127.0.0.1:11434/v1"
PHOTO = ListingImage("image/jpeg", base64.b64encode(b"jpeg").decode())


def backend(name: str = "ollama", **values: Any) -> core_ai.AIBackend:
    values.setdefault("model", "gemma3")
    config = ai_section(name, values)
    return ai_backend_class(config)(config)


def status_error(cls: Any, status: int, message: str, **headers: str) -> Exception:
    """An error of the openai package for a response with ``status``."""
    response = httpx2.Response(
        status, headers=headers, request=httpx2.Request("POST", URL), json={"error": message}
    )
    return cls(f"Error code: {status} - {message}", response=response, body=None)


# ------------------------------------------------------------------------------ sections


def test_the_provider_is_registered() -> None:
    assert supported_ai_backends["ollama"] is OllamaBackend


def test_a_section_needs_no_key(clients: List[FakeOpenAI]) -> None:
    config = ai_section("ollama", {"model": "gemma3"})
    assert isinstance(config, OllamaConfig)
    assert (config.provider, config.api_key) == ("ollama", None)
    ai = ai_backend_class(config)(config)
    assert type(ai) is OllamaBackend and ai.model == "gemma3"
    ai.connect()
    (client,) = clients
    assert client.kwargs["base_url"] == LOCAL
    # the openai package requires a key: Ollama ignores it
    assert client.kwargs["api_key"] == "ollama"
    # every request goes through aimm's retries
    assert client.kwargs["max_retries"] == 0
    # one client, until a failed request drops it
    ai.connect()
    assert len(clients) == 1


def test_a_key_in_the_environment_of_openai_is_never_sent(
    monkeypatch: pytest.MonkeyPatch, clients: List[FakeOpenAI]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    backend().connect()
    assert clients[0].kwargs["api_key"] == "ollama"
    assert clients[0].kwargs["base_url"] == LOCAL


def test_a_server_behind_a_proxy_may_take_a_key(
    monkeypatch: pytest.MonkeyPatch, clients: List[FakeOpenAI]
) -> None:
    backend(api_key=" own ").connect()
    assert clients[0].kwargs["api_key"] == "own"
    # as Ollama's own clients, the key may be OLLAMA_API_KEY
    monkeypatch.setenv("OLLAMA_API_KEY", KEY)
    backend().connect()
    assert clients[1].kwargs["api_key"] == KEY


@pytest.mark.parametrize("model", [None, "", "  "])
def test_a_model_is_required(model: str | None) -> None:
    with pytest.raises(ValueError, match=r"requires a model.*ollama pull gemma3"):
        ai_section("ollama", {} if model is None else {"model": model})
    # unless the section is disabled
    assert ai_section("ollama", {"enabled": False}).model is None
    with pytest.raises(ValueError, match="model must be a string"):
        ai_section("ollama", {"model": 3})


def test_provider_selects_ollama(clients: List[FakeOpenAI]) -> None:
    config = ai_section("home", {"provider": "Ollama", "model": "llava"})
    assert config.provider == "ollama" and ai_backend_class(config) is OllamaBackend


def test_options_of_other_providers_are_not_options_of_ollama() -> None:
    with pytest.raises(ValueError, match="no option image_detail"):
        ai_section("ollama", {"model": "gemma3", "image_detail": "low"})


# ------------------------------------------------------------------- where requests go


@pytest.mark.parametrize(
    ("host", "url"),
    [
        (None, "http://127.0.0.1:11434"),
        ("", "http://127.0.0.1:11434"),
        ("0.0.0.0", "http://0.0.0.0:11434"),
        ("gpu", "http://gpu:11434"),
        ("gpu:8080", "http://gpu:8080"),
        ("http://gpu", "http://gpu:80"),
        ("https://ollama.example.com", "https://ollama.example.com:443"),
        ("https://ollama.example.com:8443/ollama/", "https://ollama.example.com:8443/ollama"),
        ("[::1]", "http://[::1]:11434"),
        ("http://[::1]:11500", "http://[::1]:11500"),
        (" 192.168.1.20 ", "http://192.168.1.20:11434"),
    ],
)
def test_ollama_host_is_read_as_by_ollamas_clients(host: str | None, url: str) -> None:
    assert ollama_host(host) == url


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("http://gpu:11434", "http://gpu:11434/v1"),
        ("http://gpu:11434/", "http://gpu:11434/v1"),
        ("http://gpu:11434/v1", "http://gpu:11434/v1"),
        ("http://gpu:11434/v1/", "http://gpu:11434/v1"),
        ("https://proxy/ollama", "https://proxy/ollama/v1"),
    ],
)
def test_the_openai_compatible_api(host: str, url: str) -> None:
    assert openai_url(host) == url


def test_ollama_host_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, clients: List[FakeOpenAI]
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "gpu.local:11500")
    backend().connect()
    assert clients[0].kwargs["base_url"] == "http://gpu.local:11500/v1"
    # the section's base_url wins, with or without /v1
    backend(base_url="http://nas:11434").connect()
    backend(base_url=" http://nas:11434/v1 ").connect()
    assert [c.kwargs["base_url"] for c in clients[1:]] == ["http://nas:11434/v1"] * 2


def test_base_url_is_checked() -> None:
    with pytest.raises(ValueError, match="address of an Ollama server"):
        ai_section("ollama", {"model": "gemma3", "base_url": " "})


# ------------------------------------------------------------------------------- hooks


def test_hooks() -> None:
    assert OllamaBackend.starter_config() == (
        "[ai.ollama]\n"
        '# a model you have pulled, e.g. with "ollama pull gemma3"\n'
        'model = "gemma3"\n'
        "# the Ollama server, if not this computer's (or set OLLAMA_HOST)\n"
        '# base_url = "http://localhost:11434"\n'
    )
    assert OllamaBackend.starter_config("home").startswith("[ai.home]\n")
    hints = OllamaBackend.option_help()
    assert "required" in hints["model"] and "ollama pull" in hints["model"]
    assert "OLLAMA_HOST" in hints["base_url"]
    assert hints["api_key"].startswith("Not needed")
    assert OllamaBackend.display_name == "Ollama"
    assert "no account" in OllamaBackend.type_description


def test_the_starter_config_is_a_valid_section() -> None:
    tomllib = pytest.importorskip("tomllib")
    values = tomllib.loads(OllamaBackend.starter_config())["ai"]["ollama"]
    assert ai_section("ollama", values).model == "gemma3"


def test_importing_the_plugin_does_not_load_openai() -> None:
    code = (
        "import sys, aimm_ollama\n"
        "from aimm_core.ai import supported_ai_backends\n"
        "assert 'ollama' in supported_ai_backends\n"
        "print('openai' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# ------------------------------------------------------------------------------ requests


def test_a_request(clients: List[FakeOpenAI]) -> None:
    ai = backend()
    ai.connect()
    assert ai.complete("system", "prompt", timeout=30) == "Rating 4: Good match."
    (request,) = clients[0].requests
    assert request == {
        "model": "gemma3",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "prompt"},
        ],
        "stream": False,
        "timeout": 30,
    }
    ai.complete("system", "prompt")
    assert clients[0].requests[1]["timeout"] == DEFAULT_TIMEOUT == 300


def test_a_request_with_the_photo(clients: List[FakeOpenAI]) -> None:
    ai = backend()
    ai.connect()
    ai.complete("system", "prompt", PHOTO)
    content = clients[0].requests[0]["messages"][1]["content"]
    assert content == [
        {"type": "text", "text": "prompt"},
        {"type": "image_url", "image_url": {"url": PHOTO.data_url}},
    ]


def test_use_images_a_number_sends_that_many_photos(
    clients: List[FakeOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_ai, "fetch_listing_image", lambda url, max_side: PHOTO)
    ai = backend(use_images=2)
    listing = demo_listing("1", "Trek", image="https://demo.example/1.jpg")
    listing.images = [f"https://demo.example/{i}.jpg" for i in (1, 2, 3)]
    ai.evaluate(listing, ITEM, MARKET)
    content = clients[0].requests[0]["messages"][1]["content"]
    assert [part["type"] for part in content] == ["text", "image_url", "image_url"]


def test_token_usage_is_reported(clients: List[FakeOpenAI]) -> None:
    ai = backend()
    ai.connect()
    clients[0].answers = [completion(prompt_tokens=120, completion_tokens=30)]
    ai.complete("system", "prompt")
    assert ai.last_usage == (120, 30)


def test_an_answer_without_choices(clients: List[FakeOpenAI]) -> None:
    ai = backend()
    ai.connect()
    clients[0].answers = [completion()]
    clients[0].answers[0].choices = []
    with pytest.raises(RuntimeError, match="returned no answer"):
        ai.complete("system", "prompt")


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (
            status_error(openai.NotFoundError, 404, 'model "gemma3" not found, try pulling it'),
            (
                'Ollama returned 404: Error code: 404 - model "gemma3" not found, try pulling '
                'it. Is the model pulled? Run "ollama pull gemma3", "ollama list" shows the '
                "models you have."
            ),
        ),
        (
            openai.APIConnectionError(request=httpx2.Request("POST", URL)),
            (
                "Ollama failed (APIConnectionError): Connection error. Is Ollama running at "
                'http://127.0.0.1:11434? Start it with "ollama serve".'
            ),
        ),
        (
            status_error(openai.AuthenticationError, 401, f"bad key {KEY}"),
            "Ollama returned 401: Error code: 401 - bad key <redacted>",
        ),
        (ValueError(f"bad {KEY}"), "Ollama failed (ValueError): bad <redacted>"),
    ],
)
def test_errors_help_and_never_show_the_key(
    clients: List[FakeOpenAI], error: Exception, detail: str
) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [error]
    with pytest.raises(RequestError) as raised:
        ai.complete("system", "prompt")
    assert str(raised.value) == detail and KEY not in str(raised.value)
    # nor does the error it replaces show in a traceback
    assert raised.value.__cause__ is None and raised.value.__suppress_context__


def test_a_rate_limited_request_says_how_long_to_wait(clients: List[FakeOpenAI]) -> None:
    ai = backend()
    ai.connect()
    clients[0].answers = [
        status_error(openai.RateLimitError, 429, "busy", **{"retry-after": "12"})
    ]
    with pytest.raises(RequestError) as raised:
        ai.complete("system", "prompt")
    assert raised.value.status_code == 429 and retry_after(raised.value) == 12


# ----------------------------------------------------------- through aimm's AI layer


ITEM = ItemConfig(name="bike", search_phrases=["road bike"])
MARKET = MarketplaceConfig(name="home")


def test_evaluate(clients: List[FakeOpenAI]) -> None:
    ai = backend("home", provider="ollama", model="llava")
    res = ai.evaluate(demo_listing("1", "Trek road bike"), ITEM, MARKET)
    assert (res.score, res.comment, res.name) == (4, "Good match.", "home")
    (request,) = clients[0].requests
    assert request["model"] == "llava"
    assert request["messages"][0] == {"role": "system", "content": EVALUATE_SYSTEM}
    assert "Trek road bike" in request["messages"][1]["content"]


def test_evaluate_sends_the_photo(
    clients: List[FakeOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_ai, "fetch_listing_image", lambda url, max_side: PHOTO)
    ai = backend()
    ai.evaluate(demo_listing("1", "Trek", image="https://demo.example/1.jpg"), ITEM, MARKET)
    text, photo = clients[0].requests[0]["messages"][1]["content"]
    assert IMAGE_NOTE in text["text"]
    assert photo["image_url"] == {"url": PHOTO.data_url}


def test_a_model_that_cannot_read_the_photo_rates_without_it(
    clients: List[FakeOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_ai, "fetch_listing_image", lambda url, max_side: PHOTO)
    monkeypatch.setattr(core_ai.time, "sleep", lambda seconds: None)
    ai = backend(model="llama3.2")
    ai.connect()
    clients[0].answers = [
        status_error(openai.BadRequestError, 400, "model does not support images")
    ]
    res = ai.evaluate(demo_listing("1", "Trek", image="https://demo.example/1.jpg"), ITEM, MARKET)
    assert res.score == 4
    last = [r for c in clients for r in c.requests][-1]
    assert isinstance(last["messages"][1]["content"], str)


def test_evaluate_retries_after_a_failed_request(
    clients: List[FakeOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: List[float] = []
    monkeypatch.setattr(core_ai.time, "sleep", sleeps.append)
    ai = backend()
    ai.connect()
    clients[0].answers = [status_error(openai.RateLimitError, 429, "busy", **{"retry-after": "3"})]
    res = ai.evaluate(demo_listing("1", "Trek"), ITEM, MARKET)
    assert res.score == 4 and sleeps == [3]
    # a failed request makes a new client
    assert len(clients) == 2


def test_summarize(clients: List[FakeOpenAI]) -> None:
    ai = backend()
    ai.connect()
    clients[0].answers = [completion("  The Trek looks good.  ")]
    assert ai.summarize("Summarize the day") == "The Trek looks good."
    request = clients[0].requests[0]
    assert request["messages"][0] == {"role": "system", "content": SUMMARY_SYSTEM}
    assert request["timeout"] == SUMMARY_TIMEOUT

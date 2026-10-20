"""Ollama through aimm's engine: a tenant's listings rated by it (faked) and notified."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest
from ai_marketplace_monitor.engine import Engine, EngineOptions, MemorySource
from ai_marketplace_monitor.evaluations import NOTIFIED, REJECTED, iter_evaluations
from ai_marketplace_monitor.testing import (
    DemoChannel,
    DemoMarketplace,
    MemoryStore,
    demo_listing,
    install_demo_providers,
)

from aimm_ollama import OllamaBackend
from tests.conftest import FakeOpenAI, completion

FAST: Dict[str, Any] = {
    "poll_interval": 0,
    "notify_settle": 0.005,
    "retry_delay": 0.005,
    "idle_wait": 0.02,
}


def rate(request: Dict[str, Any]) -> Any:
    """The Trek is a great match, anything else a poor one."""
    prompt = request["messages"][1]["content"]
    return completion("Rating 5: Yes." if "Trek" in prompt else "Rating 2: No.")


@pytest.mark.parametrize(
    ("section", "host", "model", "base_url"),
    [
        ({"ollama": {"model": "gemma3"}}, None, "gemma3", "http://127.0.0.1:11434/v1"),
        ({"ollama": {"model": "gemma3"}}, "gpu:11500", "gemma3", "http://gpu:11500/v1"),
        (
            {"home": {"provider": "ollama", "model": "llava", "base_url": "http://nas:11434"}},
            "gpu:11500",
            "llava",
            "http://nas:11434/v1",
        ),
    ],
)
async def test_a_tenant_is_rated_through_ollama(
    monkeypatch: pytest.MonkeyPatch,
    clients: List[FakeOpenAI],
    section: Dict[str, Any],
    host: str | None,
    model: str,
    base_url: str,
) -> None:
    install_demo_providers(monkeypatch)
    monkeypatch.setattr(FakeOpenAI, "reply", staticmethod(rate))
    if host:
        monkeypatch.setenv("OLLAMA_HOST", host)
    source = MemorySource(
        {
            "marketplace": {"demo": {"search_city": "houston"}},
            "ai": section,
            "notification": {"phone": {"type": "demo", "demo_token": "t"}},
        }
    )
    source.set(
        "alice", {"item": {"bike": {"search_phrases": "bike"}}, "user": {"demo_chat": "alice"}}
    )
    engine = Engine(source, EngineOptions(**FAST), store=MemoryStore())
    engine.open()
    assert engine.errors == {}
    for marketplace in engine.instances(DemoMarketplace):
        found = [demo_listing("1", "Trek road bike"), demo_listing("2", "Rusty bike")]
        marketplace.results = {"bike": found}
        for listing in found:
            marketplace.details[listing.id] = demo_listing(
                listing.id, listing.title, description="Good."
            )
    await engine.start()
    await engine.drain()

    [ai] = engine.instances(OllamaBackend)
    assert ai.config.name == next(iter(section))
    requests_made = [r for client in clients for r in client.requests]
    assert len(requests_made) == 2 and {r["model"] for r in requests_made} == {model}
    assert {client.kwargs["base_url"] for client in clients} == {base_url}
    assert {client.kwargs["api_key"] for client in clients} == {"ollama"}
    records = {r.id: r.stage for r in iter_evaluations(engine.tenants["alice"].store)}
    assert records == {"1": NOTIFIED, "2": REJECTED}
    assert DemoChannel.sent_to == [("alice", "Found 1 new bike from demo")]
    await engine.stop()


async def test_a_section_without_a_model_is_an_error_of_the_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_demo_providers(monkeypatch)
    source = MemorySource({"marketplace": {"demo": {}}, "ai": {"ollama": {}}})
    source.set(
        "alice", {"item": {"bike": {"search_phrases": "bike"}}, "user": {"demo_chat": "alice"}}
    )
    engine = Engine(source, EngineOptions(**FAST), store=MemoryStore())
    engine.open()
    assert "ollama pull gemma3" in engine.errors["alice"][1]

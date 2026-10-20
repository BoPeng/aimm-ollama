"""One rating by a real Ollama server, when asked for.

Set AIMM_OLLAMA_LIVE_MODEL to a model you have pulled (and OLLAMA_HOST if the server is not
this computer's); the test is skipped otherwise, or when no server answers.
"""

from __future__ import annotations

import os

import pytest
import requests  # type: ignore
from ai_marketplace_monitor.ai import ai_backend_class, ai_section
from ai_marketplace_monitor.marketplaces.base import ItemConfig, MarketplaceConfig
from ai_marketplace_monitor.testing import demo_listing

from aimm_ollama.ai import ollama_host

# read before the fixtures clear the environment
MODEL = os.environ.get("AIMM_OLLAMA_LIVE_MODEL")
HOST = ollama_host(os.environ.get("OLLAMA_HOST"))


def server_answers() -> bool:
    try:
        return requests.get(f"{HOST}/api/version", timeout=3).ok
    except Exception:
        return False


@pytest.mark.live
@pytest.mark.skipif(not MODEL, reason="set AIMM_OLLAMA_LIVE_MODEL to rate with a real Ollama")
def test_a_live_rating() -> None:
    if not server_answers():
        pytest.skip(f"no Ollama server at {HOST}")
    config = ai_section("ollama", {"model": MODEL, "base_url": HOST, "timeout": 600})
    ai = ai_backend_class(config)(config)
    listing = demo_listing(
        "1", "Trek Domane AL 2 road bike, 56cm", price="$450", description="Barely ridden."
    )
    res = ai.evaluate(
        listing,
        ItemConfig(name="bike", search_phrases=["road bike"], description="A road bike, 54-58cm"),
        MarketplaceConfig(name="home"),
    )
    assert 1 <= res.score <= 5 and res.comment
    print(f"\n{MODEL} rated {res.score}: {res.comment}")

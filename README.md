# aimm-ollama

[Ollama](https://ollama.com), AI models that run on your own computer or server, for
[AI Marketplace Monitor](https://github.com/BoPeng/aimm-core) (aimm).

aimm searches marketplaces for the items you describe and has an AI rate each listing it
finds. With this plugin a model you run yourself does the rating: no account, no API key, and
nothing about your searches leaves your network.

## Install

```bash
pip install aimm-ollama
```

Install [Ollama](https://ollama.com/download) and pull a model:

```bash
ollama pull gemma3
```

`gemma3` also reads images, so it looks at the listing's photo too. Any model `ollama list`
shows will do; a larger one rates better, a smaller one faster.

## Documentation

Setup and options: **[aimm-ollama on the AI Marketplace Monitor documentation](https://ai-marketplace-monitor.readthedocs.io/en/latest/modular/aimm-ollama/index.html)**.

## Development

```bash
uv venv .venv
uv pip install -p .venv/bin/python --no-sources -e ../aimm-core -e ../aimm-configure -e . pytest pytest-asyncio mypy
.venv/bin/python -m pytest
```

The tests use no network: they fake the `openai` package's client, which talks to Ollama's
OpenAI-compatible API, and the server's own API for the configure tools. aimm-configure is
needed only for the test of the tools through it (skipped without it). To rate one listing with a real Ollama, and run the configure tools against it, name a model
you have pulled:

```bash
AIMM_OLLAMA_LIVE_MODEL=gemma3 .venv/bin/python -m pytest tests/test_live.py -s
```

## License

AGPL-3.0-or-later.

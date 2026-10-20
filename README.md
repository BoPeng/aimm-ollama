# aimm-ollama

[Ollama](https://ollama.com), AI models that run on your own computer or server, for
[AI Marketplace Monitor](https://github.com/BoPeng/ai-marketplace-monitor) (aimm).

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

## Set up

```toml
[ai.ollama]
model = "gemma3"
```

That is all for an Ollama on the same computer. For one on another machine, or a port other
than 11434, set `base_url`, or the environment variable `OLLAMA_HOST` that Ollama's own
command and clients read (`gpu.local`, `gpu.local:11500`, `http://192.168.1.20:11434`):

```toml
[ai.home]
provider = "ollama"
model = "qwen2.5vl"
base_url = "http://192.168.1.20:11434"
```

The section's `base_url` wins over `OLLAMA_HOST`. Either may end in `/v1` or not.

In Docker, `localhost` is the container: use `http://host.docker.internal:11434` for an
Ollama on the host (Docker Desktop), or the host's address on the network.

## Options

Besides the options of every `[ai.*]` section (`model`, `base_url`, `timeout`,
`max_retries`, `rate_limit`, `use_images`):

- `model` is required: a model you have pulled.
- `timeout` is 300 seconds by default, since a model may first have to load, or run on a CPU.
- `use_images = false` saves a failed attempt per listing with a model that does not read
  images (aimm otherwise tries again without the photo).
- `api_key` is not needed. Only for an Ollama behind a proxy that asks for one; by default
  the environment variable `OLLAMA_API_KEY`, as for Ollama's own clients.

## With `aimm configure`

With [aimm-configure](https://github.com/unitysvc-labs/aimm-configure) installed, the configure
chat knows how to set up Ollama, and asks the server with two tools:

- `ollama.list_models`: the models the server has (`ollama list`), with their size and date,
  and whether they read images.
- `ollama.show_model`: whether a model reads images (aimm sends the listing's photo, so one
  that does is best), and its size and context length.

Both only read from the server; the chat sets what they find with your approval.

## Development

```bash
uv venv .venv
uv pip install -p .venv/bin/python --no-sources -e ../aimm -e ../aimm-configure -e . pytest pytest-asyncio mypy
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

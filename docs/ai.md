# AI service: aimm-ollama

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

With [aimm-configure](https://github.com/BoPeng/aimm-configure) installed, the configure
chat knows how to set up Ollama, and asks the server with two tools:

- `ollama.list_models`: the models the server has (`ollama list`), with their size and date,
  and whether they read images.
- `ollama.show_model`: whether a model reads images (aimm sends the listing's photo, so one
  that does is best), and its size and context length.

Both only read from the server; the chat sets what they find with your approval.

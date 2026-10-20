"""What Ollama adds to aimm's configure chat: tools that ask the server, and a playbook.

The tools are plain data (see ``OllamaBackend.configure_tools``): aimm-configure is not
imported. Each finds values (a model name, whether it reads images) that the chat then sets;
none changes the configuration or the server.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping

from .ai import DEFAULT_PORT, HOST_ENV, SUGGESTED_MODEL, ollama_host

# seconds the server may take to answer a tool
TOOL_TIMEOUT = 15
# the capability of a model that reads images
VISION = "vision"

PLAYBOOK = f"""\
Ollama runs models on the user's own computer or server: no account, no API key, and the
searches never leave their network. Good for a self-hosted aimm.

- The user installs Ollama (https://ollama.com/download) and pulls a model, e.g.
  `ollama pull {SUGGESTED_MODEL}`. The section must name a model the server has: use
  ollama.list_models to see them, and set `model` to one of their names.
- Recommend a model that reads images ({SUGGESTED_MODEL}, qwen2.5vl, llava, llama3.2-vision):
  aimm sends the listing's photo. ollama.show_model tells whether a model does
  (`vision: true`). With a model that does not, set `use_images = false`.
- The server is this computer's (http://localhost:{DEFAULT_PORT}) unless the section sets
  `base_url`, or the environment sets {HOST_ENV}, e.g. "http://192.168.1.20:{DEFAULT_PORT}". When
  aimm runs in Docker, localhost is the container: use http://host.docker.internal:{DEFAULT_PORT}
  (Docker Desktop) or the host's address.
- If no server answers, the user starts it (`ollama serve`, or the Ollama app). No `api_key`
  is needed, except for a server behind a proxy that asks for one.
- A local model may be slow, above all on a CPU: `timeout` is 300 seconds by default; a
  smaller model rates faster, a larger one better.
"""


def server(section: Mapping[str, Any]) -> str:
    """The Ollama server of a section: its base_url (without /v1), else OLLAMA_HOST."""
    base_url = section.get("base_url")
    if not (isinstance(base_url, str) and base_url.strip()):
        base_url = os.environ.get(HOST_ENV)
    host = ollama_host(base_url).rstrip("/")
    return host[: -len("/v1")] if host.endswith("/v1") else host


def headers(section: Mapping[str, Any]) -> Dict[str, str]:
    """The headers of a request: a key, only for a server behind a proxy that asks for one."""
    key = section.get("api_key") or os.environ.get("OLLAMA_API_KEY")
    return {"Authorization": f"Bearer {key}"} if isinstance(key, str) and key else {}


def ask(section: Mapping[str, Any], method: str, path: str, **kwargs: Any) -> Any:
    """The JSON answer of the server to ``method path``; a clear error if it does not answer."""
    import requests  # type: ignore

    host = server(section)
    try:
        response = requests.request(
            method, f"{host}{path}", headers=headers(section), timeout=TOOL_TIMEOUT, **kwargs
        )
    except requests.RequestException as e:
        raise RuntimeError(
            f"No Ollama server answers at {host} ({type(e).__name__}). Start it with "
            f'"ollama serve" (or the Ollama app), or set base_url or {HOST_ENV} to where it runs.'
        ) from None
    if response.status_code == 404 and path == "/api/show":
        model = (kwargs.get("json") or {}).get("model")
        raise RuntimeError(
            f'The Ollama server at {host} has no model {model}: pull it with "ollama pull '
            f'{model}", or pick one of ollama.list_models.'
        )
    if not response.ok:
        raise RuntimeError(
            f"The Ollama server at {host} returned {response.status_code}: "
            f"{response.text[:200]}"
        )
    return response.json()


def gigabytes(size: Any) -> float | None:
    return round(size / 1e9, 1) if isinstance(size, (int, float)) else None


def vision(capabilities: Any) -> bool | None:
    """Whether a model reads images, if the server says (older servers do not)."""
    return VISION in capabilities if isinstance(capabilities, list) else None


def list_models(section: Mapping[str, Any], match: str = "") -> Dict[str, Any]:
    """The models the Ollama server has (``ollama list``)."""
    answer = ask(section, "GET", "/api/tags")
    models: List[Dict[str, Any]] = []
    for model in answer.get("models") or []:
        name = model.get("name") or model.get("model") or ""
        if match and match.lower() not in name.lower():
            continue
        details = model.get("details") or {}
        entry: Dict[str, Any] = {
            "name": name,
            "size_gb": gigabytes(model.get("size")),
            "modified": str(model.get("modified_at") or "")[:10],
            "parameters": details.get("parameter_size"),
            "family": details.get("family"),
        }
        reads_images = vision(model.get("capabilities"))
        if reads_images is not None:
            entry["vision"] = reads_images
        models.append(entry)
    result: Dict[str, Any] = {"server": server(section), "models": models}
    if not models:
        result["hint"] = (
            f"No model{' matches ' + repr(match) if match else ''}: the user pulls one, e.g. "
            f'"ollama pull {SUGGESTED_MODEL}".'
        )
    return result


def show_model(section: Mapping[str, Any], model: str = "") -> Dict[str, Any]:
    """What the server says of a model: above all whether it reads images."""
    name = (model or section.get("model") or "").strip()
    if not name:
        raise ValueError("Name the model, e.g. model: gemma3 (ollama.list_models lists them).")
    answer = ask(section, "POST", "/api/show", json={"model": name})
    details = answer.get("details") or {}
    info = answer.get("model_info") or {}
    context = next((v for k, v in info.items() if k.endswith(".context_length")), None)
    capabilities = answer.get("capabilities")
    reads_images = vision(capabilities)
    result: Dict[str, Any] = {
        "model": name,
        "vision": reads_images,
        "capabilities": capabilities if isinstance(capabilities, list) else None,
        "parameters": details.get("parameter_size"),
        "family": details.get("family"),
        "quantization": details.get("quantization_level"),
        "context_length": context,
    }
    if reads_images is False:
        result["hint"] = (
            "This model does not read images: recommend one that does, or set "
            "use_images = false."
        )
    return result


def configure_tools() -> List[Dict[str, Any]]:
    """The tools of ``[ai.*]`` sections of Ollama, as aimm-configure takes them."""
    return [
        {
            "name": "list_models",
            "help": (
                "The models the section's Ollama server has (ollama list), with their size, "
                "date and whether they read images; for the model option."
            ),
            "args": {"match": "(optional) part of a model name"},
            "run": list_models,
        },
        {
            "name": "show_model",
            "help": (
                "Whether a model of the Ollama server reads images (vision), and its size and "
                "context; aimm rates the listing's photo, so a vision model is best."
            ),
            "args": {"model": "(optional) the model; by default the section's"},
            "run": show_model,
        },
    ]

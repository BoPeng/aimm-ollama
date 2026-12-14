"""Ollama: models running on your own computer, or on a server of yours, rate the listings.

``[ai.ollama]`` works by name; a section of another name sets ``provider = "ollama"``. The
section names a model you have pulled (``ollama pull gemma3``). There is no key and no
account: requests go to the Ollama server, ``http://localhost:11434`` unless the section sets
``base_url`` or the environment sets ``OLLAMA_HOST``, as for Ollama's own clients.

Requests use Ollama's OpenAI-compatible API, through the ``openai`` package. It is imported
when a section first connects, not when aimm starts.
"""

import ipaddress
import os
import urllib.parse
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Mapping, Sequence, Type

from aimm_core.ai import AIBackend, AIConfig, ListingImage
from aimm_core.utils import hilight

if TYPE_CHECKING:
    from openai import OpenAI

PROJECT_URL = "https://github.com/BoPeng/aimm-core"
# where Ollama listens unless told otherwise
DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_PORT = 11434
# the environment variable Ollama's own clients (the ollama command, ollama-python) read
HOST_ENV = "OLLAMA_HOST"
# seconds a request may take when the section sets no timeout: a local model may first have
# to be loaded into memory, and may run on a CPU
DEFAULT_TIMEOUT = 300
# the key sent to a server that needs none (the openai package requires one)
NO_KEY = "ollama"
# the model the starter config suggests
SUGGESTED_MODEL = "gemma3"


def ollama_host(host: str | None) -> str:
    """The address of the Ollama server that ``host`` names, the way Ollama's clients read it.

    ``host`` is a value of OLLAMA_HOST: ``host``, ``host:port``, or a URL, with ``http://``,
    port 11434 and 127.0.0.1 assumed for what it leaves out (ollama-python's ``_parse_host``).
    """
    host, port = (host or "").strip(), DEFAULT_PORT
    scheme, _, hostport = host.partition("://")
    if not hostport:
        scheme, hostport = "http", host
    elif scheme == "http":
        port = 80
    elif scheme == "https":
        port = 443
    split = urllib.parse.urlsplit(f"{scheme}://{hostport}")
    name = split.hostname or "127.0.0.1"
    port = split.port or port
    try:
        if isinstance(ipaddress.ip_address(name), ipaddress.IPv6Address):
            name = f"[{name}]"
    except ValueError:
        pass
    path = split.path.strip("/")
    return f"{scheme}://{name}:{port}" + (f"/{path}" if path else "")


def openai_url(host: str) -> str:
    """The address of the OpenAI-compatible API of the Ollama server at ``host``."""
    host = host.rstrip("/")
    return host if host.endswith("/v1") else f"{host}/v1"


def redact(text: str, secret: str | None) -> str:
    """``text`` without ``secret``."""
    return text.replace(secret, "<redacted>") if secret else text


class RequestError(RuntimeError):
    """A request Ollama did not answer.

    It keeps the ``status_code`` and ``response`` of the error it replaces, so that aimm waits
    as long as a rate-limited (429) request asks. Its message never includes a key.
    """

    def __init__(
        self: "RequestError", message: str, status_code: int | None = None, response: Any = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


@dataclass
class OllamaConfig(AIConfig):
    """An ``[ai.*]`` section of Ollama: a model you have pulled, and no key.

    A server behind a proxy that asks for a key gets ``api_key``, or OLLAMA_API_KEY (which
    Ollama's own clients send too).
    """

    api_key_env: ClassVar[str | None] = "OLLAMA_API_KEY"
    requires_api_key: ClassVar[bool] = False

    def handle_model(self: "OllamaConfig") -> None:
        if self.model is not None and not isinstance(self.model, str):
            raise ValueError(f"AI service {hilight(self.name)} model must be a string.")
        if self.model is not None:
            self.model = self.model.strip() or None
        if not self.model and self.enabled is not False:
            raise ValueError(
                f"AI service {hilight(self.name)} requires a model you have pulled into "
                f'Ollama, e.g. model = "{SUGGESTED_MODEL}" after "ollama pull '
                f'{SUGGESTED_MODEL}".'
            )

    def handle_base_url(self: "OllamaConfig") -> None:
        if self.base_url is None:
            return
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValueError(
                f"AI service {hilight(self.name)} base_url must be the address of an Ollama "
                'server, e.g. "http://localhost:11434".'
            )
        self.base_url = self.base_url.strip()


class OllamaBackend(AIBackend):
    """Ollama, a server of the models you run yourself, through its OpenAI-compatible API."""

    display_name = "Ollama"
    type_description = "models running on your own computer or server with Ollama (no account)"
    config_class: ClassVar[Type[AIConfig]] = OllamaConfig
    # Ollama serves the models the user has pulled: the section names one
    default_model: ClassVar[str | None] = None
    provider: ClassVar[str] = "ollama"
    # `use_images = 3` sends up to three photos: one image_url part for each
    multiple_images = True
    config: OllamaConfig
    client: "OpenAI | None"

    @classmethod
    def starter_config(cls: Type["OllamaBackend"], provider: str = "") -> str:
        return (
            f"[ai.{provider or cls.provider}]\n"
            f'# a model you have pulled, e.g. with "ollama pull {SUGGESTED_MODEL}"\n'
            f'model = "{SUGGESTED_MODEL}"\n'
            "# the Ollama server, if not this computer's (or set OLLAMA_HOST)\n"
            f'# base_url = "http://localhost:{DEFAULT_PORT}"\n'
        )

    @classmethod
    def option_help(cls: Type["OllamaBackend"]) -> Mapping[str, Any]:
        return {
            "model": (
                "A model you have pulled into Ollama, e.g. "
                f'"ollama pull {SUGGESTED_MODEL}" then model = "{SUGGESTED_MODEL}" (required). '
                '"ollama list" shows the models you have; one that reads images (gemma3, '
                "llava, qwen2.5vl) also looks at the listing's photo."
            ),
            "api_key": (
                "Not needed: Ollama has no keys or account. Only for a server behind a proxy "
                "that asks for one; by default the environment variable OLLAMA_API_KEY."
            ),
            "base_url": (
                'The address of the Ollama server, e.g. "http://192.168.1.20:11434"; by '
                f"default the environment variable {HOST_ENV}, else "
                f"http://localhost:{DEFAULT_PORT} (this computer)."
            ),
            "timeout": (
                f"Seconds a rating may take; {DEFAULT_TIMEOUT} by default, since a local model "
                "may first have to load, or run on a CPU."
            ),
            "use_images": (
                "Whether to send the listing's photo; turn it off for a model that does not "
                "read images, to save a failed attempt."
            ),
        }

    @classmethod
    def playbook(cls: Type["OllamaBackend"], kind: str) -> str:
        """How the configure chat sets up an Ollama section."""
        from .configure import PLAYBOOK

        return PLAYBOOK if kind == "ai" else ""

    @classmethod
    def configure_tools(cls: Type["OllamaBackend"], provider: str) -> List[Dict[str, Any]]:
        """The configure chat's tools that ask the Ollama server (see configure.py)."""
        from .configure import configure_tools

        return configure_tools()

    @property
    def host(self: "OllamaBackend") -> str:
        """The Ollama server: the section's base_url, else OLLAMA_HOST, else this computer."""
        return ollama_host(self.config.base_url or os.environ.get(HOST_ENV))

    @property
    def base_url(self: "OllamaBackend") -> str:
        """Where requests go: the OpenAI-compatible API of the server."""
        return openai_url(self.host)

    def connect(self: "OllamaBackend") -> None:
        if self.client is None:
            from openai import OpenAI

            # no retries in the client: aimm retries, and spaces requests by rate_limit
            self.client = OpenAI(
                api_key=self.config.api_key or NO_KEY,
                base_url=self.base_url,
                timeout=DEFAULT_TIMEOUT,
                max_retries=0,
                default_headers={"X-Title": "AI Marketplace Monitor", "HTTP-Referer": PROJECT_URL},
            )
            if self.logger:
                self.logger.info(
                    f"""{hilight("[AI]", "name")} {self.config.name} connected to Ollama at """
                    f"{self.host}."
                )

    def request_error(self: "OllamaBackend", error: Exception) -> RequestError:
        """A ``RequestError`` for an error of the openai package: without a key, with a hint."""
        status = getattr(error, "status_code", None)
        detail = redact(str(error), self.config.api_key)[:300] or type(error).__name__
        what = f"returned {status}" if status is not None else f"failed ({type(error).__name__})"
        message = f"{self.display_name} {what}: {detail}"
        hint = ""
        if status == 404:
            hint = (
                f'Is the model pulled? Run "ollama pull {self.model}", '
                '"ollama list" shows the models you have.'
            )
        elif type(error).__name__ in ("APIConnectionError", "APITimeoutError"):
            hint = f'Is Ollama running at {self.host}? Start it with "ollama serve".'
        if hint:
            message += ("" if message[-1] in ".?!" else ".") + " " + hint
        return RequestError(message, status, getattr(error, "response", None))

    def complete(
        self: "OllamaBackend",
        system: str,
        prompt: str,
        image: ListingImage | None = None,
        timeout: float | None = None,
        images: Sequence[ListingImage] = (),
    ) -> str:
        assert self.client is not None
        content: Any = prompt
        if image is not None:
            content = [
                {"type": "text", "text": prompt},
                *(
                    {"type": "image_url", "image_url": {"url": x.data_url}}
                    for x in (image, *images)
                ),
            ]
        try:
            response: Any = self.client.chat.completions.create(
                model=self.model or "",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
                stream=False,
                timeout=timeout or DEFAULT_TIMEOUT,
            )
        except Exception as e:
            # the error of the openai package may quote a key; this one never does
            raise self.request_error(e) from None
        usage = getattr(response, "usage", None)
        sent = getattr(usage, "prompt_tokens", None)
        received = getattr(usage, "completion_tokens", None)
        if isinstance(sent, int) and isinstance(received, int):
            self.last_usage = (sent, received)
        if not response.choices:
            raise RuntimeError(f"{self.display_name} returned no answer")
        return response.choices[0].message.content or ""

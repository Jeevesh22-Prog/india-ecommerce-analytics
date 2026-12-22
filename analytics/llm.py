"""Small LLM client: Google Gemini (free key) or OpenAI, both through the OpenAI-compatible API.

The key is read from the GEMINI_API_KEY or OPENAI_API_KEY environment variable, or from a `.env`
file in the project folder (git-ignored). Nothing else in the app talks to the network.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent

PROVIDERS = {
    "gemini": {
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-3.5-flash-lite",
        "key_env": "GEMINI_API_KEY",
    },
    "openai": {"label": "OpenAI", "base_url": None, "model": "gpt-4o-mini", "key_env": "OPENAI_API_KEY"},
}


class LLMError(RuntimeError):
    """A problem the user can act on (bad key, quota, network)."""


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Read KEY=value lines from .env into os.environ (existing variables win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def uses_default_sampling(model: str) -> bool:
    """Gemini 3+ models reject custom sampling parameters such as temperature."""
    return bool(re.match(r"gemini-([3-9]|\d{2})", model or ""))


@dataclass
class LLM:
    provider: str
    model: str
    api_key: str
    timeout: float = 45.0

    @property
    def label(self) -> str:
        return f"{PROVIDERS[self.provider]['label']} · {self.model}"

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 4096) -> str:
        from openai import APIConnectionError, APITimeoutError, AuthenticationError, OpenAI, RateLimitError

        client = OpenAI(api_key=self.api_key, base_url=PROVIDERS[self.provider]["base_url"], timeout=self.timeout)
        kwargs = dict(model=self.model, messages=messages, max_tokens=max_tokens)
        if not uses_default_sampling(self.model):
            kwargs["temperature"] = 0
        try:
            reply = client.chat.completions.create(**kwargs)
        except AuthenticationError:
            raise LLMError("The API key was rejected. Check that the whole key is in .env.")
        except RateLimitError:
            raise LLMError("Rate limit or free quota reached. Wait a minute and try again.")
        except APITimeoutError:
            raise LLMError("The AI model took too long to answer. Please try again.")
        except APIConnectionError:
            raise LLMError("Could not reach the AI service. Check your internet connection.")
        text = (reply.choices[0].message.content or "").strip() if reply.choices else ""
        if not text:
            raise LLMError("The AI model returned an empty reply. Please try again.")
        return text


def from_env(model: Optional[str] = None) -> Optional[LLM]:
    """Return a client if an API key is configured, else None (the app then runs without AI)."""
    load_dotenv()
    for name, cfg in PROVIDERS.items():
        key = os.getenv(cfg["key_env"], "").strip()
        if key:
            return LLM(provider=name, model=model or os.getenv("LLM_MODEL", cfg["model"]), api_key=key)
    return None

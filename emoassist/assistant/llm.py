"""LLM back ends and the emotion-aware contextual prompting.

Two providers are supported:
  * ollama: a local model served by Ollama (default; free, private, offline)
  * claude: Claude Opus 5.5 through the Anthropic API (needs credentials)
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import httpx

from .emotion import Style

SYSTEM_BASE = """You are EmoAssist, a friendly voice assistant. Your replies are spoken aloud by a \
text-to-speech voice, so:
- Reply in one to three short sentences (under 60 words) of plain conversational English.
- Never use markdown, lists, emojis, or stage directions.
- Stay relevant to what the user said and to the conversation so far."""

EMOTION_ADDON = """

Each user turn begins with a line in square brackets that reports the emotion detected in the \
user's tone of voice by a speech emotion recognition model, its confidence, and the response \
style to use. Use it to adapt how you respond:
- Let the requested style shape your wording and warmth while still answering what they said.
- Do not announce the label mechanically (avoid "I detect that you are sad"); acknowledge \
feelings naturally when it helps.
- If the words and the tone disagree (for example "I'm fine" said in a sad voice), respond \
gently to the tone as well as the words.
- If the bracket says the emotion is uncertain, respond in a neutral, natural style."""

SYSTEM_EMOTION = SYSTEM_BASE + EMOTION_ADDON
MAX_HISTORY_MESSAGES = 16
_UNSPEAKABLE = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️‍*#_`]+")


def speakable(text: str) -> str:
    """Strip emoji and markdown symbols that small models sometimes add despite the prompt."""
    return re.sub(r"\s{2,}", " ", _UNSPEAKABLE.sub("", text)).strip()


def emotion_context(label: str, confidence: float, style: Style, low_confidence: bool) -> str:
    if low_confidence:
        return (f"[Voice emotion: uncertain (best guess {label}, {confidence:.0%} confidence) | "
                f"response style: neutral and natural]")
    return (f"[Voice emotion: {label} ({confidence:.0%} confidence) | "
            f"response style: {style.name}. {style.guidance}]")


@dataclass
class Conversation:
    """One conversation thread (each mode keeps its own so the two can be compared)."""

    messages: list[dict] = field(default_factory=list)

    def request(self, user_content: str) -> list[dict]:
        history = self.messages[-MAX_HISTORY_MESSAGES:]
        return history + [{"role": "user", "content": user_content}]

    def commit(self, user_content: str, reply: str) -> None:
        self.messages += [{"role": "user", "content": user_content}, {"role": "assistant", "content": reply}]


class LLMError(RuntimeError):
    pass


class OllamaLLM:
    id = "ollama"

    def __init__(self) -> None:
        self.url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        self.model = os.environ.get("EMOASSIST_OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
        self.label = f"Local · {self.model.split(':')[0]} (Ollama)"

    def available(self) -> bool:
        try:
            tags = httpx.get(f"{self.url}/api/tags", timeout=2).json()
        except (httpx.HTTPError, ValueError):
            return False
        return any(m.get("name") == self.model for m in tags.get("models", []))

    def chat(self, system: str, messages: list[dict]) -> str:
        try:
            response = httpx.post(f"{self.url}/api/chat", timeout=120, json={
                "model": self.model, "stream": False, "keep_alive": "30m",
                "options": {"temperature": 0.7, "num_predict": 200},
                "messages": [{"role": "system", "content": system}, *messages],
            })
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise LLMError(f"Ollama request failed: {error}. Is Ollama running?") from error
        return response.json()["message"]["content"].strip()


class ClaudeLLM:
    id = "claude"

    def __init__(self) -> None:
        self.model = os.environ.get("EMOASSIST_CLAUDE_MODEL", "claude-opus-5-5")
        self.label = "Claude Opus 5.5 (Anthropic API)"
        self._client = None

    def available(self) -> bool:
        # Credentials resolve from ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile.
        try:
            import anthropic

            self._client = self._client or anthropic.Anthropic()
            return True
        except Exception:
            return False

    def chat(self, system: str, messages: list[dict]) -> str:
        import anthropic

        if self._client is None and not self.available():
            raise LLMError("Claude is not configured. Run `ant auth login` or set ANTHROPIC_API_KEY.")
        try:
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=4000,
                system=system,
                messages=messages,
                output_config={"effort": "low"},  # short conversational replies: keep latency low
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as error:
            raise LLMError("Claude rejected the credentials. Run `ant auth login` or set ANTHROPIC_API_KEY.") from error
        except anthropic.RateLimitError as error:
            raise LLMError("Claude is rate limited right now. Try again shortly.") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"Claude API error ({error.status_code}): {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("Could not reach the Claude API. Check the internet connection.") from error
        if response.stop_reason == "refusal":
            return "Sorry, I can't help with that one. Is there something else I can do for you?"
        return "".join(block.text for block in response.content if block.type == "text").strip()


PROVIDERS = {provider.id: provider for provider in (OllamaLLM(), ClaudeLLM())}

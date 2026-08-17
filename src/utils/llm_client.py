"""
llm_client.py
-------------
غلاف موحّد لاستدعاء أي مزود LLM (Anthropic أو أي مزود متوافق مع OpenAI
Chat Completions مثل OpenAI نفسه أو OpenRouter) وراء واجهة واحدة بسيطة:
complete(prompt, max_tokens, temperature) -> str

يتكيّف تلقائياً مع اختلافات الموديلات (مثل gpt-5 اللي يحتاج
max_completion_tokens ويرفض temperature مخصصة) بدون ما يحتاج المستخدم
يعرف تفاصيل كل مزود.
"""

import os
import time

import openai
from dotenv import load_dotenv

# Optional: only needed if you point the config at an Anthropic (Claude) model.
# The submitted SynAnchor system uses OpenAI models, so anthropic is not required.
try:
    import anthropic
except ImportError:
    anthropic = None

from .logger import get_logger

load_dotenv()
logger = get_logger(__name__)

_OPENAI_MODEL_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt")


def infer_llm_provider(model: str, provider: str | None = None) -> str:
    """يختار المزود تلقائياً: gpt-* → OpenAI، claude/fable → Anthropic."""
    if provider:
        return provider
    m = model.lower()
    if m.startswith("claude") or "fable" in m:
        return "anthropic"
    if any(m.startswith(p) for p in _OPENAI_MODEL_PREFIXES):
        return "openai_compatible"
    return "openai_compatible"


class LLMCaller:

    def __init__(
        self,
        provider: str | None = None,
        model: str = "gpt-4o",
        base_url: str | None = None,
        api_key_env: str | None = None,
    ):
        provider = infer_llm_provider(model, provider)
        if provider not in ("anthropic", "openai_compatible"):
            raise ValueError(f"Unknown provider: {provider!r}")

        self.provider = provider
        self.model    = model
        self._tokens_param     = "max_tokens"
        self._send_temperature = True
        self.total_prompt_tokens     = 0
        self.total_completion_tokens = 0
        self.total_calls             = 0

        default_key_env = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
        api_key_env = api_key_env or default_key_env

        if provider == "anthropic":
            if anthropic is None:
                raise ImportError(
                    "provider='anthropic' requires the optional 'anthropic' package "
                    "(pip install anthropic). SynAnchor's default config uses OpenAI."
                )
            self.client = anthropic.Anthropic(api_key=os.getenv(api_key_env))
        else:
            self.client = openai.OpenAI(api_key=os.getenv(api_key_env), base_url=base_url)

        logger.info(f"LLMCaller ready — provider: {provider}, model: {model}")

    def complete(self, prompt: str, max_tokens: int, temperature: float = 0.0) -> str:
        if self.provider == "anthropic":
            return self._complete_anthropic(prompt, max_tokens, temperature)
        return self._complete_openai(prompt, max_tokens, temperature)

    def _complete_anthropic(self, prompt: str, max_tokens: int, temperature: float) -> str:
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._send_temperature:
            kwargs["temperature"] = temperature

        try:
            response = self.client.messages.create(**kwargs)
        except anthropic.BadRequestError as e:
            if self._send_temperature and "temperature" in str(e):
                logger.info(f"Model {self.model} rejects custom temperature — dropping it.")
                self._send_temperature = False
                kwargs.pop("temperature", None)
                response = self.client.messages.create(**kwargs)
            else:
                raise

        if response.usage:
            self.total_prompt_tokens     += response.usage.input_tokens
            self.total_completion_tokens += response.usage.output_tokens
        self.total_calls += 1

        text_blocks = [b.text for b in response.content if b.type == "text"]
        return text_blocks[-1].strip() if text_blocks else ""

    def _complete_openai(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        retries_left: int = 2,
        rate_limit_retries_left: int = 5,
    ) -> str:
        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            self._tokens_param: max_tokens,
        }
        if self._send_temperature:
            kwargs["temperature"] = temperature

        try:
            response = self.client.chat.completions.create(**kwargs)
        except openai.RateLimitError:
            if rate_limit_retries_left <= 0:
                raise
            logger.info(f"Rate limited on {self.model} — waiting 30s and retrying...")
            time.sleep(30)
            return self._complete_openai(
                prompt, max_tokens, temperature, retries_left, rate_limit_retries_left - 1
            )
        except openai.BadRequestError as e:
            msg = str(e)
            if retries_left <= 0:
                raise
            if self._tokens_param == "max_tokens" and "max_completion_tokens" in msg:
                logger.info(f"Model {self.model} needs max_completion_tokens — switching.")
                self._tokens_param = "max_completion_tokens"
                return self._complete_openai(
                    prompt, max_tokens, temperature, retries_left - 1, rate_limit_retries_left
                )
            if self._send_temperature and "temperature" in msg:
                logger.info(f"Model {self.model} rejects custom temperature — dropping it.")
                self._send_temperature = False
                return self._complete_openai(
                    prompt, max_tokens, temperature, retries_left - 1, rate_limit_retries_left
                )
            raise

        if response.usage:
            self.total_prompt_tokens     += response.usage.prompt_tokens
            self.total_completion_tokens += response.usage.completion_tokens
        self.total_calls += 1

        return (response.choices[0].message.content or "").strip()

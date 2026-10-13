from __future__ import annotations

import hashlib
import os
import threading
import time

TEMPERATURE = 0.0
MAX_TOKENS = 1024
MAX_ATTEMPTS = 6

MODELS = {
    "GPT-4o":     ("openai",   "gpt-4o",                                  "OPENAI_API_KEY"),
    "GPT-5.4":    ("openai",   "gpt-5.4-2026-03-05",                      "OPENAI_API_KEY"),
    "Gemini":     ("google",   "gemini-2.5-flash",                        "GOOGLE_API_KEY"),
    "Gemini-3.5": ("google",   "gemini-3.5-flash",                        "GOOGLE_API_KEY"),
    "Grok":       ("xai",      "grok-4.3",                                "XAI_API_KEY"),
    "Llama":      ("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo", "TOGETHER_API_KEY"),
}
USES_MAX_COMPLETION_TOKENS = ("gpt-5",)


def prompt_hash(user: str, system: str) -> str:
    h = hashlib.sha256()
    h.update((system or "").encode("utf-8")); h.update(b"\x00"); h.update((user or "").encode("utf-8"))
    return h.hexdigest()


def _retry(fn, label):
    delay = 2.0
    last = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return fn(), attempt
        except Exception as exc:
            last = exc
            if attempt == MAX_ATTEMPTS:
                break
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise RuntimeError(f"{label}: {last}")


class Caller:
    def __init__(self, model_key: str):
        if model_key not in MODELS:
            raise KeyError(f"unknown model key {model_key!r}; known: {list(MODELS)}")
        self.model_key = model_key
        self.provider, self.model_id, key_env = MODELS[model_key]
        if not os.environ.get(key_env):
            raise EnvironmentError(f"{key_env} is not set (needed for {model_key})")
        self._tls = threading.local()
        self._client = None
        self._lock = threading.Lock()
        self.n_calls = 0

    def _openai_like(self, base_url=None):
        import openai
        return openai.OpenAI(api_key=os.environ[MODELS[self.model_key][2]], base_url=base_url)

    def _client_obj(self):
        with self._lock:
            if self._client is None:
                if self.provider == "openai":
                    self._client = self._openai_like()
                elif self.provider == "xai":
                    self._client = self._openai_like("https://api.x.ai/v1")
                elif self.provider == "together":
                    from together import Together
                    self._client = Together(api_key=os.environ["TOGETHER_API_KEY"])
                elif self.provider == "google":
                    import google.generativeai as genai
                    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
                    self._client = genai
            return self._client

    def _once(self, user: str, system: str):
        c = self._client_obj()
        if self.provider in ("openai", "xai"):
            req = {"model": self.model_id, "temperature": TEMPERATURE,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}]}
            key = "max_completion_tokens" if self.model_id.startswith(USES_MAX_COMPLETION_TOKENS) else "max_tokens"
            req[key] = MAX_TOKENS
            r = c.chat.completions.create(**req)
            ch = r.choices[0]
            return (ch.message.content or ""), r.model, ch.finish_reason, r.usage.completion_tokens
        if self.provider == "together":
            r = c.chat.completions.create(model=self.model_id, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                                          messages=[{"role": "system", "content": system},
                                                    {"role": "user", "content": user}])
            ch = r.choices[0]
            usage = getattr(r, "usage", None)
            return (ch.message.content or ""), getattr(r, "model", self.model_id), getattr(ch, "finish_reason", None), getattr(usage, "completion_tokens", None)
        m = c.GenerativeModel(model_name=self.model_id, system_instruction=system)
        r = m.generate_content(user, generation_config={"temperature": TEMPERATURE})
        try:
            text = r.text
        except Exception:
            text = ""
        served = getattr(r, "model_version", None) or self.model_id
        fin = None
        try:
            fin = str(r.candidates[0].finish_reason)
        except Exception:
            pass
        um = getattr(r, "usage_metadata", None)
        return text, served, fin, getattr(um, "candidates_token_count", None)

    def __call__(self, user: str, system: str = "") -> str:
        t0 = time.time()
        (text, served, fin, ntok), attempts = _retry(lambda: self._once(user, system), self.model_key)
        self._tls.last = {"served_model": served, "prompt_sha256": prompt_hash(user, system),
                          "elapsed_s": round(time.time() - t0, 3), "attempts": attempts,
                          "finish_reason": fin, "completion_tokens": ntok}
        with self._lock:
            self.n_calls += 1
        return text

    def last(self) -> dict:
        return getattr(self._tls, "last", {})


def make_caller(model_key: str) -> Caller:
    return Caller(model_key)


def probe(model_keys=None) -> dict:
    out = {}
    for k in (model_keys or list(MODELS)):
        try:
            c = Caller(k)
            c("Reply with the single word OK.", "You are a test endpoint.")
            out[k] = {"requested": c.model_id, "served": c.last().get("served_model"), "ok": True}
        except Exception as exc:
            out[k] = {"requested": MODELS[k][1], "served": None, "ok": False, "error": str(exc)[:200]}
    return out

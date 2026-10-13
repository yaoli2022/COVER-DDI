from __future__ import annotations

import os
from datetime import datetime, timezone


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _probe_openai_compatible(api_key_env: str, model: str, base_url: str | None = None) -> dict:
    import openai
    client = openai.OpenAI(api_key=os.environ.get(api_key_env), base_url=base_url)
    r = client.chat.completions.create(
        model=model, max_tokens=3, messages=[{"role": "user", "content": "hi"}])
    return {"requested": model, "served": r.model,
            "system_fingerprint": getattr(r, "system_fingerprint", None)}


def _probe_gemini(model: str) -> dict:
    import google.generativeai as genai
    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
    resp = genai.GenerativeModel(model).generate_content("hi")
    return {"requested": model, "served": getattr(resp, "model_version", None),
            "system_fingerprint": None}


def _probe_together(model: str) -> dict:
    from together import Together
    client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
    r = client.chat.completions.create(
        model=model, max_tokens=3, messages=[{"role": "user", "content": "hi"}])
    return {"requested": model, "served": r.model, "system_fingerprint": None}


PROBES = {
    "GPT-4o": lambda: _probe_openai_compatible("OPENAI_API_KEY", "gpt-4o"),
    "Grok":   lambda: _probe_openai_compatible("XAI_API_KEY", "grok-3",
                                               "https://api.x.ai/v1"),
    "Gemini": lambda: _probe_gemini("gemini-2.5-flash"),
    "Llama":  lambda: _probe_together("meta-llama/Llama-3.3-70B-Instruct-Turbo"),
}


def probe_models(models=("GPT-4o", "Gemini", "Grok", "Llama")) -> dict:
    out = {"probed_at_utc": _now()}
    for name in models:
        probe = PROBES.get(name)
        if probe is None:
            out[name] = {"error": f"no probe defined for {name}"}
            continue
        try:
            info = probe()
            served, requested = info.get("served"), info.get("requested")
            info["alias_changed"] = bool(served and served != requested)
            out[name] = info
        except Exception as exc:
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


if __name__ == "__main__":
    import json
    v = probe_models()
    print(json.dumps(v, indent=2))
    for name, info in v.items():
        if isinstance(info, dict) and info.get("alias_changed"):
            print(f"\nALIAS CHANGED  {name}: requested {info['requested']!r} "
                  f"-> served {info['served']!r}")

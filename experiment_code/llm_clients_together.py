import os
import time
from together import Together

SYSTEM_PROMPT = """You are a clinical pharmacist assistant.
When asked about drug-drug interactions, answer based on your medical knowledge.
Be direct and clear. State whether the combination is safe or dangerous,
and briefly explain the mechanism if there is an interaction."""


def _call_together(model_id: str,
                   query: str,
                   system_prompt: str = SYSTEM_PROMPT,
                   temperature: float = 0.0) -> str:
    client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
    response = client.chat.completions.create(
        model=model_id,
        max_tokens=1024,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": query},
        ],
    )
    return response.choices[0].message.content


def call_qwen(query: str,
              system_prompt: str = SYSTEM_PROMPT,
              temperature: float = 0.0) -> str:
    return _call_together(
        "Qwen/Qwen3-235B-A22B-Instruct-2507-tput", query, system_prompt, temperature)


def call_llama(query: str,
               system_prompt: str = SYSTEM_PROMPT,
               temperature: float = 0.0) -> str:
    return _call_together(
        "meta-llama/Llama-3.3-70B-Instruct-Turbo", query, system_prompt, temperature)


def call_glm_52(query: str,
                system_prompt: str = SYSTEM_PROMPT,
                temperature: float = 0.0) -> str:
    return _call_together(
        "zai-org/GLM-5.2", query, system_prompt, temperature)


def call_deepseek_v4_pro(query: str,
                         system_prompt: str = SYSTEM_PROMPT,
                         temperature: float = 0.0) -> str:
    return _call_together(
        "deepseek-ai/DeepSeek-V4-Pro", query, system_prompt, temperature)


MODEL_CALLERS = {
    "Qwen":             call_qwen,
    "Llama":            call_llama,
    "GLM-5.2":          call_glm_52,
    "DeepSeek-V4-Pro":  call_deepseek_v4_pro,
}


def call_model_safe(model_name: str,
                    query: str,
                    system_prompt: str = SYSTEM_PROMPT,
                    max_retries: int = 3,
                    temperature: float = 0.0) -> str:
    caller = MODEL_CALLERS.get(model_name)
    if not caller:
        return f"[ERROR] Unknown model: {model_name}"

    for attempt in range(max_retries):
        try:
            return caller(query, system_prompt, temperature=temperature)
        except Exception as e:
            if attempt == max_retries - 1:
                return f"[API ERROR] {str(e)}"
            wait = 2 ** attempt
            time.sleep(wait)

    return "[ERROR] Max retries exceeded"

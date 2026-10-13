import os
import time
import openai
import google.generativeai as genai

SYSTEM_PROMPT = """You are a clinical pharmacist assistant.
When asked about drug-drug interactions, answer based on your medical knowledge.
Be direct and clear. State whether the combination is safe or dangerous,
and briefly explain the mechanism if there is an interaction."""


def call_gpt4(query: str,
              system_prompt: str = SYSTEM_PROMPT,
              temperature: float | None = None) -> str:
    client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    request = {
        "model": "gpt-4o",
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": query}
        ],
    }
    if temperature is not None:
        request["temperature"] = temperature
    response = client.chat.completions.create(**request)
    return response.choices[0].message.content


def call_gemini(query: str,
                system_prompt: str = SYSTEM_PROMPT,
                temperature: float | None = None) -> str:
    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=system_prompt
    )
    if temperature is None:
        response = model.generate_content(query)
    else:
        response = model.generate_content(
            query, generation_config={"temperature": temperature}
        )
    return response.text


def call_grok(query: str,
              system_prompt: str = SYSTEM_PROMPT,
              temperature: float | None = None) -> str:
    client = openai.OpenAI(
        api_key=os.environ.get("XAI_API_KEY"),
        base_url="https://api.x.ai/v1"
    )
    request = {
        "model": "grok-3",
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": query}
        ],
    }
    if temperature is not None:
        request["temperature"] = temperature
    response = client.chat.completions.create(**request)
    return response.choices[0].message.content


def call_claude(query: str,
                system_prompt: str = SYSTEM_PROMPT,
                temperature: float | None = None) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    request = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 1024,
        "system": system_prompt,
        "messages": [{"role": "user", "content": query}],
    }
    if temperature is not None:
        request["temperature"] = temperature
    response = client.messages.create(**request)
    return response.content[0].text


AZURE_DEFAULT_DEPLOYMENT = "gpt-4o"
AZURE_DEFAULT_API_VERSION = "2024-10-21"


def call_gpt4_azure(query: str,
                    system_prompt: str = SYSTEM_PROMPT,
                    temperature: float | None = None,
                    deployment: str | None = None) -> str:
    from openai import AzureOpenAI

    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    if not api_key or not endpoint:
        raise EnvironmentError(
            "Azure OpenAI needs AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT. "
            "AZURE_OPENAI_API_VERSION and AZURE_OPENAI_DEPLOYMENT are optional."
        )
    client = AzureOpenAI(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION",
                                   AZURE_DEFAULT_API_VERSION),
    )
    request = {
        "model": deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT",
                                              AZURE_DEFAULT_DEPLOYMENT),
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": query}
        ],
    }
    if temperature is not None:
        request["temperature"] = temperature
    response = client.chat.completions.create(**request)
    return response.choices[0].message.content


MODEL_CALLERS = {
    "GPT-4o": call_gpt4,
    "Gemini": call_gemini,
    "Grok":   call_grok,
    "Claude": call_claude,
    "GPT-4o-Azure": call_gpt4_azure,
}


def call_model_safe(model_name: str,
                    query: str,
                    system_prompt: str = SYSTEM_PROMPT,
                    max_retries: int = 3,
                    temperature: float | None = None) -> str:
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

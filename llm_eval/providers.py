import os
import httpx

from dotenv import load_dotenv
load_dotenv()

def call(model, prompt, timeout=120):
    provider, _, name = model.partition(":")
    if provider == "ollama":
        return _ollama(name, prompt, timeout)
    if provider == "openai" or provider == "openrouter":
        return _openai(name, prompt, timeout)
    raise ValueError(f"unknown provider '{provider}' (use ollama: or openai:)")


def _ollama(name, prompt, timeout):
    base = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    r = httpx.post(
        f"{base}/api/chat",
        json={
            "model": name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


def _openai(name, prompt, timeout):
    base = os.environ.get("OPENAI_BASE_URL", "")
    key = os.environ.get("OPENAI_API_KEY", "")
    r = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": name, "messages": [{"role": "user", "content": prompt}], "temperature": 0},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

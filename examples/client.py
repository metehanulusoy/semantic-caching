"""Smallest possible client: drop-in OpenAI base_url swap."""

from __future__ import annotations

import httpx


def main() -> None:
    base_url = "http://localhost:8200"  # semcache, not api.openai.com
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Translate 'hello' to French."}],
        "temperature": 0.0,
    }
    r = httpx.post(f"{base_url}/v1/chat/completions", json=payload, timeout=30)
    r.raise_for_status()
    data = r.json()
    print(data["choices"][0]["message"]["content"])
    print(f"\n[x_cache={data.get('x_cache')} similarity={data.get('x_similarity')}]")


if __name__ == "__main__":
    main()

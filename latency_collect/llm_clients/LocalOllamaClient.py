import json
import requests
from typing import Dict, Iterable, Optional

class LocalOllama:
    def __init__(self,
                 model: str = "llama3.2:3b",
                 base_url: str = "http://127.0.0.1:11434",
                 temperature: float = 0.0,
                 max_tokens: int = 64,
                 num_ctx: int = 4096,
                 timeout: int = 120):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.timeout = timeout
        self._no_proxy = {"http": None, "https": None}

    def _options(self):
        return {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
            "num_ctx": self.num_ctx,
        }

    def chat_stream(self, prompt: str) -> Iterable[str]:
        payload_chat = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "options": self._options(),
        }
        url_chat = f"{self.base_url}/api/chat"
        r = requests.post(url_chat, json=payload_chat, stream=True,
                          timeout=self.timeout, proxies=self._no_proxy)
        if r.status_code == 404:
            r.close()
            payload_gen = {
                "model": self.model,
                "prompt": prompt,
                "stream": True,
                "options": self._options(),
            }
            url_gen = f"{self.base_url}/api/generate"
            r2 = requests.post(url_gen, json=payload_gen, stream=True,
                               timeout=self.timeout, proxies=self._no_proxy)
            r2.raise_for_status()
            for line in r2.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                delta = obj.get("response", "")
                if delta:
                    yield delta
            return

        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            msg = obj.get("message", {})
            delta = msg.get("content", "")
            if delta:
                yield delta

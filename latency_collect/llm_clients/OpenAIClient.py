# llm_clients/OpenAIClient.py 里修改 RemoteOpenAICompat

import json, time, requests
from typing import Dict, Iterable, Optional

RETRY_STATUSES = {429, 500, 502, 503, 504}

class RemoteOpenAICompat:
    def __init__(self,
                 model: str,
                 base_url: str,
                 api_key: str,
                 temperature: float = 0,
                 max_tokens: int = 3000,
                 timeout: int = 120,
                 max_retries: int = 3,
                 extra_headers: Optional[Dict[str, str]] = None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_headers = extra_headers or {}

    def _headers(self) -> Dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        h.update(self.extra_headers)
        return h

    def chat_stream(self, prompt: str):
        """
        线程安全：不复用 Session；出错自动重试（对 429/5xx 指数退避）。
        返回一个逐段的字符串生成器（与原 measure_once 兼容）。
        """
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }

        backoff = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                with requests.post(url, headers=self._headers(), json=payload,
                                   stream=True, timeout=self.timeout) as r:
                    r.raise_for_status()
                    buffer = ""  # ← 修复你原代码里未定义的变量
                    for raw in r.iter_lines(decode_unicode=True):
                        if not raw:
                            continue
                        line = raw.strip()
                        if line.startswith("data: "):
                            data = line[6:].strip()
                        else:
                            data = line
                        if data == "[DONE]":
                            return
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            # 可能一条 JSON 被拆成多行，先缓存
                            buffer += data
                            try:
                                obj = json.loads(buffer)
                                buffer = ""
                            except Exception:
                                continue

                        # OpenAI 流式规范：choices[0].delta.content
                        ch0 = (obj.get("choices") or [{}])[0]
                        delta = (ch0.get("delta") or {}).get("content")
                        if delta:
                            yield delta
                    return
            except requests.HTTPError as e:
                status = getattr(e.response, "status_code", None)
                if status in RETRY_STATUSES and attempt < self.max_retries:
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                raise
            except (requests.ConnectionError, requests.Timeout):
                if attempt < self.max_retries:
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                raise

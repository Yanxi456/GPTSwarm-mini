from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Union

from dotenv import load_dotenv

try:
    from openai import AsyncOpenAI
except ImportError:  # pragma: no cover - exercised indirectly in environments without openai
    AsyncOpenAI = None


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-max"

load_dotenv()


@dataclass
class Message:
    role: str
    content: str


class QwenChatClient:
    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model_name = model_name or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for Bailian OpenAI-compatible access.")
        if AsyncOpenAI is None:
            raise ImportError("openai is required to use QwenChatClient.")
        self.client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self

    async def agen(
        self,
        messages: Union[str, Sequence[Message]],
        max_tokens: int = 8,
        temperature: float = 0.0,
    ) -> str:
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        payload = [asdict(message) for message in messages]
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=payload,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=1,
        )
        return response.choices[0].message.content or ""


class MockChatClient:
    def __init__(self, responses: Sequence[str]) -> None:
        self.responses = list(responses)
        self.calls: List[List[Message]] = []

    async def agen(
        self,
        messages: Union[str, Sequence[Message]],
        max_tokens: int = 8,
        temperature: float = 0.0,
    ) -> str:
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        else:
            messages = list(messages)
        self.calls.append(messages)
        if not self.responses:
            raise RuntimeError("MockChatClient has no responses left.")
        return self.responses.pop(0)

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self

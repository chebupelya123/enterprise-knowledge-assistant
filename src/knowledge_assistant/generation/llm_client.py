from abc import ABC, abstractmethod

from dataclasses import dataclass

@dataclass
class LLMMessage:
    role: str
    content: str


@dataclass
class LLMResponse:
    content: str
    model: str
    usage: dict | None = None


class LLMClient(ABC):
    @abstractmethod
    def generate(
            self,
            messages: list[LLMMessage],
            temperature: float = 0.2,
            max_tokens: int = 1000,
    ) -> LLMResponse:
        pass

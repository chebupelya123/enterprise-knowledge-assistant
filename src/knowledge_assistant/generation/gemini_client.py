from google import genai
from google.genai import types
import logging

from knowledge_assistant.core.config import settings

from knowledge_assistant.generation.llm_client import (
LLMClient, LLMMessage,LLMResponse
)

logger = logging.getLogger(__name__)


class GeminiClient(LLMClient):

    def __init__(self):
        if not settings.LLM_API_KEY or not settings.LLM_API_KEY.get_secret_value():
            raise ValueError("LLM_API_KEY not set")

        self.model = settings.LLM_MODEL
        self.client = genai.Client(
            api_key=settings.LLM_API_KEY.get_secret_value(),
        )

    def generate(
            self,
            messages: list[LLMMessage],
            temperature: float = 0.2,
            max_tokens: int = 1000,
    ) -> LLMResponse:

        system_instructions =[]
        contents = []

        for message in messages:
            if message.role == "system":
                system_instructions.append(message.content)

            elif message.role == "user":
                contents.append(
                    types.UserContent(
                        parts=[
                            types.Part.from_text(
                                text=message.content,
                            )
                        ]
                    )
                )
            elif message.role == "assistant":
                contents.append(
                    types.ModelContent(
                        parts=[
                            types.Part.from_text(
                                text=message.content,
                            )
                        ]
                    )
                )
            else:
                raise ValueError(
                    f"Unsupported message role: {message.role}"
                )

        if not contents:
            raise ValueError("At least one message must have content")

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction="\n".join(system_instructions),
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    thinking_config=types.ThinkingConfig(
                        thinking_level=types.ThinkingLevel.LOW
                    ),
                ),
            )
        except Exception:
            logger.exception("Gemini API request failed")
            raise

        if not response.text:
            raise RuntimeError("Gemini returned an empty response")

        usage = None

        if response.usage_metadata:
            usage = {
                "input_tokens": response.usage_metadata.prompt_token_count,
                "output_tokens": response.usage_metadata.candidates_token_count,
                "total_tokens": response.usage_metadata.total_token_count,
                "thinking_tokens": response.usage_metadata.thoughts_token_count,
            }
        return LLMResponse(
            content=response.text,
            model=self.model,
            usage=usage,
        )

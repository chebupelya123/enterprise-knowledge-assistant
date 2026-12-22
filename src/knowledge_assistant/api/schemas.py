from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=4000)


class SourceResponse(BaseModel):
    path: str


class AskResponse(BaseModel):
    answer: str
    model: str
    sources: list[SourceResponse]
    latency_ms: int = Field(ge=0)

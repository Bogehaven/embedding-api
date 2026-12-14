"""Request/response contracts. These models *are* the API documentation: field descriptions and
examples flow straight into the OpenAPI schema rendered by Swagger UI at ``/docs``."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from embedding_api.models.base import InputType


class EncodingFormat(StrEnum):
    FLOAT = "float"
    BASE64 = "base64"


class EmbedRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",  # a typo like "normalise" should fail loudly, not be silently ignored
        json_schema_extra={
            "examples": [
                {
                    "texts": ["Hvornår kan jeg gå på pension?", "When can I retire?"],
                    "input_type": "query",
                },
                {
                    "texts": [
                        "Folkepensionsalderen er 67 år og stiger til 68 år i 2030.",
                        "Ratepension udbetales over mindst 10 år.",
                    ],
                    "input_type": "passage",
                    "normalize": True,
                    "truncate": True,
                    "encoding_format": "float",
                },
            ]
        },
    )

    texts: list[str] = Field(
        min_length=1,
        description="Texts to embed. Batch limits are configurable (default: max 128 texts, "
        "8192 characters each).",
    )
    input_type: InputType = Field(
        default=InputType.QUERY,
        description="E5 is an asymmetric retrieval model: embed search queries as `query` and "
        "the documents being searched as `passage`. The correct `query: `/`passage: ` prefix is "
        "added server-side. For symmetric tasks (similarity, clustering, classification "
        "features) the model card recommends `query`.",
    )
    model: str | None = Field(
        default=None,
        description="Model to use (see `GET /v1/models`). Defaults to the server's default model.",
        examples=["multilingual-e5-large"],
    )
    normalize: bool = Field(
        default=True,
        description="L2-normalise vectors so cosine similarity is a plain dot product.",
    )
    truncate: bool = Field(
        default=True,
        description="If a text exceeds the model's 512-token context: `true` embeds the first "
        "512 tokens and reports its index in `usage.truncated`; `false` rejects the request "
        "with `input_too_long` so nothing is lost silently.",
    )
    encoding_format: EncodingFormat = Field(
        default=EncodingFormat.FLOAT,
        description="`float`: JSON arrays. `base64`: little-endian float32 bytes, base64-encoded "
        "(about 3x smaller payloads; decode with `np.frombuffer(base64.b64decode(s), '<f4')`).",
    )

    @field_validator("texts")
    @classmethod
    def _no_blank_texts(cls, texts: list[str]) -> list[str]:
        blank = [i for i, t in enumerate(texts) if not t.strip()]
        if blank:
            raise ValueError(f"texts must be non-empty; blank at indices {blank}")
        return texts


class Usage(BaseModel):
    prompt_tokens: int = Field(description="Tokens processed, after truncation, incl. prefix.")
    truncated: list[int] = Field(
        default_factory=list, description="Indices of texts that were truncated to max tokens."
    )


class EmbedResponse(BaseModel):
    model: str = Field(examples=["multilingual-e5-large"])
    dimensions: int = Field(examples=[1024])
    embeddings: list[list[float]] | list[str] = Field(
        description="One vector per input text, in input order (base64 strings if requested)."
    )
    usage: Usage


class ModelCard(BaseModel):
    name: str
    model_id: str
    revision: str | None
    dimensions: int
    max_tokens: int
    device: str
    dtype: str
    default: bool


class ModelList(BaseModel):
    models: list[ModelCard]


class HealthStatus(BaseModel):
    status: str = Field(examples=["ok"])
    detail: str | None = None

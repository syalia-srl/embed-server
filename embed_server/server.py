"""OpenAI-compatible /v1/embeddings backed by fastembed."""

import asyncio
import os
import time

from fastapi import FastAPI, HTTPException
from fastembed import TextEmbedding
from pydantic import BaseModel

app = FastAPI(title="embed-server")
_models: dict[str, TextEmbedding] = {}


class EmbeddingRequest(BaseModel):
    model: str
    input: str | list[str]
    encoding_format: str | None = None
    dimensions: int | None = None
    user: str | None = None


class EmbeddingObject(BaseModel):
    object: str = "embedding"
    embedding: list[float]
    index: int


class Usage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: list[EmbeddingObject]
    model: str
    usage: Usage


def get_model(name: str) -> TextEmbedding:
    if name not in _models:
        _models[name] = TextEmbedding(model_name=name)
    return _models[name]


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(req: EmbeddingRequest) -> EmbeddingResponse:
    inputs = [req.input] if isinstance(req.input, str) else req.input
    if not inputs:
        raise HTTPException(400, "input must not be empty")

    try:
        model = get_model(req.model)
    except Exception as e:
        raise HTTPException(400, f"model {req.model!r} not available: {e}")

    vectors = await asyncio.to_thread(lambda: list(model.embed(inputs)))
    tokens = sum(len(s) for s in inputs) // 4
    return EmbeddingResponse(
        data=[
            EmbeddingObject(embedding=v.tolist(), index=i)
            for i, v in enumerate(vectors)
        ],
        model=req.model,
        usage=Usage(prompt_tokens=tokens, total_tokens=tokens),
    )


@app.get("/health")
async def health():
    return {"status": "ok", "models_loaded": list(_models), "ts": int(time.time())}


def main():
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("EMBED_HOST", "127.0.0.1"),
        port=int(os.getenv("EMBED_PORT", "8001")),
    )


if __name__ == "__main__":
    main()

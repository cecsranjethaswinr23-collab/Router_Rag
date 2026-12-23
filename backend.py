# dependancies

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from rag_pipeline import build_rag_app
#------------------------------------------------------------------------------------------------

logger = logging.getLogger("uvicorn.error")

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag_app = build_rag_app()
    yield
    app.state.rag_app = None

app = FastAPI(title="Agentic Router RAG API", lifespan=lifespan)

class QueryRequest(BaseModel):
    query: str

@app.post("/ask/stream")
def ask_rag_stream(payload: QueryRequest, request: Request):
    # --- Pre-stream validation (Standard HTTP status codes) ---
    if not payload.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please enter a question before submitting."
        )

    rag_app = getattr(request.app.state, "rag_app", None)
    if rag_app is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The AI engine is still starting up. Please try again in a few seconds."
        )

    # --- Token generator (Mid-stream execution) ---
    def token_generator():
        try:
            # stream_mode="messages" yields (message_chunk, metadata) tuples
            for chunk, metadata in rag_app.stream(
                {"query": payload.query},
                stream_mode="messages"
            ):
                # Only stream tokens from the final Aggregator node, ignore Router JSON
                if metadata.get("langgraph_node") == "Aggregator" and chunk.content:
                    if isinstance(chunk.content, list):
                        text = "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p)
                            for p in chunk.content
                        )
                    else:
                        text = str(chunk.content)
                    if text:
                        yield text

        except Exception as e:
            logger.exception("Error during RAG streaming")
            err = str(e).lower()
            if "429" in err or "quota" in err or "rate limit" in err:
                yield "\n\n[ERROR:429] API rate limit reached. Please wait a minute and try again."
            else:
                yield "\n\n[ERROR:500] Something went wrong while generating the answer. Please retry."

    return StreamingResponse(
        token_generator(),
        media_type="text/plain",
        headers={"X-Accel-Buffering": "no"}  # Prevents Nginx/proxies from buffering chunks
    )
"""
Ollama Logprobs Viewer — Web UI
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A FastAPI server that streams token-by-token logprobs from Ollama
and displays them in a live browser-based GUI.

Run:
    python app.py

Then open http://127.0.0.1:8899 in your browser.
"""

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from pathlib import Path
import requests
import json
import math

app = FastAPI(title="Ollama Logprobs Viewer")

OLLAMA_URL = "http://localhost:11434"


# ── Serve the frontend ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the single-page frontend."""
    html_path = Path(__file__).parent / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


# ── List available models ──────────────────────────────────────────

@app.get("/api/models")
def get_models():
    """Fetch locally installed Ollama models."""
    resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    resp.raise_for_status()
    return {"models": [m["name"] for m in resp.json().get("models", [])]}


# ── Stream logprobs as Server-Sent Events ──────────────────────────

class GenerateRequest(BaseModel):
    model: str
    prompt: str
    top_k: int = 5
    no_think: bool = True


@app.post("/api/generate")
def generate(req: GenerateRequest):
    """
    Proxy to Ollama's OpenAI-compatible endpoint with logprobs enabled.
    Returns a Server-Sent Events stream where each event is a JSON object:
      { step, token, prob, candidates: [{token, prob, logprob}, ...] }
    """

    def event_stream():
        # Call Ollama with streaming + logprobs
        resp = requests.post(
            f"{OLLAMA_URL}/v1/chat/completions",
            json={
                "model": req.model,
                "messages": [{"role": "user", "content": req.prompt}],
                "stream": True,
                "logprobs": True,
                "top_logprobs": req.top_k,
                "seed": 42,
            },
            stream=True,
            timeout=(10, None),  # (connect_timeout, read_timeout=None means no limit per chunk)
        )
        resp.raise_for_status()

        step = 0
        try:
            # Buffer raw chunks and split on "\n\n" (the SSE event delimiter)
            # so we never try to parse a half-received JSON payload.
            buf = ""
            for raw in resp.iter_content(decode_unicode=True):
                buf += raw

                # Process every complete SSE event in the buffer
                while "\n\n" in buf:
                    event_text, buf = buf.split("\n\n", 1)

                    for line in event_text.strip().split("\n"):
                        if not line.startswith("data: "):
                            continue

                        payload = line[6:]
                        if payload.strip() == "[DONE]":
                            yield f"data: {json.dumps({'done': True})}\n\n"
                            return

                        try:
                            chunk = json.loads(payload)
                        except json.JSONDecodeError:
                            continue  # skip any remaining malformed data

                        choices = chunk.get("choices", [])
                        if not choices:
                            continue

                        choice = choices[0]
                        delta = choice.get("delta", {})
                        logprobs_obj = choice.get("logprobs")

                        # Ollama separates thinking from content:
                        #   delta.reasoning = thinking tokens (inside <think>)
                        #   delta.content   = actual response tokens
                        is_thinking = bool(delta.get("reasoning"))

                        # Skip thinking tokens entirely when no_think is on
                        if is_thinking and req.no_think:
                            continue

                        if logprobs_obj and logprobs_obj.get("content"):
                            for entry in logprobs_obj["content"]:
                                step += 1
                                token = entry.get("token", "")
                                top_lps = entry.get("top_logprobs", [])

                                candidates = [
                                    {
                                        "token": item["token"],
                                        "prob": round(math.exp(item["logprob"]), 6),
                                        "logprob": round(item["logprob"], 4),
                                    }
                                    for item in top_lps
                                ]

                                yield "data: " + json.dumps({
                                    "step": step,
                                    "token": token,
                                    "prob": candidates[0]["prob"] if candidates else None,
                                    "candidates": candidates,
                                    "thinking": is_thinking,
                                }) + "\n\n"
                        else:
                            token = delta.get("content", "") or delta.get("reasoning", "")
                            if token:
                                step += 1
                                yield "data: " + json.dumps({
                                    "step": step,
                                    "token": token,
                                    "prob": None,
                                    "candidates": [],
                                    "thinking": is_thinking,
                                }) + "\n\n"

            # Send done if we exited without seeing [DONE]
            yield f"data: {json.dumps({'done': True})}\n\n"
        finally:
            resp.close()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Run the server ─────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    print()
    print("  Ollama Logprobs Viewer")
    print("  Open http://127.0.0.1:8899 in your browser")
    print()
    uvicorn.run(app, host="127.0.0.1", port=8899)

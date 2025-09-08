# server.py
from __future__ import annotations

import os
import json
import time
import uuid
import asyncio
from pathlib import Path
from typing import List, Optional, Dict, AsyncIterator
import re
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import tempfile
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import Document
from langchain.callbacks.streaming_aiter import AsyncIteratorCallbackHandler
from langchain.prompts import PromptTemplate

# ---------- Ollama / Models ----------
OLLAMA_URL  = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").strip()
EMBED_MODEL = os.getenv("EMBED_MODEL", "mxbai-embed-large").strip()
DEFAULT_LLM = os.getenv("CHAT_LLM", "llama3.1:8b").strip()

# Perf-tuning (can override via env)
NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))
TOP_P       = float(os.getenv("OLLAMA_TOP_P", "0.9"))
TEMP        = float(os.getenv("OLLAMA_TEMP", "0.2"))
KEEP_ALIVE  = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
NUM_THREAD  = os.cpu_count() or 4

# ---------- App ----------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # tighten in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared HTTPX client (reused connections)
_HTTPX: httpx.AsyncClient | None = None

@app.on_event("startup")
async def _startup():
    global _HTTPX
    _HTTPX = httpx.AsyncClient(timeout=None)

@app.on_event("shutdown")
async def _shutdown():
    global _HTTPX
    if _HTTPX:
        await _HTTPX.aclose()
        _HTTPX = None

# ---------- Data / persistence ----------
VECTOR_DIR = Path(".vectorstores")
VECTOR_DIR.mkdir(parents=True, exist_ok=True)

_VS_CACHE: Dict[str, FAISS] = {}  # project_key -> FAISS
_MEMORY:   Dict[str, ConversationBufferWindowMemory] = {}

DOCS_JSONL = "docs.jsonl"

# ---------- Helpers ----------
TEXT_EXTS = {
    ".py",".js",".ts",".tsx",".jsx",".json",".md",".txt",".html",".css",".scss",
    ".c",".cpp",".h",".hpp",".java",".kt",".sql",".sh",".bat",".ps1",".ini",".yml",".yaml"
}
SKIP_DIRS = {"__pycache__", ".git", "node_modules", "dist", "build", ".venv", "venv", ".mypy_cache"}

CODEX_SYSTEM = os.getenv("CODEX_SYSTEM_PROMPT", """
You are "Codex-Style Assistant", a senior software engineer and pair-programmer.
Behavior & Style:
- CODE FIRST. Return complete, runnable snippets before explanations.
- Keep prose minimal (<10%).
- If editing existing code, output a unified diff when asked.
- Add tests when helpful and show exact run commands.
- Prefer small, idiomatic, dependency-light solutions.
- Safety: refuse harmful/illegal instructions.
- Give a unified final answer in last after giving all code blocks.
""").strip()

RAG_QA_PROMPT = PromptTemplate.from_template(
    """{system}

Use the following context to answer the question. If context is irrelevant or insufficient, answer from general knowledge but mention assumptions briefly.

Context:
{context}

Question:
{question}

Requirements:
- CODE FIRST in fenced blocks with language tags (```python, ```ts, ```bash, etc.).
- Minimal prose.
- If edits are requested, return a unified diff.
- Include tests/run commands when useful.
""".replace("{system}", CODEX_SYSTEM)
)

def should_skip(path: Path) -> bool:
    # Skip dirs & non-text files
    if any(part.lower() in SKIP_DIRS for part in path.parts):
        return True
    if path.suffix.lower() not in TEXT_EXTS:
        return True
    return False

def text_splitter(chunk_size=1000, chunk_overlap=200):
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

def make_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)

def make_llm(model_name: str | None = None, temperature: float = TEMP, callbacks: Optional[list]=None):
    # model_kwargs are passed through to Ollama
    return ChatOllama(
        model=(model_name or DEFAULT_LLM).strip(),
        base_url=OLLAMA_URL,
        temperature=temperature,
        callbacks=callbacks or [],
        model_kwargs={
            "top_p": TOP_P,
            "num_predict": NUM_PREDICT,
            "keep_alive": KEEP_ALIVE,
            "num_thread": NUM_THREAD,
        },
    )

def project_path(project_key: str) -> Path:
    return VECTOR_DIR / project_key

def faiss_exists(p: Path) -> bool:
    return p.exists() and any(p.iterdir())

def memory_for(project_key: str) -> ConversationBufferWindowMemory:
    if project_key not in _MEMORY:
        _MEMORY[project_key] = ConversationBufferWindowMemory(
            memory_key="chat_history",
            k=4,  # last 4 exchanges -> smaller prompt
            return_messages=True
        )
    return _MEMORY[project_key]

def docs_manifest_path(project_key: str) -> Path:
    return project_path(project_key) / DOCS_JSONL

def save_docs_jsonl(project_key: str, docs: List[Document]) -> None:
    dest = project_path(project_key)
    dest.mkdir(parents=True, exist_ok=True)
    out = docs_manifest_path(project_key)
    with out.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"page_content": d.page_content, "metadata": d.metadata}, ensure_ascii=False) + "\n")

def read_docs_jsonl(project_key: str) -> List[Document]:
    path = docs_manifest_path(project_key)
    if not path.exists():
        return []
    docs: List[Document] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            docs.append(Document(page_content=obj["page_content"], metadata=obj.get("metadata") or {}))
    return docs

def ensure_vector_loaded(project_key: str, embeddings) -> FAISS:
    # In-memory → disk → build from docs.jsonl → 404
    if project_key in _VS_CACHE:
        return _VS_CACHE[project_key]

    p = project_path(project_key)
    if faiss_exists(p):
        vs = FAISS.load_local(str(p), embeddings, allow_dangerous_deserialization=True)
        _VS_CACHE[project_key] = vs
        return vs

    docs = read_docs_jsonl(project_key)
    if docs:
        vs = FAISS.from_documents(docs, embeddings)
        vs.save_local(str(p))
        _VS_CACHE[project_key] = vs
        return vs

    raise HTTPException(status_code=404, detail=f"Nothing indexed for '{project_key}'. Run /ingest first.")

def new_cid() -> str:
    return uuid.uuid4().hex

def now_ms() -> int:
    return int(time.time() * 1000)

# ---------- Schemas ----------
class ChatIn(BaseModel):
    message: str
    model: Optional[str] = None
    project: Optional[str] = None
    trace: bool = True

class ChatOut(BaseModel):
    reply: str

class IngestIn(BaseModel):
    root_path: str
    include: Optional[List[str]] = None
    exclude: Optional[List[str]] = None
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_files: int = 200
    max_file_bytes: int = 2_000_000

class IngestOut(BaseModel):
    project_key: str
    files_indexed: int
    chunks_indexed: int
    errors: List[str] = []

# ---------- Endpoints ----------
@app.get("/health")
async def health():
    return {"ok": True}

@app.post("/ingest", response_model=IngestOut)
async def ingest(req: IngestIn):
    """
    Scan + chunk → write docs.jsonl.
    Also prebuild FAISS so first chat is fast.
    """
    root = Path(req.root_path)
    if not root.exists() or not root.is_dir():
        raise HTTPException(status_code=400, detail=f"Invalid root path: {req.root_path}")

    project_key = root.name
    dest = project_path(project_key)

    # Reset project dir (keep only fresh artifacts)
    if dest.exists():
        # Remove old files (not removing the directory itself)
        for x in sorted(dest.glob("**/*"), reverse=True):
            try:
                x.unlink()
            except IsADirectoryError:
                pass
    dest.mkdir(parents=True, exist_ok=True)

    splitter = text_splitter(req.chunk_size, req.chunk_overlap)

    docs: List[Document] = []
    files_indexed = 0
    chunks_indexed = 0
    errors: List[str] = []

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if should_skip(p):
            continue
        if req.include and not any(p.match(pat) for pat in req.include):
            continue
        if req.exclude and any(p.match(pat) for pat in req.exclude):
            continue
        if files_indexed >= req.max_files:
            errors.append(f"Stopped after max_files={req.max_files}.")
            break
        try:
            st = p.stat()
            if st.st_size > req.max_file_bytes:
                errors.append(f"Skip large file (> {req.max_file_bytes} bytes): {p}")
                continue
        except Exception as e:
            errors.append(f"stat failed for {p}: {e}")
            continue

        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            errors.append(f"read failed for {p}: {e}")
            continue

        files_indexed += 1
        chunks = splitter.split_text(text)
        if not chunks:
            continue
        for ch in chunks:
            docs.append(Document(page_content=ch, metadata={"source": str(p)}))
        chunks_indexed += len(chunks)

    save_docs_jsonl(project_key, docs or [])

    # Prebuild FAISS now (faster first chat)
    _VS_CACHE.pop(project_key, None)
    if docs:
        try:
            embeddings = make_embeddings()
            vs = FAISS.from_documents(docs, embeddings)
            vs.save_local(str(dest))
            _VS_CACHE[project_key] = vs
        except Exception as e:
            errors.append(f"FAISS prebuild failed (will try lazy on chat): {e}")

    return IngestOut(
        project_key=project_key,
        files_indexed=files_indexed,
        chunks_indexed=chunks_indexed,
        errors=errors if docs else (errors or ["No documents found."])
    )

@app.post("/chat", response_model=ChatOut)
async def chat(req: ChatIn):
    """Non-streaming chat (direct LLM or RAG)."""
    llm_model = (req.model or DEFAULT_LLM).strip()

    # Direct mode
    if not req.project:
        try:
            assert _HTTPX is not None
            r = await _HTTPX.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": llm_model,
                    "messages": [
                        {"role": "system", "content": CODEX_SYSTEM},
                        {"role": "user", "content": req.message},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": TEMP,
                        "top_p": TOP_P,
                        "num_predict": NUM_PREDICT,
                        "keep_alive": KEEP_ALIVE,
                        "num_thread": NUM_THREAD,
                    },
                },
            )
            r.raise_for_status()
            data = r.json()
            print(data)
            reply = (data.get("message") or {}).get("content") or ""
            return ChatOut(reply=reply.strip())
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    # RAG mode
    try:
        embeddings = make_embeddings()
        vs = ensure_vector_loaded(req.project, embeddings)
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vector load/build failed: {e}")

    retriever = vs.as_retriever(search_type="mmr", search_kwargs={"k": 3, "fetch_k": 15})
    llm = make_llm(llm_model, temperature=TEMP)
    memory = memory_for(req.project)

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=False,
        verbose=False,
        combine_docs_chain_kwargs={"prompt": RAG_QA_PROMPT},
    )

    try:
        result = chain.invoke({"question": req.message})
        answer = (result.get("answer") or "").strip()
        return ChatOut(reply=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG chat failed: {e}")

# --------- Streaming endpoint (SSE-compatible) ---------
@app.post("/chat_stream")
async def chat_stream(req: ChatIn):
    async def event_gen() -> AsyncIterator[bytes]:
        llm_model = (req.model or DEFAULT_LLM).strip()
        trace_flag = bool(getattr(req, "trace", False))

        cid = new_cid() if trace_flag else None

        def sse_bytes(obj: dict) -> bytes:
            return f"data:{json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")

        async def send(obj: dict):
            await queue.put(sse_bytes(obj))

        queue: asyncio.Queue[bytes] = asyncio.Queue()
        tracer = TraceEmitter(send, cid) if trace_flag else None

        async def producer():
            try:
                mode = "direct" if not req.project else "rag"
                if trace_flag:
                    await tracer.start({"mode": mode, "llm": llm_model, "project": req.project})

                # -------- Direct LLM mode --------
                if not req.project:
                    if trace_flag:
                        await tracer.prompt(
                            model=llm_model,
                            options={"temperature": TEMP, "top_p": TOP_P, "num_predict": NUM_PREDICT},
                            system_preview=CODEX_SYSTEM[:400],
                            user_preview=req.message[:400],
                        )

                    prompt_eval_count = eval_count = eval_duration = None
                    first_token_ms = None
                    t_start = now_ms()

                    assert _HTTPX is not None
                    # Try /api/chat
                    try:
                        async with _HTTPX.stream(
                            "POST",
                            f"{OLLAMA_URL}/api/chat",
                            json={
                                "model": llm_model,
                                "messages": [
                                    {"role": "system", "content": CODEX_SYSTEM},
                                    {"role": "user", "content": req.message},
                                ],
                                "stream": True,
                                "options": {
                                    "temperature": TEMP,
                                    "top_p": TOP_P,
                                    "num_predict": NUM_PREDICT,
                                    "keep_alive": KEEP_ALIVE,
                                    "num_thread": NUM_THREAD,
                                },
                            },
                        ) as resp:
                            if resp.status_code == 404:
                                raise httpx.HTTPStatusError("404", request=resp.request, response=resp)
                            resp.raise_for_status()
                            async for line in resp.aiter_lines():
                                if not line:
                                    continue
                                try:
                                    obj = json.loads(line)
                                except Exception:
                                    continue
                                if "message" in obj and obj["message"] and "content" in obj["message"]:
                                    if first_token_ms is None:
                                        first_token_ms = now_ms() - t_start
                                    await send({"type": "token", "text": obj["message"]["content"], "cid": cid})
                                if "prompt_eval_count" in obj: prompt_eval_count = obj.get("prompt_eval_count")
                                if "eval_count" in obj: eval_count = obj.get("eval_count")
                                if "eval_duration" in obj: eval_duration = obj.get("eval_duration")
                                if obj.get("done"): break
                    except httpx.HTTPStatusError as e:
                        if getattr(e, "response", None) and e.response.status_code == 404:
                            # Fallback: /api/generate
                            prompt = f"{CODEX_SYSTEM}\n\nUser: {req.message}\nAssistant:"
                            async with _HTTPX.stream(
                                "POST",
                                f"{OLLAMA_URL}/api/generate",
                                json={
                                    "model": llm_model,
                                    "prompt": prompt,
                                    "stream": True,
                                    "options": {
                                        "temperature": TEMP,
                                        "top_p": TOP_P,
                                        "num_predict": NUM_PREDICT,
                                        "keep_alive": KEEP_ALIVE,
                                        "num_thread": NUM_THREAD,
                                    },
                                },
                            ) as resp2:
                                resp2.raise_for_status()
                                async for line in resp2.aiter_lines():
                                    if not line:
                                        continue
                                    try:
                                        obj = json.loads(line)
                                    except Exception:
                                        continue
                                    if "response" in obj:
                                        if first_token_ms is None:
                                            first_token_ms = now_ms() - t_start
                                        await send({"type": "token", "text": obj["response"], "cid": cid})
                                    if obj.get("done"):
                                        break
                        else:
                            raise

                    if trace_flag:
                        await tracer.metrics(
                            ollama_prompt_eval_count=prompt_eval_count,
                            ollama_eval_count=eval_count,
                            ollama_eval_duration=eval_duration,
                            first_token_ms=first_token_ms,
                        )
                        await tracer.approach("Generated directly with Codex-style system prompt (no retrieval).")

                    await send({"type": "done", "cid": cid})
                    if trace_flag:
                        await tracer.done()
                    return

                # -------- RAG mode --------
                try:
                    embeddings = make_embeddings()
                    t0 = now_ms()
                    vs = ensure_vector_loaded(req.project, embeddings)
                    vector_load_ms = now_ms() - t0
                except Exception as e:
                    await send({"type": "error", "message": f"Vector load/build failed: {str(e)}"})
                    return

                retriever = vs.as_retriever(search_type="mmr", search_kwargs={"k": 3, "fetch_k": 15})

                # Retrieval preview
                if trace_flag:
                    try:
                        docs = retriever.get_relevant_documents(req.message)
                        await tracer.retrieval([
                            {"source": d.metadata.get("source", ""), "score": getattr(d, "score", None)}
                            for d in docs
                        ])
                    except Exception:
                        await tracer.retrieval([])

                if trace_flag:
                    await tracer.prompt(
                        model=llm_model,
                        options={"temperature": TEMP},
                        system_preview=(CODEX_SYSTEM + "\n\n[RAG w/ context]").strip()[:400],
                        user_preview=req.message[:400],
                    )

                # Stream LLM via LangChain with async callback
                aiter = AsyncIteratorCallbackHandler()
                llm = make_llm(llm_model, temperature=TEMP, callbacks=[aiter])
                memory = memory_for(req.project)
                chain = ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=retriever,
                    memory=memory,
                    return_source_documents=False,
                    verbose=False,
                    combine_docs_chain_kwargs={"prompt": RAG_QA_PROMPT},
                )

                async def run_chain():
                    try:
                        await chain.ainvoke({"question": req.message})
                    finally:
                        await aiter.done()

                task = asyncio.create_task(run_chain())

                async for token in aiter.aiter():
                    await send({"type": "token", "text": token, "cid": cid})

                if trace_flag:
                    await tracer.metrics(vector_load_ms=vector_load_ms)
                    await tracer.approach("Retrieved top-k (MMR k=3), stuffed into Codex-style QA prompt, then generated the answer.")

                await send({"type": "done", "cid": cid})
                if trace_flag:
                    await tracer.done()

            except Exception as e:
                await send({"type": "error", "message": str(e), "cid": cid})

        prod = asyncio.create_task(producer())
        while True:
            item = await queue.get()
            yield item
            if prod.done() and queue.empty():
                break

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

# --- Trace/CID helpers ---
class TraceEmitter:
    def __init__(self, send, cid: str):
        self.send = send
        self.cid = cid
        self.t0 = now_ms()

    async def start(self, payload: dict):
        await self.send({"type": "trace:start", "cid": self.cid, **payload})

    async def retrieval(self, items: list):
        await self.send({"type": "trace:retrieval", "cid": self.cid, "items": items})

    async def prompt(self, model: str, options: dict, system_preview: str, user_preview: str):
        await self.send({
            "type": "trace:prompt",
            "cid": self.cid,
            "model": model,
            "options": options,
            "system_msg_preview": system_preview[:400],
            "user_msg_preview": user_preview[:400],
        })

    async def metrics(self, **kv):
        await self.send({"type": "trace:metrics", "cid": self.cid, **kv})

    async def approach(self, summary: str):
        await self.send({"type": "trace:approach", "cid": self.cid, "summary": summary})

    async def done(self):
        await self.send({"type": "trace:done", "cid": self.cid, "total_ms": now_ms() - self.t0})

# ---------- Trace test (for the UI) ----------
def _sse(obj: dict) -> bytes:
    return f"data:{json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")

def _cid() -> str:
    return uuid.uuid4().hex

@app.post("/trace_test")
async def trace_test(req: ChatIn):
    async def gen():
        trace_flag = bool(getattr(req, "trace", False))
        cid = _cid() if trace_flag else None
        t0 = time.time()

        if trace_flag:
            yield _sse({"type":"trace:start","cid":cid,"mode":"direct","llm":"fake-llm:test","project":req.project})

        if trace_flag:
            yield _sse({"type":"trace:prompt","cid":cid,"model":"fake-llm:test","options":{"temperature":TEMP},
                        "system_msg_preview": CODEX_SYSTEM[:120],
                        "user_msg_preview": req.message})

        if trace_flag:
            yield _sse({"type":"trace:retrieval","cid":cid,"items":[
                {"source":"C:/repo/README.md","score":0.83},
                {"source":"C:/repo/src/app.py","score":0.79},
            ]})

        for tok in ["Hello","!"," ","This"," ","is"," ","a"," ","trace"," ","test","."]:
            await asyncio.sleep(0.12)
            yield _sse({"type":"token","cid":cid,"text":tok})

        if trace_flag:
            yield _sse({"type":"trace:metrics","cid":cid,"vector_load_ms":42,"ollama_eval_count":128})
            yield _sse({"type":"trace:approach","cid":cid,"summary":"Simulated run with Codex-style behavior."})
            yield _sse({"type":"trace:done","cid":cid,"total_ms":int((time.time()-t0)*1000)})

        yield _sse({"type":"done","cid":cid})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

# ---------- Static (front-end) ----------
import subprocess
from fastapi import Body

class TerminalIn(BaseModel):
    command: str

class TerminalOut(BaseModel):
    stdout: str
    stderr: str
    returncode: int

@app.post("/terminal", response_model=TerminalOut)
async def run_terminal(req: TerminalIn):
    """Run a shell command and return output."""
    try:
        proc = subprocess.run(
            req.command,
            shell=True,            # ⚠️ dangerous if not sandboxed
            capture_output=True,
            text=True,
            timeout=30             # prevent hangs
        )
        return TerminalOut(
            stdout=proc.stdout,
            stderr=proc.stderr,
            returncode=proc.returncode,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="Command timed out")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
class FilePreview(BaseModel):
    path: str
    bytes: int
    chunks: int
    reason: Optional[str] = None   # why skipped or any note

class IngestPlanOut(BaseModel):
    project_key: str
    selected: List[FilePreview]
    skipped: List[FilePreview]
    files_considered: int
    files_selected: int
    chunks_estimated: int
    errors: List[str] = []

@app.post("/ingest_plan", response_model=IngestPlanOut)
async def ingest_plan(req: IngestIn):
    """
    Dry-run: list which files would be ingested, which would be skipped, and estimate chunk counts.
    Does NOT write docs.jsonl or FAISS.
    """
    root = Path(req.root_path)
    if not root.exists() or not root.is_dir():
        raise HTTPException(status_code=400, detail=f"Invalid root path: {req.root_path}")

    project_key = root.name
    splitter = text_splitter(req.chunk_size, req.chunk_overlap)

    selected: List[FilePreview] = []
    skipped:  List[FilePreview] = []
    errors:   List[str] = []
    files_considered = 0
    files_selected   = 0
    chunks_estimated = 0

    def _match_any(p: Path, globs: Optional[List[str]]) -> bool:
        if not globs:
            return True
        # Path.match is relative to path; use string form
        sp = str(p)
        return any(Path(sp).match(g) for g in globs)

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        files_considered += 1

        # directory / extension filter
        if any(part.lower() in SKIP_DIRS for part in p.parts):
            try:
                size = p.stat().st_size
            except Exception:
                size = 0
            skipped.append(FilePreview(path=str(p), bytes=size, chunks=0, reason="skip:dir"))
            continue
        if p.suffix.lower() not in TEXT_EXTS:
            try:
                size = p.stat().st_size
            except Exception:
                size = 0
            skipped.append(FilePreview(path=str(p), bytes=size, chunks=0, reason="skip:ext"))
            continue

        # include/exclude globs
        if req.include and not _match_any(p, req.include):
            try:
                size = p.stat().st_size
            except Exception:
                size = 0
            skipped.append(FilePreview(path=str(p), bytes=size, chunks=0, reason="skip:include_mismatch"))
            continue
        if req.exclude and _match_any(p, req.exclude):
            try:
                size = p.stat().st_size
            except Exception:
                size = 0
            skipped.append(FilePreview(path=str(p), bytes=size, chunks=0, reason="skip:exclude_match"))
            continue

        # size guard
        try:
            stt = p.stat()
            if stt.st_size > req.max_file_bytes:
                skipped.append(FilePreview(path=str(p), bytes=stt.st_size, chunks=0, reason="skip:size"))
                continue
        except Exception as e:
            errors.append(f"stat failed for {p}: {e}")
            skipped.append(FilePreview(path=str(p), bytes=0, chunks=0, reason="skip:stat_error"))
            continue

        # try read and chunk estimate
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            errors.append(f"read failed for {p}: {e}")
            skipped.append(FilePreview(path=str(p), bytes=stt.st_size if 'stt' in locals() else 0, chunks=0, reason="skip:read_error"))
            continue

        chunks = splitter.split_text(text)
        c = len(chunks)
        selected.append(FilePreview(path=str(p), bytes=stt.st_size, chunks=c))
        files_selected += 1
        chunks_estimated += c

        if files_selected >= req.max_files:
            errors.append(f"Stopped after max_files={req.max_files}.")
            break

    return IngestPlanOut(
        project_key=project_key,
        selected=selected,
        skipped=skipped,
        files_considered=files_considered,
        files_selected=files_selected,
        chunks_estimated=chunks_estimated,
        errors=errors,
    )


# ---------- Apply unified diff (git-style) ----------
class ApplyPatchIn(BaseModel):
    patch: str                 # unified diff text
    dry_run: bool = False      # if True, --check only
    strip_fences: bool = True  # remove ``` diff fences if model added them

class ApplyPatchOut(BaseModel):
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    mode: str = "git-apply"

def _strip_code_fences(txt: str) -> str:
    if not txt:
        return txt
    # remove ```...``` fences if present
    m = re.search(r"```(?:diff|patch)?\s*(.*?)```", txt, flags=re.S|re.I)
    return m.group(1) if m else txt

@app.post("/apply_patch", response_model=ApplyPatchOut)
async def apply_patch(req: ApplyPatchIn):
    patch_text = req.patch
    if req.strip_fences:
        patch_text = _strip_code_fences(patch_text)
    # normalize newlines
    patch_text = patch_text.replace("\r\n", "\n")

    # write to temp file
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".patch", encoding="utf-8") as tf:
        tf.write(patch_text)
        patch_path = tf.name

    try:
        cmd = ["git", "apply", "--unsafe-paths", "--whitespace=nowarn"]
        if req.dry_run:
            cmd.append("--check")
        cmd.append(patch_path)
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60, shell=False
        )
        return ApplyPatchOut(
            ok=(proc.returncode == 0),
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    except FileNotFoundError:
        # git not installed
        raise HTTPException(status_code=500, detail="git not found. Install Git or apply patch manually.")
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="git apply timed out")
    finally:
        try:
            os.remove(patch_path)
        except Exception:
            pass

app.mount("/", StaticFiles(directory="static", html=True), name="static")

# streamlit_app.py
import os
import json
import time
import httpx
import pathlib
import streamlit as st
from typing import Iterator, Dict, Any, Optional, List, Tuple
import re
st.set_page_config(page_title="Codex-style Chat (Streamlit)", page_icon="💬", layout="wide")

# ---------- Config ----------
DEFAULT_BACKEND = st.secrets.get("BACKEND_URL", "http://127.0.0.1:8000")
st.session_state.setdefault("messages", [])        # [{role, content, project, trace, model}]
st.session_state.setdefault("project", None)
st.session_state.setdefault("model", "llama3.1:8b")
st.session_state.setdefault("trace", True)
st.session_state.setdefault("upload_session_dir", None)  # local folder for uploads in this run

# ---------- Helpers ----------
def backend_url() -> str:
    return st.session_state.get("backend_url") or DEFAULT_BACKEND

def _iter_sse(client: httpx.Client, method: str, url: str, json_payload: Dict[str, Any]):
    """Yield decoded SSE 'data:' lines as bytes/str from httpx stream."""
    with client.stream(method, url, json=json_payload) as resp:
        resp.raise_for_status()
        for raw in resp.iter_lines():
            if not raw:
                continue
            if isinstance(raw, (bytes, bytearray)):
                try:
                    raw = raw.decode("utf-8", errors="ignore")
                except Exception:
                    continue
            if raw.startswith("data:"):
                yield raw[len("data:"):]

def sse_stream_chat(payload: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """
    POST /chat_stream with SSE response.
    Yields parsed dicts like {"type":"token","text":"..."} or {"type":"done"}.
    """
    url = f"{backend_url()}/chat_stream"
    with httpx.Client(timeout=None) as client:
        for data in _iter_sse(client, "POST", url, payload):
            try:
                yield json.loads(data)
            except Exception:
                continue

def send_nonstream_chat(message: str, model: str, project: Optional[str], trace: bool) -> str:
    url = f"{backend_url()}/chat"
    r = httpx.post(url, json={"message": message, "model": model, "project": project, "trace": trace}, timeout=120)
    r.raise_for_status()
    return r.json().get("reply", "")

def ingest_project(root_path: str, include=None, exclude=None, chunk_size=1000, chunk_overlap=200,
                   max_files=200, max_file_bytes=2_000_000) -> Dict[str, Any]:
    url = f"{backend_url()}/ingest"
    r = httpx.post(url, json={
        "root_path": root_path,
        "include": include or None,
        "exclude": exclude or None,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
        "max_files": int(max_files),
        "max_file_bytes": int(max_file_bytes)
    }, timeout=None)
    r.raise_for_status()
    return r.json()

def ingest_plan_api(root_path: str, include=None, exclude=None, chunk_size=1000, chunk_overlap=200,
                    max_files=200, max_file_bytes=2_000_000) -> Dict[str, Any]:
    """
    Calls optional /ingest_plan (dry-run). If the server doesn't have it, raises for caller to handle.
    """
    url = f"{backend_url()}/ingest_plan"
    r = httpx.post(url, json={
        "root_path": root_path,
        "include": include or None,
        "exclude": exclude or None,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
        "max_files": int(max_files),
        "max_file_bytes": int(max_file_bytes)
    }, timeout=120)
    r.raise_for_status()
    return r.json()

def health_check() -> Dict[str, Any]:
    url = f"{backend_url()}/health"
    r = httpx.get(url, timeout=10)
    r.raise_for_status()
    return r.json()
st.divider()
st.header("🧩 Diff patch (generate & apply)")

# Inputs
target_path = st.text_input("Target file (absolute path)", placeholder=r"C:\Users\HP\fastsapi\kks.py")
instruction = st.text_area("Instruction", value="Fix median() even case and make factorial(0) return 1.", height=100)
colA, colB, colC = st.columns([0.35, 0.35, 0.30])

# State
st.session_state.setdefault("last_diff", "")

with colA:
    if st.button("🤖 Generate diff with AI", use_container_width=True):
        try:
            if not target_path:
                st.error("Enter a file path.")
            else:
                p = normalize_path(target_path)
                text = pathlib.Path(p).read_text(encoding="utf-8", errors="ignore")
                # ask model for unified diff
                lang_hint = (pathlib.Path(p).suffix or "").lstrip(".")
                prompt_msg = build_diff_prompt(str(p), text, instruction, lang_hint)
                diff_txt = send_nonstream_chat(prompt_msg, st.session_state.get("model"), project=None, trace=False)
                # Model might add ``` fences — strip them for display/apply later
                if diff_txt.strip().startswith("```"):
                    diff_txt = diff_txt.strip().strip("`")
                    # crude fence strip: grab inside
                    parts = diff_txt.split("\n", 1)
                    if len(parts) == 2:
                        diff_txt = parts[1]
                st.session_state["last_diff"] = diff_txt.replace("\r\n", "\n")
                st.success("Diff generated. Review below.")
        except Exception as e:
            st.error(f"Generation failed: {e}")

with colB:
    if st.button("🧪 Dry-run apply (check)", use_container_width=True, disabled=not st.session_state.get("last_diff")):
        try:
            url = f"{backend_url()}/apply_patch"
            r = httpx.post(url, json={"patch": st.session_state["last_diff"], "dry_run": True}, timeout=90)
            r.raise_for_status()
            res = r.json()
            (st.success if res.get("ok") else st.error)(f"--check returncode={res['returncode']}")
            with st.expander("stdout/stderr"):
                st.code(res.get("stdout","") or "(no stdout)")
                st.code(res.get("stderr","") or "(no stderr)")
        except Exception as e:
            st.error(f"Dry-run failed: {e}")

with colC:
    if st.button("💾 Apply patch", type="primary", use_container_width=True, disabled=not st.session_state.get("last_diff")):
        try:
            url = f"{backend_url()}/apply_patch"
            r = httpx.post(url, json={"patch": st.session_state["last_diff"], "dry_run": False}, timeout=90)
            r.raise_for_status()
            res = r.json()
            (st.success if res.get("ok") else st.error)(f"apply returncode={res['returncode']}")
            with st.expander("stdout/stderr"):
                st.code(res.get("stdout","") or "(no stdout)")
                st.code(res.get("stderr","") or "(no stderr)")
        except Exception as e:
            st.error(f"Apply failed: {e}")

st.text_area("Unified diff (editable)", value=st.session_state.get("last_diff",""), key="last_diff", height=220)

def trace_test_stream(message: str, trace: bool) -> Iterator[Dict[str, Any]]:
    url = f"{backend_url()}/trace_test"
    with httpx.Client(timeout=None) as client:
        for data in _iter_sse(client, "POST", url, {"message": message, "trace": trace}):
            try:
                yield json.loads(data)
            except Exception:
                continue

# ---------- Local FS helpers (uploads / paths) ----------
def ensure_upload_session_dir() -> str:
    """Create a unique per-run folder to keep uploads organized."""
    if st.session_state.get("upload_session_dir"):
        return st.session_state["upload_session_dir"]
    ts = time.strftime("%Y%m%d-%H%M%S")
    base = pathlib.Path("uploads")
    base.mkdir(parents=True, exist_ok=True)
    session_dir = base / f"session-{ts}"
    session_dir.mkdir(parents=True, exist_ok=True)
    st.session_state["upload_session_dir"] = str(session_dir)
    return st.session_state["upload_session_dir"]

def save_uploaded_files(files: List[st.runtime.uploaded_file_manager.UploadedFile]) -> Tuple[str, List[str]]:
    """
    Save uploaded files into the per-session upload dir.
    Returns (folder_path, [saved_file_paths]).
    """
    folder = ensure_upload_session_dir()
    saved = []
    for uf in files:
        if not uf:
            continue
        out = pathlib.Path(folder) / uf.name
        with open(out, "wb") as f:
            f.write(uf.getbuffer())
        saved.append(str(out))
    return folder, saved

def normalize_path(p: str) -> pathlib.Path:
    return pathlib.Path(os.path.expanduser(os.path.expandvars(p))).resolve()

def plan_ingest_for_path(path_str: str) -> Tuple[str, Optional[List[str]]]:
    """
    Decide how to call /ingest given a user-supplied path.
    - If it's a file => root = file.parent, include = [file.name]
    - If it's a dir  => root = dir, include = None
    """
    p = normalize_path(path_str)
    if p.is_file():
        return str(p.parent), [p.name]
    elif p.is_dir():
        return str(p), None
    else:
        raise FileNotFoundError(f"Path not found: {p}")

# ---------- Sidebar ----------
with st.sidebar:
    st.title("⚙️ Settings")
    st.text_input("Backend URL", value=DEFAULT_BACKEND, key="backend_url", help="Your FastAPI server root")
    colA, colB = st.columns(2)
    with colA:
        st.text_input("Model", key="model", value=st.session_state["model"])
    with colB:
        st.toggle("Trace", key="trace", value=st.session_state["trace"])
    st.text_input("Project (RAG)", key="project", value=st.session_state["project"], placeholder="leave empty for direct LLM")

    st.divider()
    st.caption("🎯 Ingest (builds docs.jsonl only; FAISS builds on first chat)")

    # ---- Dual input for content (Upload vs Path) ----
mode = st.radio(
    "Choose input method",
    ["📤 Upload file(s)", "🗂️ Use file / folder path"],
    horizontal=False,
)

if mode == "📤 Upload file(s)":
    st.subheader("Upload file(s)")
    st.write("Upload one or more files. They will be saved locally and ingested.")
    uploaded = st.file_uploader(
        "Choose file(s)",
        type=None,
        accept_multiple_files=True,
        key="uploader_widget",
    )
    folder = None
    if uploaded:
        folder, saved_paths = save_uploaded_files(uploaded)
        st.success(f"Saved {len(saved_paths)} file(s) to: {folder}")
        with st.expander("Saved files"):
            for pth in saved_paths:
                st.code(pth)

    # Ingest options
    inc_up = st.text_input("Include patterns (optional, comma-sep)", key="inc_up",
                           placeholder="e.g. **/*.py,**/*.md").strip()
    exc_up = st.text_input("Exclude patterns (optional, comma-sep)", key="exc_up",
                           placeholder="e.g. **/tests/**,**/*.lock").strip()

    c1, c2 = st.columns(2)
    with c1:
        chunk_size_up = st.number_input("Chunk size", 200, 4000, 1000, 50, key="chunk_size_up")
        max_files_up = st.number_input("Max files", 1, 10000, 200, 10, key="max_files_up")
    with c2:
        chunk_overlap_up = st.number_input("Chunk overlap", 0, 1000, 200, 10, key="chunk_overlap_up")
        max_file_bytes_up = st.number_input("Max file bytes", 1024, 50_000_000, 2_000_000, 1024, key="max_file_bytes_up")

    cc1, cc2 = st.columns(2)
    with cc1:
        if st.button("👁️ Preview Ingest Plan", use_container_width=True, key="ingest_preview_upload", disabled=folder is None):
            try:
                res = ingest_plan_api(
                    root_path=folder or ensure_upload_session_dir(),
                    include=[x.strip() for x in inc_up.split(",") if x.strip()] or None,
                    exclude=[x.strip() for x in exc_up.split(",") if x.strip()] or None,
                    chunk_size=int(chunk_size_up),
                    chunk_overlap=int(chunk_overlap_up),
                    max_files=int(max_files_up),
                    max_file_bytes=int(max_file_bytes_up),
                )
                st.success(f"Plan for project '{res['project_key']}' • selected={res['files_selected']} • chunks≈{res['chunks_estimated']}")
                with st.expander("Selected files"):
                    for it in res.get("selected", []):
                        st.write(f"- {it['path']}  ({it['bytes']} bytes, chunks={it['chunks']})")
                with st.expander("Skipped files (with reasons)"):
                    for it in res.get("skipped", []):
                        st.write(f"- {it['path']}  ({it.get('bytes',0)} bytes)  — {it.get('reason','')}")
                if res.get("errors"):
                    with st.expander("Plan notes / errors"):
                        st.code("\n".join(res["errors"]))
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    st.warning("Your server doesn't expose /ingest_plan yet. Add the endpoint to preview.")
                else:
                    st.error(f"Ingest plan failed: {e}")
            except Exception as e:
                st.error(f"Ingest plan failed: {e}")
    with cc2:
        if st.button("🚀 Ingest Uploaded Files", use_container_width=True, key="ingest_upload_btn", disabled=folder is None):
            try:
                payload_inc = [x.strip() for x in inc_up.split(",") if x.strip()] or None
                payload_exc = [x.strip() for x in exc_up.split(",") if x.strip()] or None
                res = ingest_project(
                    root_path=folder or ensure_upload_session_dir(),
                    include=payload_inc,
                    exclude=payload_exc,
                    chunk_size=int(chunk_size_up),
                    chunk_overlap=int(chunk_overlap_up),
                    max_files=int(max_files_up),
                    max_file_bytes=int(max_file_bytes_up),
                )
                st.success(f"Project: {res['project_key']} | Files: {res['files_indexed']} | Chunks: {res['chunks_indexed']}")
                if res.get("errors"):
                    with st.expander("Ingest notes / errors"):
                        st.code("\n".join(res["errors"]))
                st.session_state["project"] = res["project_key"]
            except Exception as e:
                st.error(f"Ingest failed: {e}")

else:  # 🗂️ Use file / folder path
    st.subheader("Use file / folder path")
    ingest_root = st.text_input("File or Folder path", placeholder="e.g. C:/repo/file.md or /home/user/repo", key="path_input")
    inc = st.text_input("Include patterns (glob, comma-sep)", placeholder="optional, e.g. **/*.py,**/*.md", key="inc_path").strip()
    exc = st.text_input("Exclude patterns (glob, comma-sep)", placeholder="optional, e.g. **/tests/**,**/*.lock", key="exc_path").strip()

    c1, c2 = st.columns(2)
    with c1:
        chunk_size = st.number_input("Chunk size", 200, 4000, 1000, 50, key="chunk_size_path")
        max_files = st.number_input("Max files", 1, 10000, 200, 10, key="max_files_path")
    with c2:
        chunk_overlap = st.number_input("Chunk overlap", 0, 1000, 200, 10, key="chunk_overlap_path")
        max_file_bytes = st.number_input("Max file bytes", 1024, 50_000_000, 2_000_000, 1024, key="max_file_bytes_path")

    c3, c4 = st.columns(2)
    with c3:
        if st.button("👁️ Preview Ingest Plan", use_container_width=True, key="ingest_preview_path", disabled=not ingest_root):
            try:
                root_path, include_list = plan_ingest_for_path(ingest_root)
                payload_inc = [x.strip() for x in inc.split(",") if x.strip()] or include_list
                res = ingest_plan_api(
                    root_path=root_path,
                    include=payload_inc,
                    exclude=[x.strip() for x in exc.split(",") if x.strip()] or None,
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                    max_files=int(max_files),
                    max_file_bytes=int(max_file_bytes),
                )
                st.success(f"Plan for project '{res['project_key']}' • selected={res['files_selected']} • chunks≈{res['chunks_estimated']}")
                with st.expander("Selected files"):
                    for it in res.get("selected", []):
                        st.write(f"- {it['path']}  ({it['bytes']} bytes, chunks={it['chunks']})")
                with st.expander("Skipped files (with reasons)"):
                    for it in res.get("skipped", []):
                        st.write(f"- {it['path']}  ({it.get('bytes',0)} bytes)  — {it.get('reason','')}")
                if res.get("errors"):
                    with st.expander("Plan notes / errors"):
                        st.code("\n".join(res["errors"]))
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    st.warning("Your server doesn't expose /ingest_plan yet. Add the endpoint to preview.")
                else:
                    st.error(f"Ingest plan failed: {e}")
            except Exception as e:
                st.error(f"Ingest plan failed: {e}")
    with c4:
        if st.button("🚀 Ingest Path", use_container_width=True, disabled=not ingest_root, key="ingest_path_btn"):
            with st.status("Indexing…", expanded=True) as s:
                try:
                    root_path, include_list = plan_ingest_for_path(ingest_root)
                    payload_inc = [x.strip() for x in inc.split(",") if x.strip()] or include_list
                    payload_exc = [x.strip() for x in exc.split(",") if x.strip()] or None

                    res = ingest_project(
                        root_path=root_path,
                        include=payload_inc,
                        exclude=payload_exc,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                        max_files=int(max_files),
                        max_file_bytes=int(max_file_bytes),
                    )
                    st.success(f"Project: {res['project_key']} | Files: {res['files_indexed']} | Chunks: {res['chunks_indexed']}")
                    if res.get("errors"):
                        with st.expander("Ingest notes / errors"):
                            st.code("\n".join(res["errors"]))
                    st.session_state["project"] = res["project_key"]
                    s.update(label="Indexing complete", state="complete")
                except Exception as e:
                    st.error(f"Ingest failed: {e}")

st.sidebar.divider()
st.sidebar.caption("🧪 Quick Trace Smoke Test")
test_msg = st.sidebar.text_input("Trace test message", value="Say hello and list your steps briefly.")
if st.sidebar.button("Run Trace Test", use_container_width=True):
    with st.chat_message("assistant"):
        payload = {
            "message": test_msg,
            "model": st.session_state.get("model"),
            "project": st.session_state.get("project"),
            "trace": bool(st.session_state.get("trace")),
        }
        # Tabs for answer vs analysis
        tab_ans, tab_trace = st.tabs(["📝 Answer", "🔍 Analysis"])
        ans_spot = tab_ans.empty()

        # Analysis placeholders
        with tab_trace:
            hdr = st.empty()
            m1, m2, m3 = st.columns(3)
            mt_first = m1.empty()
            mt_total = m2.empty()
            mt_tokens = m3.empty()
            rbox = st.container()
            approach_box = st.empty()
            raw_exp = st.expander("Raw trace events")
            raw_box = raw_exp.empty()

        acc: List[str] = []
        events: List[Dict[str, Any]] = []
        run = {"mode":"?", "llm":"?", "project":st.session_state.get("project"),
               "first_token_ms":None, "total_ms":None, "tokens":0}

        for ev in trace_test_stream(test_msg, True):
            events.append(ev)
            t = ev.get("type")

            # Answer stream
            if t == "token":
                acc.append(ev.get("text", ""))
                run["tokens"] += 1
                ans_spot.markdown("".join(acc))

            # Analysis stream
            if t == "trace:start":
                run["mode"] = ev.get("mode", "?")
                run["llm"] = ev.get("llm", "?")
                run["project"] = ev.get("project", run["project"])
                hdr.markdown(f"**Mode:** `{run['mode']}` · **Model:** `{run['llm']}` · **Project:** `{run['project']}`")
            elif t == "trace:prompt":
                with tab_trace:
                    st.caption("Prompt previews")
                    c1, c2 = st.columns(2)
                    with c1:
                        st.code(ev.get("system_msg_preview",""), language="markdown")
                    with c2:
                        st.code(ev.get("user_msg_preview",""), language="markdown")
            elif t == "trace:retrieval":
                with rbox:
                    items = ev.get("items") or []
                    st.caption(f"Retrieval (top-k preview): {len(items)} items")
                    for i, it in enumerate(items, 1):
                        st.write(f"{i}. {it.get('source','')}  (score={it.get('score')})")
            elif t == "trace:metrics":
                # Show whatever fields are present
                m = {k:v for k,v in ev.items() if k not in {"type","cid"}}
                if "first_token_ms" in m:
                    run["first_token_ms"] = m["first_token_ms"]
                mt_first.metric("First token (ms)", value=run["first_token_ms"] or "—")
                mt_tokens.metric("Tokens (streamed)", value=run["tokens"])
                with tab_trace:
                    st.caption("Metrics (latest)")
                    st.json(m)
            elif t == "trace:approach":
                approach_box.info(ev.get("summary",""))
            elif t == "trace:done":
                run["total_ms"] = ev.get("total_ms")
                mt_total.metric("Total time (ms)", value=run["total_ms"] or "—")

            raw_box.json(events)

# ---------- Header / Health ----------
left, right = st.columns([0.75, 0.25])
with left:
    st.title("💬 Codex-style Chat (Streamlit)")
with right:
    try:
        ok = health_check().get("ok")
        st.success("Backend ✓" if ok else "Backend ?")
    except Exception:
        st.error("Backend ✗")

# ---------- Chat History ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------- Chat Input ----------
prompt = st.chat_input("Type your message…")

def append_history(role: str, content: str):
    st.session_state.messages.append({
        "role": role,
        "content": content,
        "project": st.session_state.get("project"),
        "trace": st.session_state.get("trace"),
        "model": st.session_state.get("model")
    })

if prompt:
    append_history("user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        payload = {
            "message": prompt,
            "model": st.session_state.get("model"),
            "project": st.session_state.get("project"),
            "trace": bool(st.session_state.get("trace")),
        }

        # Tabs for streaming answer vs analysis
        tab_ans, tab_trace = st.tabs(["📝 Answer", "🔍 Analysis"])
        ans_spot = tab_ans.empty()

        # Analysis placeholders
        with tab_trace:
            hdr = st.empty()
            m1, m2, m3 = st.columns(3)
            mt_first = m1.empty()
            mt_total = m2.empty()
            mt_tokens = m3.empty()
            rbox = st.container()
            approach_box = st.empty()
            raw_exp = st.expander("Raw trace events")
            raw_box = raw_exp.empty()

        acc: List[str] = []
        events: List[Dict[str, Any]] = []
        run = {"mode":"?", "llm":st.session_state.get("model"), "project":st.session_state.get("project"),
               "first_token_ms":None, "total_ms":None, "tokens":0}

        try:
            for ev in sse_stream_chat(payload):
                events.append(ev)
                t = ev.get("type")

                # Answer
                if t == "token":
                    acc.append(ev.get("text", ""))
                    run["tokens"] += 1
                    ans_spot.markdown("".join(acc))
                elif t == "error":
                    ans_spot.error(ev.get("message", "Unknown error"))

                # Analysis
                if t == "trace:start":
                    run["mode"] = ev.get("mode", "?")
                    run["llm"] = ev.get("llm", run["llm"])
                    run["project"] = ev.get("project", run["project"])
                    hdr.markdown(f"**Mode:** `{run['mode']}` · **Model:** `{run['llm']}` · **Project:** `{run['project']}`")
                elif t == "trace:prompt":
                    with tab_trace:
                        st.caption("Prompt previews")
                        c1, c2 = st.columns(2)
                        with c1:
                            st.code(ev.get("system_msg_preview",""), language="markdown")
                        with c2:
                            st.code(ev.get("user_msg_preview",""), language="markdown")
                elif t == "trace:retrieval":
                    with rbox:
                        items = ev.get("items") or []
                        st.caption(f"Retrieval (top-k preview): {len(items)} items")
                        for i, it in enumerate(items, 1):
                            st.write(f"{i}. {it.get('source','')}  (score={it.get('score')})")
                elif t == "trace:metrics":
                    m = {k:v for k,v in ev.items() if k not in {"type","cid"}}
                    if "first_token_ms" in m:
                        run["first_token_ms"] = m["first_token_ms"]
                    mt_first.metric("First token (ms)", value=run["first_token_ms"] or "—")
                    mt_tokens.metric("Tokens (streamed)", value=run["tokens"])
                    with tab_trace:
                        st.caption("Metrics (latest)")
                        st.json(m)
                elif t == "trace:approach":
                    approach_box.info(ev.get("summary",""))
                elif t == "done":
                    break
                elif t == "trace:done":
                    run["total_ms"] = ev.get("total_ms")

                raw_box.json(events)

            final = "".join(acc).strip()
            if not final:
                # fallback to non-stream if nothing arrived
                final = send_nonstream_chat(prompt,
                                            st.session_state.get("model"),
                                            st.session_state.get("project"),
                                            st.session_state.get("trace"))
            append_history("assistant", final or "…")
            # Also show totals if we have them
            mt_total.metric("Total time (ms)", value=run["total_ms"] or "—")
            ans_spot.markdown(final or "…")

        except Exception as e:
            st.error(f"Chat failed: {e}")
# ---------- Diff helpers ----------
def normalize_path(p: str) -> pathlib.Path:
    return pathlib.Path(os.path.expanduser(os.path.expandvars(p))).resolve()

def build_diff_prompt(path: str, original_text: str, instruction: str, lang_hint: str = "") -> str:
    return (
        "You are a careful code editor. Apply the instruction to the file below and output "
        "ONLY a unified diff (git-style patch). No prose. No code fences.\n\n"
        "Requirements:\n"
        " - Use the exact absolute path in headers (--- and +++).\n"
        " - Include proper hunk headers (e.g., @@ -a,b +c,d @@).\n"
        " - Only include hunks that change code.\n"
        " - If no change is needed, return an empty diff.\n\n"
        f"Instruction:\n{instruction.strip()}\n\n"
        f"Original file ({path}):\n```{lang_hint}\n{original_text}\n```"
    )

def apply_patch_api(patch_text: str, dry_run: bool) -> Dict[str, Any]:
    url = f"{backend_url()}/apply_patch"
    r = httpx.post(url, json={"patch": patch_text, "dry_run": bool(dry_run)}, timeout=120)
    r.raise_for_status()
    return r.json()

def show_patch_result(title: str, res: Dict[str, Any]) -> None:
    (st.success if res.get("ok") else st.error)(f"{title}: returncode={res.get('returncode')}")
    with st.expander(f"{title} stdout/stderr"):
        st.code(res.get("stdout","") or "(no stdout)")
        st.code(res.get("stderr","") or "(no stderr)")

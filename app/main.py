"""
main.py â€” FastAPI Application
Provides REST API endpoints for the Railway RAG Assistant.
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# Force UTF-8 for Windows console (prevents UnicodeEncodeError with emojis)
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except AttributeError:
    pass

import asyncio
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, File, UploadFile, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv  # type: ignore[import-untyped]
# pandas is imported lazily inside load_csv() to avoid loading ~40MB at startup

from app.logger import get_logger
logger = get_logger("app.main")


# Load environment variables before anything else
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

# Heavy imports deferred to first use â€” keeps startup fast so Render detects the port quickly
# (app.rag, app.retriever, app.intent, app.ntes_client, app.pnr_client are imported inside functions)



# --- Pydantic Models ---

class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Natural language question about Indian Railways",
        json_schema_extra={"examples": ["Which trains run between Vijayawada and Hyderabad?"]},
    )
    session_id: str | None = Field(
        default=None,
        description="Optional session identifier to track train context across queries"
    )


class SourceInfo(BaseModel):
    type: str
    relevance_score: float
    train_no: str | None = None
    train_name: str | None = None
    station_code: str | None = None
    station_name: str | None = None
    category: str | None = None
    rule_title: str | None = None


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceInfo]
    num_documents_retrieved: int
    response_time_ms: float = 0.0
    avg_relevance_score: float = 0.0
    llm_model: str = ""
    embedding_model: str = "gemini-embedding-001"


class HealthResponse(BaseModel):
    status: str
    message: str
    version: str
    llm_provider: str = ""
    llm_model: str = ""
    embedding_model: str = "gemini-embedding-001"
    vector_db: str = "ChromaDB"
    total_documents: int = 0
    collections: dict = {}


# --- App Lifecycle ---

# Singleton for the RAG chain (initialized at startup)
rag_chain = None

# Session context memory for tracking the last queried train number
_session_last_train: dict[str, str] = {}
_SESSION_MAX_SIZE = 1000  # max unique sessions to keep in memory

# Conversation memory â€” stores last N Q&A pairs per session for multi-turn chat
_session_history: dict[str, list[dict]] = {}  # {session_key: [{"q": ..., "a": ...}, ...]}
_HISTORY_MAX_TURNS = 5  # keep last 5 exchanges per session

# â”€â”€ Rate Limiter (Phase 3A) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from collections import defaultdict
import time as _time

_rate_limiter: dict[str, list[float]] = defaultdict(list)
RATE_LIMIT_WINDOW = 60    # seconds
RATE_LIMIT_MAX    = 15    # max queries per window per client

def _check_rate_limit(client_ip: str) -> bool:
    """Return True if request is allowed, False if rate limit exceeded."""
    now = _time.time()
    _rate_limiter[client_ip] = [t for t in _rate_limiter[client_ip] if now - t < RATE_LIMIT_WINDOW]
    if len(_rate_limiter[client_ip]) >= RATE_LIMIT_MAX:
        return False
    _rate_limiter[client_ip].append(now)
    # Guard against memory growth from many unique IPs
    if len(_rate_limiter) > 5000:
        oldest_ips = sorted(_rate_limiter, key=lambda ip: _rate_limiter[ip][0] if _rate_limiter[ip] else 0)[:1000]
        for ip in oldest_ips:
            del _rate_limiter[ip]
    return True


# â”€â”€ Answer Post-Validation (Phase 3B) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
import re as _re

def _validate_answer(answer: str, context: str, train_no: str | None) -> list[str]:
    """Flag potential hallucinations in the generated answer."""
    warnings = []
    # Check if answer mentions train numbers not present in context
    # Normalize: strip leading zeros so "07201" matches "7201"
    answer_trains  = set(str(int(t)) for t in _re.findall(r'\b(0?\d{4,5})\b', answer)  if t.isdigit() and int(t) > 0)
    context_trains = set(str(int(t)) for t in _re.findall(r'\b(0?\d{4,5})\b', context) if t.isdigit() and int(t) > 0)
    if train_no:
        context_trains.add(str(int(train_no)) if train_no.isdigit() else train_no)
    for t in answer_trains:
        if t not in context_trains:
            warnings.append(f"[!] Answer mentions train {t} which was not found in retrieved context - possible hallucination.")
    return warnings


# - Friendly Error Messages (Phase 3C) --------------------------------
ERROR_MESSAGES = {
    "rate_limit":  "[!] You're sending queries too fast. Please wait a moment and try again.",
    "api_timeout": "[!] The live data service is temporarily slow. Showing schedule data instead.",
    "no_results":  "[!] I couldn't find specific information for that query. Try rephrasing or adding a train number.",
    "server_error": "[!] Something went wrong on our end. Please try again in a few seconds.",
}


# - Response Cache (Phase 6B) ------------------------------------------
import hashlib

_response_cache: dict[str, dict] = {}
RESPONSE_CACHE_TTL = 600  # 10 minutes
RESPONSE_CACHE_MAX = 200  # max cached entries

def _cache_key(question: str) -> str:
    """Generate a cache key from a normalized question."""
    return hashlib.md5(question.lower().strip().encode()).hexdigest()

def _get_cached_response(question: str) -> dict | None:
    """Return cached response if fresh, else None."""
    key = _cache_key(question)
    entry = _response_cache.get(key)
    if entry and _time.time() - entry["ts"] < RESPONSE_CACHE_TTL:
        return entry
    elif entry:
        del _response_cache[key]  # expired
    return None

def _set_cached_response(question: str, meta: dict, answer: str):
    """Cache a response for STATIC queries only."""
    if len(_response_cache) >= RESPONSE_CACHE_MAX:
        # Evict oldest 50 entries
        sorted_keys = sorted(_response_cache, key=lambda k: _response_cache[k]["ts"])
        for k in sorted_keys[:50]:
            del _response_cache[k]
    key = _cache_key(question)
    _response_cache[key] = {"ts": _time.time(), "meta": meta, "answer": answer}



import threading

_rag_lock = threading.Lock()
_rag_loading = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start a background thread to warm up RAG chain - port opens immediately."""
    logger.info("Railway RAG Assistant -- Starting up (lazy mode)...")
    logger.info("Port will open immediately. RAG chain warms up in background.")
    logger.info("API is live - Swagger UI at /docs")
    # Connect MongoDB Atlas in background (non-blocking)
    from app import mongodb as _mongo
    _mongo.init_async()
    # Kick off background warm-up so first query isn't slow
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, _warmup_rag_chain)
    yield  # App runs here
    logger.info("Shutting down Railway RAG Assistant...")
    global rag_chain
    rag_chain = None


def _warmup_rag_chain():
    """Background thread: pre-load RAG chain so first query is instant."""
    global rag_chain, _rag_loading
    with _rag_lock:
        if rag_chain is not None or _rag_loading:
            return
        _rag_loading = True
    try:
        logger.info("[warmup] Pre-loading RAG chain in background thread...")
        provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        if provider == "gemini":
            from app import key_manager as _km
            api_key, key_idx = _km.get_active_key()

            # ── Auto-recovery: if exhausted state in MongoDB (e.g. from testing),
            #    reset to key[0] so Render cold-starts always succeed.
            if not api_key:
                logger.warning("[warmup] Key manager returned no active key (exhausted state). "
                               "Auto-resetting to key[0] for startup...")
                _km._save_state({
                    "current_key_index": 0,
                    "quota_fail_count": 0,
                    "exhausted_at": None,
                    "key_fail_counts": {},
                })
                _km._ALL_KEYS = []
                api_key, key_idx = _km.get_active_key()

            # ── Last resort: try GOOGLE_API_KEY_00 directly from env
            if not api_key:
                api_key = os.getenv("GOOGLE_API_KEY_00") or os.getenv("GOOGLE_API_KEY", "")
                key_idx = 0
                if api_key:
                    logger.warning("[warmup] Using GOOGLE_API_KEY_00 directly as fallback.")

            if not api_key:
                logger.error("[warmup] No Gemini API keys found in environment. "
                             "Add GOOGLE_API_KEY_00 through _19 to your env vars.")
                return

            os.environ["GOOGLE_API_KEY"] = api_key
            logger.info(f"[warmup] Using key[{key_idx}] for RAG chain init.")

        from app.rag import get_rag_chain
        with _rag_lock:
            rag_chain = get_rag_chain()
        logger.info(f"[warmup] RAG chain ready! Provider: {provider.upper()}")
    except Exception as e:
        logger.error(f"[warmup] Failed to load RAG chain: {e}")
    finally:
        _rag_loading = False


def _ensure_rag_chain():
    """Ensure RAG chain is loaded - waits if background warmup is still running."""
    if rag_chain is not None:
        return
    # If warmup is still in progress, wait for it (up to 120s)
    for _ in range(120):
        import time
        time.sleep(1)
        if rag_chain is not None:
            return
        if not _rag_loading:
            break
    if rag_chain is None:
        # Warmup didn't work, try loading synchronously
        _warmup_rag_chain()
    if rag_chain is None:
        raise RuntimeError("RAG chain could not be initialized. Check GOOGLE_API_KEY.")


# --- FastAPI App ---

app = FastAPI(
    title="Railway RAG Assistant",
    description=(
        "AI-Powered Indian Railway Information Retrieval System using "
        "Retrieval-Augmented Generation (RAG) with LangChain, ChromaDB, "
        "and Google Gemini API."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware (allow all origins for development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
)


from fastapi.staticfiles import StaticFiles
# Mount static web UI files
app.mount("/web", StaticFiles(directory="web"), name="web")


# --- Data Helpers ---

DATA_DIR             = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
DATA_COLLECTIONS_DIR = os.getenv(
    "DATA_COLLECTIONS_DIR",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"),  # fallback to ./data/
)


def load_csv(filename: str, directory: str = None) -> list[dict]:
    """Load a CSV file and return as list of dicts."""
    import pandas as pd  # lazy import - keeps startup RAM low
    base_dir = directory or DATA_DIR
    filepath = os.path.join(base_dir, filename)
    if not os.path.exists(filepath):
        return []
    df = pd.read_csv(filepath, low_memory=False)
    return df.to_dict(orient="records")


def extract_token_text(chunk) -> str:
    """Extract string content from a streaming chunk, handling list-block formats."""
    if not hasattr(chunk, "content"):
        return str(chunk)
    content = chunk.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            elif hasattr(block, "get"):
                try:
                    parts.append(block.get("text", ""))
                except Exception:
                    parts.append(getattr(block, "text", str(block)))
            else:
                parts.append(getattr(block, "text", str(block)))
        return "".join(parts)
    return str(content)


# --- Endpoints ---

@app.get("/", tags=["Health"])
async def root():
    """Welcome + live health check. Returns identical data to /health."""
    return await health()


@app.post("/clear-cache", tags=["Admin"])
async def clear_cache(raw_request: Request):
    """Clear the server-side response cache and session conversation history."""
    client_ip = raw_request.client.host if raw_request.client else "unknown"
    session_id = raw_request.headers.get("X-Session-Id", client_ip)
    session_key = session_id or client_ip

    # Clear response cache (all users - it's a shared static answer cache)
    cache_count = len(_response_cache)
    _response_cache.clear()

    # Clear conversation history for this session only
    history_count = len(_session_history.get(session_key, []))
    if session_key in _session_history:
        _session_history[session_key] = []

    logger.info(f"[CLEAR-CACHE] Session={session_key}: cleared {cache_count} cache entries, {history_count} history turns")
    return {
        "status": "ok",
        "cleared_cache_entries": cache_count,
        "cleared_history_turns": history_count,
        "session": session_key,
    }


@app.get("/health", tags=["Health"])
async def health():
    """Health check endpoint - called by the web UI on load."""
    import chromadb as _chromadb
    _chroma_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
    _cols: dict = {}
    _total: int = 0
    _client = None
    # Use existing retriever client first (avoid double-open conflicts)
    if rag_chain is not None:
        try:
            _client = rag_chain.retriever.client
        except Exception:
            pass
    if _client is None and os.path.exists(_chroma_dir):
        try:
            _client = _chromadb.PersistentClient(path=_chroma_dir)
        except Exception:
            pass
    if _client is not None:
        try:
            for _c in _client.list_collections():
                _n = _client.get_collection(_c.name).count()
                _cols[_c.name] = _n
                _total += _n
        except Exception:
            pass
    _embed     = "gemini-embedding-001"
    _provider  = os.getenv("LLM_PROVIDER", "gemini")
    if _provider == "lmstudio":
        _model = os.getenv("LOCAL_MODEL_NAME", "local-model")
    elif _provider == "openrouter":
        _model = os.getenv("OPENROUTER_MODEL", "stealth/ox-alpha")
    else:  # gemini (default)
        _model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
    return {
        "status": "ok",
        "message": f"LLM: {_provider.upper()} | {_total} docs across {len(_cols)} collections",
        "version": "1.0.0",
        "llm_provider": _provider.upper(),
        "llm_model": _model,
        "embedding_model": _embed,
        "vector_db": "ChromaDB",
        "total_documents": _total,
        "collections": _cols,
    }


@app.get("/api/health", tags=["Health"])
async def api_health():
    """
    Detailed system health check - probes each service individually.

    Returns per-service status:
      - chromadb    : online | offline
      - gemini_api  : connected | missing_key
      - openrouter  : connected | missing_key | not_configured
      - rapidapi    : configured | not_configured
      - rag_chain   : ready | warming_up
      - overall     : healthy | degraded | offline
    """
    services: dict = {}

    # -- 1. ChromaDB ----------------------------------------------------------
    try:
        import chromadb as _chromadb
        _chroma_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
        if rag_chain is not None:
            _c = rag_chain.retriever.client
            _c.list_collections()           # lightweight ping
            services["chromadb"] = "online"
        elif os.path.exists(_chroma_dir):
            _c = _chromadb.PersistentClient(path=_chroma_dir)
            _c.list_collections()
            services["chromadb"] = "online"
        else:
            services["chromadb"] = "offline"
    except Exception:
        services["chromadb"] = "offline"

    # -- 2. Gemini API key ----------------------------------------------------─
    _google_key = os.getenv("GOOGLE_API_KEY", "")
    if _google_key and len(_google_key) > 10:
        services["gemini_api"] = "connected"
    else:
        services["gemini_api"] = "missing_key"

    # -- 3. OpenRouter --------------------------------------------------------─
    _provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    _or_key   = os.getenv("OPENROUTER_API_KEY", "")
    if _provider == "openrouter":
        services["openrouter"] = "connected" if (_or_key and len(_or_key) > 10) else "missing_key"
    elif _or_key and len(_or_key) > 10:
        services["openrouter"] = "configured"       # key present but not active provider
    else:
        services["openrouter"] = "not_configured"

    # -- 4. RapidAPI (live train data on cloud) --------------------------------
    _rapid_key = os.getenv("RAPIDAPI_KEY", "")
    services["rapidapi"] = "configured" if (_rapid_key and len(_rapid_key) > 5) else "not_configured"

    # -- 5. RAG Chain
    services["rag_chain"] = "ready" if rag_chain is not None else "warming_up"

    # -- 6. MongoDB Atlas
    try:
        from app import mongodb as _mongo
        services["mongodb"] = _mongo.get_status()
    except Exception:
        services["mongodb"] = "not_configured"

    # -- 7. Overall status
    critical_ok = (
        services["chromadb"] == "online"
        and services["gemini_api"] == "connected"
        and services["rag_chain"] == "ready"
    )
    overall = "healthy" if critical_ok else (
        "degraded" if services["chromadb"] == "online" else "offline"
    )

    return {
        "status": overall,
        "services": services,
        "active_llm": _provider.upper(),
        "message": "System Operational" if overall == "healthy" else "Some services degraded",
    }


@app.post("/ask", response_model=AnswerResponse, tags=["RAG"])
async def ask_question(request: QuestionRequest):
    """
    Main RAG query endpoint.

    Send a natural language question about Indian Railways and get an
    AI-generated answer backed by retrieved documents.

    **Example questions:**
    - Which trains run between Vijayawada and Hyderabad?
    - Tell me about train 12727.
    - Which station comes after Eluru?
    - Show trains stopping at Rajahmundry.
    - What are the cancellation charges for AC tickets?
    - What is the luggage allowance for Sleeper class?
    - What are the responsibilities of a TTE?
    """
    try:
        _ensure_rag_chain()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    try:
        import time
        t0 = time.time()
        result = rag_chain.invoke(request.question)
        elapsed_ms = round((time.time() - t0) * 1000, 1)

        # Compute avg relevance score from sources
        scores = [s["relevance_score"] for s in result.get("sources", []) if isinstance(s.get("relevance_score"), (int, float))]
        avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0

        return AnswerResponse(
            **result,
            response_time_ms=elapsed_ms,
            avg_relevance_score=avg_score,
            llm_model=os.getenv("GEMINI_MODEL", os.getenv("LOCAL_MODEL_NAME", "gemini-3.6-flash")),
            embedding_model="gemini-embedding-001",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing question: {str(e)}",
        )


@app.post("/ask/stream", tags=["RAG"])
async def ask_question_stream(request: QuestionRequest):
    """
    Streaming RAG endpoint - returns answer token-by-token via Server-Sent Events.
    Connect with EventSource in the browser for real-time word-by-word output.
    """
    from fastapi.responses import StreamingResponse
    import json, time

    try:
        _ensure_rag_chain()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    async def event_stream():
        try:
            t0 = time.time()

            # Step 1: Retrieve docs
            docs = rag_chain.retriever.retrieve(request.question)

            # Send sources immediately (before LLM starts)
            from app.rag import get_sources, smart_format_docs
            sources = get_sources(docs)
            scores  = [s["relevance_score"] for s in sources if isinstance(s.get("relevance_score"), (int, float))]
            avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0

            meta = {
                "type": "meta",
                "num_documents_retrieved": len(docs),
                "avg_relevance_score": avg_score,
                "sources": sources,
                "llm_model": os.getenv("GEMINI_MODEL", os.getenv("LOCAL_MODEL_NAME", "gemini-3.6-flash")),
                "embedding_model": "gemini-embedding-001",
            }
            yield f"data: {json.dumps(meta)}\n\n"

            # Step 2: Stream LLM tokens
            from app.rag import SYSTEM_PROMPT, HUMAN_PROMPT
            from langchain_core.prompts import ChatPromptTemplate
            context = smart_format_docs(docs, query=request.question, intent="STATIC")
            prompt  = ChatPromptTemplate.from_messages([
                ("system", SYSTEM_PROMPT),
                ("human",  HUMAN_PROMPT),
            ])
            chain = prompt | rag_chain.llm

            full_answer = ""
            async for chunk in chain.astream({"context": context, "question": request.question}):
                token = extract_token_text(chunk)
                full_answer += token
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"

            # Step 3: Send done event
            elapsed_ms = round((time.time() - t0) * 1000, 1)
            yield f"data: {json.dumps({'type': 'done', 'response_time_ms': elapsed_ms})}\n\n"

        except Exception as e:
            safe_err = str(e).encode('ascii', errors='replace').decode('ascii')
            yield f"data: {json.dumps({'type': 'error', 'message': safe_err})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/ask/smart", tags=["RAG"])
async def ask_question_smart(request: QuestionRequest, raw_request: Request):
    """
    Intelligent intent-routed RAG endpoint.
    Classifies the user's question first:
      - STATIC: Prefer exact PostgreSQL timetables, otherwise search ChromaDB.
      - LIVE: Fetches real-time status from NTES, queries LLM.
      - HYBRID: Fetches both NTES status and ChromaDB docs, merges them, queries LLM.
    Streams the output token-by-token.
    """
    from fastapi.responses import StreamingResponse
    import json, time
    import time as _time_mod
    from app.intent import classify_intent
    from app.ntes_client import get_train_running_status, format_live_status_for_llm
    from app.pnr_client import get_pnr_status, format_pnr_status_for_llm
    from app import key_manager as _km

    from app.timetable import lookup, valid_docs, valid_live

    # Get session key (fallback to client IP)
    client_ip = raw_request.client.host if raw_request.client else "unknown"
    session_key = request.session_id or client_ip

    async def event_stream():
        try:
            t0 = time.time()
            question = request.question

            # Rate limit check (Phase 3A)
            if not _check_rate_limit(client_ip):
                meta = {"type": "meta", "intent": "RATE_LIMITED", "confidence": 1.0, "train_no": None, "num_documents_retrieved": 0, "avg_relevance_score": 0.0, "sources": [], "warnings": [], "llm_model": "", "embedding_model": ""}
                yield f"data: {json.dumps(meta)}\n\n"
                yield f"data: {json.dumps({'type': 'token', 'token': ERROR_MESSAGES['rate_limit']})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'response_time_ms': 0})}\n\n"
                return


            # Classify before checking the cache so live and timetable queries bypass it.
            intent_res = classify_intent(question)
            intent = intent_res["intent"]
            train_no = intent_res["train_no"]
            category = intent_res["intent_category"]
            cacheable = (intent == "STATIC" and not intent_res.get("is_pnr")
                         and category not in ("BETWEEN_STATIONS", "SCHEDULE_QUERY")
                         and session_key not in _session_last_train
                         and not _session_history.get(session_key))
            cached = _get_cached_response(question) if cacheable else None
            if cached:
                logger.debug(f"[CACHE HIT] Serving cached response for: {question[:60]}")
                yield f"data: {json.dumps(cached['meta'])}\n\n"
                yield f"data: {json.dumps({'type': 'token', 'token': cached['answer']})}\n\n"
                elapsed_ms = round((time.time() - t0) * 1000, 1)
                yield f"data: {json.dumps({'type': 'done', 'response_time_ms': elapsed_ms, 'cached': True})}\n\n"
                return

            if intent == "OUT_OF_DOMAIN":
                meta = {
                    "type": "meta",
                    "intent": "OUT_OF_DOMAIN",
                    "confidence": 1.0,
                    "train_no": None,
                    "num_documents_retrieved": 0,
                    "avg_relevance_score": 0.0,
                    "sources": [],
                    "warnings": [],
                    "llm_model": os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
                    "embedding_model": "gemini-embedding-001",
                }
                yield f"data: {json.dumps(meta)}\n\n"

                refusal = (
                    "[!] **This is a closed-domain assistant for Indian Railways only.**\n\n"
                    "I can only assist with Indian Railways information - such as train schedules, "
                    "routes, live running status, PNR status, fares, luggage rules, or ticket cancellation policies.\n\n"
                    "Please ask a railway-related question!"
                )
                yield f"data: {json.dumps({'type': 'token', 'token': refusal})}\n\n"
                elapsed_ms = round((time.time() - t0) * 1000, 1)
                yield f"data: {json.dumps({'type': 'done', 'response_time_ms': elapsed_ms})}\n\n"
                return

            # If train number isn't explicitly mentioned, try to load it from the session context
            if not train_no and category != "BETWEEN_STATIONS":
                train_no = _session_last_train.get(session_key)
                if train_no:
                    # Enrich intent details
                    intent_res["train_no"] = train_no
                    # Only upgrade to HYBRID if truly ambiguous (not if it's a clear schedule query)
                    intent_category = intent_res.get("intent_category", "")
                    if (intent == "STATIC"
                            and intent_category not in ("SCHEDULE_QUERY", "BETWEEN_STATIONS", "STATION_INFO", "COACH_QUERY")
                            and ("stops" in question.lower() or "route" in question.lower() or "schedule" in question.lower())):
                        intent = "HYBRID"

            # If a train number was explicitly matched or resolved, save it to session
            if train_no:
                _session_last_train[session_key] = train_no
                # Guard against unbounded session memory growth
                if len(_session_last_train) > _SESSION_MAX_SIZE:
                    # Remove oldest 200 entries
                    for k in list(_session_last_train.keys())[:200]:
                        del _session_last_train[k]

            # 2. Retrieve data based on intent
            docs = []
            sql_rows = []
            live_status = None
            live_context = ""
            sources = []
            warnings = []

            is_pnr = intent_res.get("is_pnr", False)
            pnr_val = intent_res.get("pnr")

            if is_pnr and pnr_val:
                try:
                    pnr_status = await asyncio.to_thread(get_pnr_status, pnr_val)
                    if valid_live(pnr_status, "pnr", pnr_val):
                        live_context = format_pnr_status_for_llm(pnr_status)
                        sources.insert(0, {
                            "type": "pnr_status",
                            "relevance_score": 1.0,
                            "pnr": pnr_val,
                            "train_no": pnr_status.get("train_no", ""),
                            "train_name": pnr_status.get("train_name", ""),
                            "date_of_journey": pnr_status.get("date_of_journey", ""),
                            "chart_prepared": pnr_status.get("chart_prepared", False),
                            "passengers": pnr_status.get("passengers", []),
                            "source": pnr_status.get("source", "ConfirmTkt"),
                            "fetched_at": pnr_status.get("fetched_at", "")
                        })
                        # Extract and save train number from the verified PNR status to session
                        retrieved_train = pnr_status.get("train_no")
                        if retrieved_train:
                            _session_last_train[session_key] = retrieved_train
                    else:
                        warnings.append("No matching PNR evidence available.")
                except Exception:
                    warnings.append("PNR provider unavailable.")
            else:
                # Determine static retrieval
                needs_static = (intent in ("STATIC", "HYBRID"))
                # Determine live status fetch
                needs_live = (intent in ("LIVE", "HYBRID")) and train_no is not None

                if needs_static:
                    sql_rows, notice = await asyncio.to_thread(lookup, question, intent_res)
                    if notice:
                        warnings.append(notice)
                    if sql_rows:
                        sources = [{"type": "postgres_route", "train_no": row["train_no"],
                                    "variant": row["variant"], "source": "PostgreSQL"}
                                   for row in sql_rows]
                    else:
                        await asyncio.to_thread(_ensure_rag_chain)
                        query = question
                        if train_no and train_no not in question:
                            query = f"{question} train {train_no}"
                        candidates = await asyncio.to_thread(
                            rag_chain.retriever.retrieve, query, intent_category=category)
                        docs = valid_docs(candidates, train_no if category in
                                          ("SCHEDULE_QUERY", "HYBRID") else None)
                        from app.rag import get_sources
                        sources = get_sources(docs)

                # Executing live status fetch if needed
                if needs_live:
                    try:
                        live_status = await asyncio.to_thread(get_train_running_status, train_no)
                        if valid_live(live_status, "train_no", train_no):
                            live_context = format_live_status_for_llm(live_status)
                            # Add a special LIVE source entry
                            sources.insert(0, {
                                "type": "live_status",
                                "relevance_score": 1.0,
                                "train_no": train_no,
                                "train_name": live_status.get("train_name", ""),
                                "status": live_status.get("status", ""),
                                "current_station": live_status.get("current_station", ""),
                                "source": live_status.get("source", "NTES"),
                                "fetched_at": live_status.get("fetched_at", "")
                            })
                        else:
                            warnings.append("No matching live train evidence available.")
                    except Exception:
                        warnings.append("Live status provider unavailable.")

                if needs_live and not live_context and docs:
                    live_context = "Live status unavailable. Label all timetable data as scheduled."

            evidence_count = len(docs) + len(sql_rows)
            evidence_types = (["postgresql"] if sql_rows else ["chromadb"] if docs else [])
            if live_context.strip() and any(src["type"] in ("pnr_status", "live_status") for src in sources):
                evidence_types.append("live")

            # Compute avg relevance score
            scores = [s["relevance_score"] for s in sources if isinstance(s.get("relevance_score"), (int, float))]
            avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0

            # Send metadata SSE event
            meta = {
                "type": "meta",
                "intent": intent,
                "confidence": intent_res["confidence"],
                "train_no": train_no,
                "num_documents_retrieved": evidence_count,
                "evidence_types": evidence_types,
                "avg_relevance_score": avg_score,
                "sources": sources,
                "warnings": warnings,
                "llm_model": os.getenv("GEMINI_MODEL" if os.getenv("LLM_PROVIDER", "gemini") == "gemini" else ("OPENROUTER_MODEL" if os.getenv("LLM_PROVIDER", "gemini") == "openrouter" else "LOCAL_MODEL_NAME"), "gemini-3.6-flash"),
                "embedding_model": "gemini-embedding-001",
            }
            yield f"data: {json.dumps(meta)}\n\n"

            if not evidence_types:
                message = ("I could not verify live data for this request. Check the number and try again."
                           if is_pnr or intent in ("LIVE", "HYBRID") else ERROR_MESSAGES["no_results"])
                yield "data: " + json.dumps({"type": "token", "token": message}) + "\n\n"
                yield "data: " + json.dumps({"type": "done", "response_time_ms":
                                            round((time.time() - t0) * 1000, 1)}) + "\n\n"
                return

            # 3. Format prompt context
            from app.rag import SYSTEM_PROMPT, HUMAN_PROMPT
            from langchain_core.prompts import ChatPromptTemplate
            from app.rag import smart_format_docs

            static_context = ""
            if sql_rows:
                static_context = (
                    "PostgreSQL timetable snapshot. Use only the returned schedule facts. "
                    "Show train numbers and station codes exactly as stored. Times are scheduled. "
                    "Never infer operating dates, live status or availability. "
                    "One variant per train, at most 20 matching trains. "
                    + json.dumps(sql_rows, ensure_ascii=False)
                )
            elif docs:
                static_context = smart_format_docs(docs, query=question, intent=intent,
                                                   intent_category=category)

            # Inject conversation history for multi-turn context
            history = _session_history.get(session_key, [])
            history_context = ""
            if history and not sql_rows:
                history_lines = []
                for h in history[-_HISTORY_MAX_TURNS:]:
                    history_lines.append(f"User: {h['q']}")
                    # Truncate long answers to keep context manageable
                    ans_preview = h['a'][:300] + '...' if len(h['a']) > 300 else h['a']
                    history_lines.append(f"Assistant: {ans_preview}")
                history_context = "\n=== CONVERSATION HISTORY (for context) ===\n" + "\n".join(history_lines) + "\n"

            merged_context = "\n\n".join(filter(None, [history_context, live_context, f"=== DATABASE RULES/TIMETABLES (STATIC) ===\n{static_context}" if static_context else None]))

            prompt = ChatPromptTemplate.from_messages([
                ("system", SYSTEM_PROMPT),
                ("human", HUMAN_PROMPT),
            ])

            # ── Key rotation: check exhaustion, then stream with fallback ──────────
            api_exhausted, hrs_left = _km.is_exhausted()
            if api_exhausted:
                hrs_int  = int(hrs_left)
                mins_int = int((hrs_left - hrs_int) * 60)
                wait_msg = (
                    f"[QUOTA EXHAUSTED] All {_km._NUM_KEYS} Gemini API keys have reached their "
                    f"daily quota limit.\n\n"
                    f"Please try again in **{hrs_int}h {mins_int}m**. "
                    f"The system will automatically reset and resume after {hrs_int} hour(s)."
                )
                yield f"data: {json.dumps({'type': 'quota_exhausted', 'hours_remaining': hrs_left, 'token': wait_msg})}\n\n"
                elapsed_ms = round((time.time() - t0) * 1000, 1)
                yield f"data: {json.dumps({'type': 'done', 'response_time_ms': elapsed_ms})}\n\n"
                return

            full_answer = ""
            _quota_retried = False
            while True:
                active_key, key_idx = _km.get_active_key()
                if active_key is None:
                    # Just became exhausted during this request
                    yield f"data: {json.dumps({'type': 'quota_exhausted', 'hours_remaining': _km._COOLDOWN_HOURS, 'token': '[QUOTA EXHAUSTED] All API keys exhausted. Please try again in 24 hours.'})}\n\n"
                    elapsed_ms = round((time.time() - t0) * 1000, 1)
                    yield f"data: {json.dumps({'type': 'done', 'response_time_ms': elapsed_ms})}\n\n"
                    return

                from app.rag import get_llm as _get_llm
                try:
                    # Use active rotated key for this request
                    rotated_llm = _get_llm(api_key=active_key)
                    chain = prompt | rotated_llm
                    full_answer = ""
                    async for chunk in chain.astream({"context": merged_context, "question": question}):
                        token = extract_token_text(chunk)
                        full_answer += token
                        yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"
                    # Success
                    _km.report_success(key_idx)
                    break
                except Exception as _llm_err:
                    _err_str = str(_llm_err).lower()
                    _is_quota = any(k in _err_str for k in ("quota", "resource_exhausted", "429", "rate limit", "too many requests"))
                    if _is_quota and not _quota_retried:
                        _quota_retried = True
                        result = _km.report_quota_failure(key_idx)
                        logger.warning(f"[KEY-ROTATE] Quota hit on key[{key_idx}], rotating to key[{result['new_key_index']}]")
                        # Log to MongoDB
                        try:
                            from app import mongodb as _mongo
                            _mongo.insert_query_log({
                                "question": question,
                                "intent": intent if 'intent' in dir() else "UNKNOWN",
                                "train_no": train_no if 'train_no' in dir() else None,
                                "response_time_ms": round((time.time() - t0) * 1000, 1),
                                "used_live_api": False,
                                "error": True,
                                "error_type": "api_quota_exhausted",
                                "error_reason": f"Key[{key_idx}] quota exhausted, rotating to key[{result['new_key_index']}]",
                                "hallucination_flag": False,
                            })
                        except Exception:
                            pass
                        if result["exhausted"]:
                            hrs = result["hours_remaining"]
                            yield f"data: {json.dumps({'type': 'quota_exhausted', 'hours_remaining': hrs, 'token': f'[QUOTA EXHAUSTED] All API keys exhausted. Please try again in {int(hrs)}h.'})}\n\n"
                            elapsed_ms = round((time.time() - t0) * 1000, 1)
                            yield f"data: {json.dumps({'type': 'done', 'response_time_ms': elapsed_ms})}\n\n"
                            return
                        continue  # retry with new key
                    else:
                        raise  # non-quota error or already retried

            # Save this Q&A pair to conversation history
            if session_key not in _session_history:
                _session_history[session_key] = []
            _session_history[session_key].append({"q": question, "a": full_answer})
            # Trim to max turns
            if len(_session_history[session_key]) > _HISTORY_MAX_TURNS:
                _session_history[session_key] = _session_history[session_key][-_HISTORY_MAX_TURNS:]
            # Guard against unbounded session growth
            if len(_session_history) > _SESSION_MAX_SIZE:
                for k in list(_session_history.keys())[:200]:
                    del _session_history[k]
            # Send done event
            elapsed_ms = round((time.time() - t0) * 1000, 1)

            # Answer post-validation (Phase 3B) - flag potential hallucinations
            validation_warnings = _validate_answer(full_answer, merged_context, train_no)
            if validation_warnings:
                logger.info(f"[VALIDATION] Potential hallucination: {validation_warnings}")

            # Analytics logging (Phase 5A)
            try:
                from app.analytics import log_query
                log_query(
                    question=question,
                    intent=intent,
                    confidence=intent_res["confidence"],
                    train_no=train_no,
                    num_docs=evidence_count,
                    avg_score=avg_score,
                    response_time_ms=elapsed_ms,
                    source="smart",
                    live_api_used=(intent in ("LIVE", "HYBRID") and train_no is not None),
                    live_api_success="live" in evidence_types,
                    validation_warnings=validation_warnings,
                )
            except Exception:
                pass  # analytics should never break the main flow
            # Mirror to MongoDB Atlas
            try:
                from app import mongodb as _mongo
                _mongo.insert_query_log({
                    "question": question,
                    "intent": intent,
                    "train_no": train_no,
                    "response_time_ms": elapsed_ms,
                    "used_live_api": intent in ("LIVE", "HYBRID") and train_no is not None,
                    "error": False,
                    "hallucination_flag": bool(validation_warnings),
                })
            except Exception:
                pass

            # Cache STATIC responses for future re-use (Phase 6B)
            if cacheable and intent == "STATIC" and full_answer and not validation_warnings:
                _set_cached_response(question, meta, full_answer)

            yield f"data: {json.dumps({'type': 'done', 'response_time_ms': elapsed_ms, 'validation_warnings': validation_warnings})}\n\n"

        except Exception as e:
            safe_err = str(e).encode('ascii', errors='replace').decode('ascii')
            logger.error(f"[STREAM] Error: {safe_err}")
            yield f"data: {json.dumps({'type': 'error', 'message': ERROR_MESSAGES['server_error']})}\n\n"

            # -- Record failed query to MongoDB ------------------------------
            # Classify error type so the dashboard can show failure breakdown
            err_lower = safe_err.lower()
            if any(k in err_lower for k in ("quota", "resource_exhausted", "rate limit", "429", "too many requests")):
                error_type = "api_quota_exhausted"
            elif any(k in err_lower for k in ("timeout", "timed out", "deadline")):
                error_type = "timeout"
            elif any(k in err_lower for k in ("connection", "network", "ssl", "socket", "unreachable")):
                error_type = "network_error"
            elif any(k in err_lower for k in ("key", "auth", "permission", "403", "401")):
                error_type = "auth_error"
            elif any(k in err_lower for k in ("rag", "chroma", "retriev", "embed")):
                error_type = "rag_error"
            else:
                error_type = "server_error"

            try:
                from app import mongodb as _mongo
                elapsed_ms_err = round((_time_mod.time() - t0) * 1000, 1) if 't0' in dir() else 0
                _mongo.insert_query_log({
                    "question": question if 'question' in dir() else "",
                    "intent": intent if 'intent' in dir() else "UNKNOWN",
                    "train_no": train_no if 'train_no' in dir() else None,
                    "response_time_ms": elapsed_ms_err,
                    "used_live_api": False,
                    "error": True,
                    "error_reason": safe_err[:300],
                    "error_type": error_type,
                    "hallucination_flag": False,
                })
            except Exception:
                pass  # never block the error response

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/ask/upload", tags=["RAG"])
async def ask_with_file(
    file: UploadFile = File(...),
    question: str = Form(default=""),
):
    """
    Multi-modal RAG endpoint - accepts an image (PNG/JPG/WEBP) or PDF file
    along with an optional text question.

    Gemini Vision reads the file and generates an answer.
    If a train number or station is detected, ChromaDB context is also provided.

    **Supported file types:** PNG, JPG, JPEG, WEBP, PDF
    **Max file size:** 10 MB
    """
    import time
    from google import genai
    from google.genai import types

    # Validate
    api_key = os.getenv("GOOGLE_API_KEY", "")
    if not api_key or api_key == "your-gemini-api-key-here":
        raise HTTPException(status_code=503, detail="GOOGLE_API_KEY not configured for multi-modal.")

    allowed_types = {
        "image/png": "png", "image/jpeg": "jpeg", "image/jpg": "jpg",
        "image/webp": "webp", "application/pdf": "pdf",
    }
    content_type = file.content_type or ""
    if content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {content_type}. Supported: PNG, JPG, WEBP, PDF",
        )

    # Read file bytes (max 10MB)
    file_bytes = await file.read()
    if len(file_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Maximum 10 MB.")

    try:
        t0 = time.time()
        import re, io, PIL.Image

        # Configure Gemini (new SDK - google.genai)
        client = genai.Client(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

        effective_question = question.strip()

        # - Step 1: Single Gemini call - describe + classify railway relevance -
        # Returns a structured block we parse without a second API call.
        classification_prompt = (
            "Analyze this file carefully and respond in EXACTLY this format (no extra text):\n\n"
            "DESCRIPTION: <1-2 sentence description of what is in the image/PDF>\n"
            "IS_RAILWAY: YES or NO\n"
            "QUERY: <if railway-related, the core railway topic or question; otherwise leave blank>\n\n"
            "Guidelines:\n"
            "- IS_RAILWAY is YES only if the content is about Indian Railways: train tickets, "
            "timetables, PNR status, station info, railway rules, track maps, fare charts, etc.\n"
            "- IS_RAILWAY is NO for anything else: food, architecture, software diagrams, "
            "computer science topics, personal photos, nature, etc.\n"
            "- DESCRIPTION must always be filled in (even for non-railway content)."
        )

        # Build the classification request (image or PDF)
        gen_config = types.GenerateContentConfig(temperature=0.1, max_output_tokens=256)
        if content_type == "application/pdf":
            pdf_part = types.Part.from_bytes(data=file_bytes, mime_type="application/pdf")
            cls_resp = client.models.generate_content(
                model=model_name,
                contents=[classification_prompt, pdf_part],
                config=gen_config,
            )
        else:
            pil_img = PIL.Image.open(io.BytesIO(file_bytes))
            cls_resp = client.models.generate_content(
                model=model_name,
                contents=[classification_prompt, pil_img],
                config=gen_config,
            )

        cls_text = cls_resp.text.strip() if cls_resp.text else ""
        logger.debug(f"Classification response:\n{cls_text}")

        # Parse structured response
        def _parse_field(label: str, text: str) -> str:
            m = re.search(rf"^{label}:\s*(.+)$", text, re.MULTILINE | re.IGNORECASE)
            return m.group(1).strip() if m else ""

        description  = _parse_field("DESCRIPTION", cls_text)
        is_railway   = _parse_field("IS_RAILWAY", cls_text).upper().startswith("YES")
        extracted_q  = _parse_field("QUERY", cls_text)

        elapsed_ms = round((time.time() - t0) * 1000, 1)

        # â”€â”€ Step 2: Non-railway content â†’ skip ChromaDB, return closed-domain message â”€â”€
        if not is_railway:
            logger.info("Non-railway content detected â€” skipping ChromaDB retrieval")
            answer_text = (
                f"[File] **I can see:** {description}\n\n"
                "[!] **This is a closed-domain assistant for Indian Railways only.**\n"
                "The uploaded file doesn't appear to contain railway-related information. "
                "Please upload a railway ticket, timetable, station screenshot, or fare chart â€” "
                "or type a railway-related question directly."
            )
            return {
                "question": question or "Analyze this file",
                "answer": answer_text,
                "sources": [],
                "num_documents_retrieved": 0,
                "response_time_ms": elapsed_ms,
                "avg_relevance_score": 0.0,
                "llm_model": model_name,
                "embedding_model": "gemini-embedding-001",
                "file_name": file.filename,
                "file_type": content_type,
                "mode": "multi-modal",
                "railway_related": False,
            }

        # â”€â”€ Step 3: Railway content â†’ ChromaDB retrieval â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        retrieval_query = " ".join(filter(None, [effective_question, extracted_q, description]))
        rag_context = ""
        sources = []
        if rag_chain and retrieval_query.strip():
            from app.rag import smart_format_docs, get_sources
            docs = rag_chain.retriever.retrieve(retrieval_query)
            if docs:
                rag_context = smart_format_docs(docs, query=retrieval_query, intent="STATIC")
                sources = get_sources(docs)

        # â”€â”€ Step 4: Full Gemini Vision answer for railway content â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        system_instruction = (
            "You are an expert Indian Railways assistant (closed domain).\n"
            "The user has uploaded a railway-related file.\n\n"
            f"What you can see in the file: {description}\n\n"
            "INSTRUCTIONS:\n"
            "1. Start your answer by briefly confirming what you see in the file (1 sentence).\n"
            "2. Then answer the user's question thoroughly using the file content.\n"
            "3. Use train numbers, station codes, times, and PNR details where visible.\n"
            "4. If additional database context is provided below, use it to enrich your answer.\n"
        )
        if rag_context:
            system_instruction += (
                "\n=== RAILWAY DATABASE CONTEXT (use if relevant) ===\n"
                + rag_context[:4000]
            )

        final_question = effective_question or extracted_q or "Please analyse this railway document."

        gen_config_full = types.GenerateContentConfig(temperature=0.3, max_output_tokens=2048)
        if content_type == "application/pdf":
            pdf_part = types.Part.from_bytes(data=file_bytes, mime_type="application/pdf")
            response = client.models.generate_content(
                model=model_name,
                contents=[system_instruction, pdf_part, final_question],
                config=gen_config_full,
            )
        else:
            image = PIL.Image.open(io.BytesIO(file_bytes))
            response = client.models.generate_content(
                model=model_name,
                contents=[system_instruction, image, final_question],
                config=gen_config_full,
            )

        elapsed_ms = round((time.time() - t0) * 1000, 1)
        answer_text = response.text if response.text else "Could not process the file."

        scores = [s["relevance_score"] for s in sources if isinstance(s.get("relevance_score"), (int, float))]
        avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0

        return {
            "question": question or final_question,
            "answer": answer_text,
            "sources": sources,
            "num_documents_retrieved": len(sources),
            "response_time_ms": elapsed_ms,
            "avg_relevance_score": avg_score,
            "llm_model": model_name,
            "embedding_model": "gemini-embedding-001",
            "file_name": file.filename,
            "file_type": content_type,
            "mode": "multi-modal",
            "railway_related": True,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


@app.get("/live/pnr/{pnr}", tags=["Live Status"])
async def live_pnr_status(pnr: str):
    """Fetch live PNR status from ConfirmTkt or fallback scrapers."""
    from app.pnr_client import get_pnr_status
    res = get_pnr_status(pnr)
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error", "Failed to fetch PNR status"))
    return res


@app.get("/trains", tags=["Data"])
async def list_trains(limit: int = 100, offset: int = 0):
    """List trains from the 12k dataset. Use ?limit= and ?offset= for pagination."""
    trains = load_csv("train_info.csv", directory=DATA_COLLECTIONS_DIR)
    if not trains:
        raise HTTPException(status_code=404, detail="train_info.csv not found. Check DATA_COLLECTIONS_DIR in .env")
    page = trains[offset: offset + limit]
    return {
        "total" : len(trains),
        "offset": offset,
        "limit" : limit,
        "trains": page,
    }


@app.get("/stations", tags=["Data"])
async def list_stations(limit: int = 100, offset: int = 0):
    """List stations from the 10k dataset. Use ?limit= and ?offset= for pagination."""
    stations = load_csv("station_info.csv", directory=DATA_COLLECTIONS_DIR)
    if not stations:
        raise HTTPException(status_code=404, detail="station_info.csv not found. Check DATA_COLLECTIONS_DIR in .env")
    page = stations[offset: offset + limit]
    return {
        "total"   : len(stations),
        "offset"  : offset,
        "limit"   : limit,
        "stations": page,
    }


@app.get("/rules", tags=["Data"])
async def list_rules():
    """List all railway rules in the dataset."""
    rules = load_csv("railway_rules.csv")
    if not rules:
        raise HTTPException(status_code=404, detail="Rules dataset not found")
    return {
        "count": len(rules),
        "rules": rules,
    }


@app.get("/trains/{train_no}", tags=["Data"])
async def get_train(train_no: str):
    """Get details of a specific train by train number."""
    trains = load_csv("train_info.csv", directory=DATA_COLLECTIONS_DIR)
    matching = [t for t in trains if str(t.get("train_no") or t.get("trainNo") or "") == train_no]
    if not matching:
        raise HTTPException(
            status_code=404, detail=f"Train {train_no} not found in dataset"
        )
    return {
        "count" : len(matching),
        "trains": matching,
    }


@app.get("/stations/{station_code}", tags=["Data"])
async def get_station(station_code: str):
    """Get details of a specific station by station code."""
    stations = load_csv("station_info.csv", directory=DATA_COLLECTIONS_DIR)
    station_code_upper = station_code.upper()
    matching = [
        s for s in stations
        if str(s.get("station_code") or s.get("code") or "").upper() == station_code_upper
    ]
    if not matching:
        raise HTTPException(
            status_code=404,
            detail=f"Station '{station_code}' not found. Check if DATA_COLLECTIONS_DIR is set correctly.",
        )
    return matching[0]




# -- Admin Stats Endpoint (Phase 5B) ------------------------------------------

@app.get("/admin/stats", tags=["Admin"])
async def get_admin_stats():
    """
    Returns query analytics from MongoDB Atlas:
    total queries, avg response time, intent distribution,
    top questions, live API success rate, hallucination flags.
    """
    from app import mongodb as _mongo
    if not _mongo.is_online():
        return {"error": "MongoDB offline", "total_queries": 0}
    try:
        stats = _mongo.get_query_analytics()
        return stats or {"total_queries": 0, "message": "No data yet"}
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/key-status", tags=["Admin"])
async def get_key_status():
    """
    Returns current API key rotation status:
    - total keys loaded
    - which key is active (index)
    - total quota failure count
    - whether all keys are exhausted
    - hours remaining in cooldown
    - per-key failure breakdown
    """
    from app import key_manager as _km
    status = _km.get_status()
    active_key, active_idx = _km.get_active_key()
    status["active_key_index"] = active_idx
    status["has_active_key"] = active_key is not None
    return status


@app.post("/api/debug/reset-keys", tags=["Debug"])
async def debug_reset_keys():
    """[DEBUG] Reset all key rotation counters back to key #0 with count=0."""
    if not os.getenv("DEBUG_MODE", "").lower() in ("1", "true", "yes"):
        raise HTTPException(status_code=403, detail="Debug endpoints disabled in production. Set DEBUG_MODE=true to enable.")
    from app import key_manager as _km
    _km._save_state({
        "current_key_index": 0,
        "quota_fail_count": 0,
        "exhausted_at": None,
        "key_fail_counts": {},
    })
    _km._ALL_KEYS = []
    status = _km.get_status()
    return {"reset": True, "state": status}


# -- Feedback endpoints --------------------------------------------------------

class FeedbackRequest(BaseModel):
    question: str = Field(..., max_length=500)
    answer_preview: str = Field("", max_length=300)
    rating: str = Field(...)                            # "up" or "down"
    session_id: str = Field("anon")
    comment: str = Field("", max_length=500)            # optional user comment
    comment_only: bool = Field(False)                   # True = update comment on existing record, don't insert new

@app.post("/feedback", tags=["Feedback"])
async def submit_feedback(req: FeedbackRequest):
    """
    Store user thumbs-up / thumbs-down rating for an answer.
    YouTube-style: rating is counted immediately (comment_only=False).
    When the user later submits a comment, comment_only=True updates the
    existing record - no second count, no duplicate.
    Saved exclusively to MongoDB Atlas (Railway_Rag.feedback collection).
    """
    import time as _time
    if req.rating not in ("up", "down"):
        raise HTTPException(status_code=400, detail="rating must be 'up' or 'down'")

    from app import mongodb as _mongo

    if req.comment_only:
        # Update the comment on the most recent matching record - don't insert
        updated = _mongo.update_feedback_comment(
            session_id=req.session_id,
            question=req.question[:200],
            rating=req.rating,
            comment=req.comment[:500],
        )
        return {"status": "ok", "action": "comment_updated", "updated": updated, "stored_in_mongo": _mongo.is_online()}

    entry = {
        "ts": _time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "question": req.question[:200],
        "answer_preview": req.answer_preview[:300],
        "rating": req.rating,
        "comment": "",
        "session_id": req.session_id,
    }
    _mongo.insert_feedback(entry)

    return {"status": "ok", "rating": req.rating, "action": "rated", "stored_in_mongo": _mongo.is_online()}


@app.get("/feedback/summary", tags=["Feedback"])
async def feedback_summary():
    """
    Returns aggregate feedback stats from MongoDB Atlas:
    total ratings, thumbs-up rate, top liked/disliked questions.
    """
    from app import mongodb as _mongo
    if not _mongo.is_online():
        return {"total": 0, "message": "MongoDB offline"}
    try:
        summary = _mongo.get_feedback_summary()
        return summary or {"total": 0, "message": "No feedback yet"}
    except Exception as e:
        return {"error": str(e)}

# 🚂 RailGPT — Indian Railways AI Assistant

> **An AI-powered prototype that lets you ask anything about Indian Railways in plain English**
> Hybrid RAG · FastAPI · LangChain · ChromaDB · MongoDB Atlas · Google Gemini · Live APIs

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-orange)](https://langchain.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-purple)](https://www.trychroma.com)
[![MongoDB](https://img.shields.io/badge/MongoDB-Atlas-47A248?logo=mongodb)](https://www.mongodb.com/atlas)
[![Gemini](https://img.shields.io/badge/Gemini-Flash-blue?logo=google)](https://aistudio.google.com)
[![Render](https://img.shields.io/badge/Deployed-Render.com-46E3B7?logo=render)](https://railway-rag.onrender.com)

🔗 **Live Demo:** https://railway-rag.onrender.com/web/index.html

---

## Why This Project?

Indian Railways serves **~24 million passengers every day** — the largest rail network in Asia. Yet, getting basic information like:

- *"Which platform does Rajdhani arrive on today?"*
- *"What are the cancellation charges if I cancel 12 hours before?"*
- *"List all trains from Vijayawada to Hyderabad"*
- *"What is the luggage allowance in Sleeper class?"*

...still requires navigating multiple apps, websites, and PDF documents — most of which are not easy to search or understand.

**This project is a prototype** to explore whether a Retrieval-Augmented Generation (RAG) system can make railway information **conversational, instant, and accurate** — like asking a knowledgeable friend instead of searching through pages.

---

## How It Helps You

| Who | How it helps |
|---|---|
| **Passengers** | Ask train schedules, PNR status, cancellation rules in plain English |
| **Frequent travellers** | Instant answers on coach positions, platform info, live running status |
| **Railway staff** | Quick reference for rules, quotas, and TTE duties |
| **Developers / Researchers** | A working RAG reference architecture for large structured datasets |

---

## Where Does the Data Come From?

### Source: *Where is My Train* App (Decompiled)

The **[Where is My Train](https://play.google.com/store/apps/details?id=com.whereismytrain.android)** app by Sigmoid is one of the most popular Indian Railways apps, with over **50 million downloads**. It maintains an offline-capable local database of train schedules and station information.

By decompiling the app's APK and extracting its embedded SQLite database, I was able to obtain a comprehensive, structured dataset of **1,30,000+ railway documents**:

| Dataset | Records | What it contains |
|---|---|---|
| Train info | ~13,000 | Train names, numbers, type, origin, destination, days of operation |
| Station info | ~10,000 | Station codes, names, zones, divisions, alternate names |
| Train routes | ~1,00,000 | Per-stop arrival, departure, halt times for every train at every station |
| Railway rules | ~500 | Cancellation charges, refund policies, quotas, TTE duties, luggage rules |
| Coach layouts | ~200 | Train composition, coach positions, berth types |

> ⚠️ **Note:** This data is used purely for **educational and research purposes** as a prototype. All data originally belongs to Indian Railways / NTES. This project is not affiliated with or endorsed by Indian Railways.

### Why Only 35,000 Documents?

This prototype currently indexes **35,780 documents** out of the full 1,30,000+ available — due to two free-tier constraints:

| Constraint | Limit | Impact |
|---|---|---|
| **Render Free Tier** | 512 MB RAM | ChromaDB needs RAM to serve vectors; full dataset needs ~2 GB |
| **Google Gemini Free API** | 1,500 requests/day per key | Embedding 1,30,000 docs requires ~1,30,000 API calls |

With 20 rotating API keys, embedding the full dataset is feasible — but requires upgrading Render to a paid tier (~$7/month) for persistent disk and more RAM.

### What Are the 35,000 Documents Used?

```
 trains          — 12,813 docs  (all train metadata)
 stations        —  9,956 docs  (all station info)
 train_routes    — 12,738 docs  (partial route data — major trains)
 railway_rules   —    183 docs  (cancellation, luggage, quota rules)
 references      —     90 docs  (ticket classes, service charges)
 ─────────────────────────────────────────────────────
 Total           — 35,780 docs
```

---

## What is This? (Technical)

A **prototype Hybrid RAG** assistant for Indian Railways. Ask any question in plain English and get accurate, grounded answers backed by a 35,780-document knowledge base.

**Intelligence comes from:**
- **35,780 indexed documents** across 5 ChromaDB collections
- **12,738 train route docs** with full per-stop arrival/departure/halt times
- **Switchable LLM** — Gemini Flash (default), OpenRouter `stealth/ox-alpha`, or LM Studio (local/offline)
- **3072-dimensional embeddings** via `gemini-embedding-001`
- **MongoDB Atlas** for analytics, query logs, and user feedback

> **Embedding model note:** `gemini-embedding-001` outputs **3072 dimensions** (verified via live API).
> `text-embedding-004` returns HTTP 404 — do not use it.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.10, FastAPI, Uvicorn |
| **RAG Framework** | LangChain (LCEL) |
| **LLM (default)** | Google Gemini Flash (`gemini-3.6-flash`) |
| **LLM (cloud alt)** | OpenRouter `stealth/ox-alpha` (free, 1M context) |
| **LLM (local/offline)** | LM Studio |
| **Vector DB** | ChromaDB (persistent, 5 collections, local) |
| **Embeddings** | `gemini-embedding-001` — **3072 dims** (verified) |
| **Analytics DB** | MongoDB Atlas — query logs + feedback (cloud) |
| **Live Data (Local)** | NTES Direct — enquiry.indianrail.gov.in |
| **Live Data (Cloud)** | RapidAPI — irctc-indian-railway-pnr-status |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript (SSE streaming) |
| **Deployment** | Render.com |

---

## Key Features

| Feature | Description |
|---|---|
| **Hybrid Retrieval** | Vector + Keyword + Metadata fused via RRF |
| **Intent Classifier v2** | 11 fine-grained intent categories |
| **Smart Context Builder** | 6 query-type strategies with char budgets |
| **LLM Flexibility** | Gemini Flash / OpenRouter ox-alpha / LM Studio — switch via `LLM_PROVIDER` |
| **SSE Streaming** | Real-time word-by-word answer rendering |
| **User Feedback** | 👍/👎 rating + optional text comment, stored in MongoDB Atlas |
| **Query Logger** | Every query logged to MongoDB `query_logs` collection |
| **Admin Dashboard** | Live analytics at `/web/admin.html` — top queries, intent distribution, feedback stats, system health |
| **System Health Panel** | Per-service status: ChromaDB · Gemini API · OpenRouter · RapidAPI · RAG Chain · MongoDB Atlas |
| **Follow-up Chips** | Smart contextual suggested queries below every answer |
| **Stream Leak Fix** | `cleanAnswerText()` strips LLM-appended chip labels from the answer bubble |
| **Route Trimming** | 80%+ token reduction for route documents |
| **PNR Support** | Live booking status via PNR number |
| **Multi-modal** | Image/PDF upload with Gemini Vision |
| **Rate Limiting** | 15 req/min per IP |
| **Response Cache** | 10-min TTL for static queries |
| **Dark / Light Theme** | System-aware theme with toggle |

---

## Knowledge Base

| Collection | Docs | Content |
|---|---|---|
| trains | 12,813 | Train info, zones, schedules |
| stations | 9,956 | Station codes, names, AKAs |
| train_routes | 12,738 | Full per-stop arr/dep/halt times |
| railway_rules | 183 | Rules, cancellation, luggage |
| references | 90 | Ticket classes, service tax |
| **Total** | **35,780** | |

---

## MongoDB Atlas Schema

Database: **`Railway_Rag`**

### `query_logs` collection
```json
{
  "ts": "2026-08-25T17:30:00Z",
  "question": "What is the luggage allowance for Sleeper class?",
  "intent": "GENERAL_INFO",
  "train_no": null,
  "response_time_ms": 1240,
  "used_live_api": false,
  "error": false,
  "hallucination_flag": false
}
```

### `feedback` collection
```json
{
  "ts": "2026-08-25T17:31:00Z",
  "question": "What are the cancellation charges?",
  "answer_preview": "A flat minimum cancellation charge...",
  "rating": "up",
  "comment": "Very helpful!",
  "session_id": "anon"
}
```

---

## Local Setup

```powershell
# 1. Clone
git clone https://github.com/Prasanth0544/Railway_Rag.git
cd Railway_Rag

# 2. Install
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Configure .env (see section below)

# 4. Build ChromaDB (one-time, takes ~20 min)
.venv\Scripts\python scripts/create_embeddings.py --skip-routes
.venv\Scripts\python scripts/embed_routes.py

# 5. Start server
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open: **http://127.0.0.1:8000/web/index.html**
Admin: **http://127.0.0.1:8000/web/admin.html**

---

## Environment Configuration

### API Key Rotation (20 Keys)

The system uses **20 rotating Gemini API keys** (`GOOGLE_API_KEY_00` → `GOOGLE_API_KEY_19`) to maximise daily quota.

**How it works:**
- Keys are tried in order: `_00` → `_01` → ... → `_19`
- When a key hits its quota limit (HTTP 429), it automatically rotates to the next key
- Every 2 failures on a key marks it as exhausted and moves on
- After **40 total failures** across all keys, a **24-hour cooldown** starts
- On cooldown, users see a "Please wait 24 hours" message
- After 24 hours, the counter resets to `_00` automatically
- Key state (current index, failure count, cooldown) is persisted in **MongoDB Atlas** so it survives server restarts

```env
# LLM Provider — gemini | openrouter | lmstudio
LLM_PROVIDER=gemini

# ── Google Gemini API — 20-key rotation ─────────────────────────
# Get keys from: https://aistudio.google.com/apikey
# Ideally each key from a DIFFERENT Google Cloud project (separate quotas)
GOOGLE_API_KEY_00=your-gemini-api-key-00
GOOGLE_API_KEY_01=your-gemini-api-key-01
GOOGLE_API_KEY_02=your-gemini-api-key-02
# ... up to ...
GOOGLE_API_KEY_19=your-gemini-api-key-19

GEMINI_MODEL=gemini-3.6-flash

# MongoDB Atlas — query logs, feedback, key rotation state
MONGO_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority

# OpenRouter (when LLM_PROVIDER=openrouter)
OPENROUTER_API_KEY=your-openrouter-key
OPENROUTER_MODEL=stealth/ox-alpha

# LM Studio (when LLM_PROVIDER=lmstudio)
LOCAL_API_BASE=http://localhost:1234/v1
LOCAL_MODEL_NAME=google/gemma-2-9b

# Optional — Live train status
RAPIDAPI_KEY=your-key

# Debug mode — enables /api/debug/reset-keys (Reset button in UI)
# LOCAL ONLY — do NOT add this on Render/production
DEBUG_MODE=true

# Local CSV path (dev only — not needed on Render)
DATA_COLLECTIONS_DIR=path/to/csv_files
```

### Configuration Reference

| Variable | Required | Description |
|---|---|---|
| `LLM_PROVIDER` | ✅ | `gemini`, `openrouter`, or `lmstudio` |
| `GOOGLE_API_KEY_00`…`_19` | ✅ | 20 Gemini API keys for rotation |
| `GEMINI_MODEL` | ✅ | Default: `gemini-3.6-flash` |
| `MONGO_URI` | ✅ | MongoDB Atlas — logs, feedback, key state |
| `OPENROUTER_API_KEY` | If openrouter | From openrouter.ai |
| `OPENROUTER_MODEL` | If openrouter | Default: `stealth/ox-alpha` |
| `LOCAL_API_BASE` | If lmstudio | LM Studio server URL |
| `RAPIDAPI_KEY` | Recommended | Live train status on Render |
| `DEBUG_MODE` | Local only | Enables reset-keys debug endpoint |
| `MALLOC_ARENA_MAX` | Render only | Set `2` to reduce RAM usage |

---

## Cloud Deployment (Render.com)

Add these in **Render Dashboard → Environment**:

| Key | Value |
|---|---|
| `LLM_PROVIDER` | `gemini` |
| `GOOGLE_API_KEY_00` | your Gemini key 0 |
| `GOOGLE_API_KEY_01` | your Gemini key 1 |
| `GOOGLE_API_KEY_02` … `_19` | remaining 18 keys |
| `GEMINI_MODEL` | `gemini-3.6-flash` |
| `MONGO_URI` | your Atlas connection string |
| `OPENROUTER_API_KEY` | your OpenRouter key |
| `OPENROUTER_MODEL` | `stealth/ox-alpha` |
| `RAPIDAPI_KEY` | your RapidAPI key |
| `MALLOC_ARENA_MAX` | `2` |

> ⚠️ Do **NOT** add `DEBUG_MODE` to Render — this keeps the `/api/debug/reset-keys` endpoint locked in production.

> **Note:** `DATA_COLLECTIONS_DIR` is a local Windows path — do NOT add it to Render. ChromaDB data must be committed to the repo or stored in a persistent disk.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | LLM provider/model info, collection stats |
| `GET` | `/api/health` | Per-service status: ChromaDB · Gemini · OpenRouter · RapidAPI · RAG Chain · MongoDB |
| `POST` | `/ask` | Standard RAG query |
| `POST` | `/ask/smart` | SSE streaming (intent-aware, recommended) |
| `POST` | `/ask/upload` | Multi-modal (image/PDF) |
| `GET` | `/trains/{train_no}` | Train details |
| `GET` | `/stations/{code}` | Station details |
| `GET` | `/admin/stats` | Query analytics from MongoDB |
| `GET` | `/feedback/summary` | Feedback stats from MongoDB |
| `POST` | `/feedback` | Submit thumbs-up/down + comment |
| `POST` | `/clear-cache` | Clear response cache + session history |

Full interactive docs at: **http://localhost:8000/docs**

---

## Architecture

The web client uses POST `/ask/smart`. The older `/ask` and `/ask/stream` endpoints keep their original retrieval behavior.

```mermaid
flowchart TD
    Q[User question] --> I{Intent classification}
    I -->|Structured| P[PostgreSQL timetable]
    I -->|Semantic| C[ChromaDB retrieval and rank fusion]
    I -->|Live| L[Running status or PNR API]
    P -->|Unavailable or no match| C
    P --> V{Validate evidence}
    C --> V
    L --> V
    V -->|Usable evidence| G[LLM generation]
    V -->|No evidence| U[Explain unavailable data]
    G --> A[Stream answer and sources]
```

Hybrid questions can use both ChromaDB and live evidence. The server checks stop order and route variant, filters blank or conflicting timetable documents and checks live identifiers. These checks cannot guarantee a correct generated answer. Inspect `evidence_types` and `warnings` in the SSE metadata. SQL and live answers bypass the static response cache.

### Optional PostgreSQL timetable

1. Install dependencies with `python -m pip install -r requirements.txt`. Use a dedicated PostgreSQL database. Set the environment variable `RAILWAY_DATABASE_URL` for the importer and server. Keep credentials outside Git.
2. Supply a UTF-8 CSV with `train_number` and a JSON `stops` array, as used by `scripts/embed_routes.py`. The full timetable CSV is external. Example synthetic data for testing follows.

```csv
train_number,stops
09999,"[{""station_code"":""BZA"",""departure"":""12:00""},{""station_code"":""HYB"",""arrival"":""18:00""}]"
```

3. Run `python -m scripts.import_timetable data/train_route_decoded.csv` from the repository root. This **replaces all railway_stops rows** in one transaction. Invalid or empty input rolls back. The importer needs table creation and write permissions. For serving, use a separate role with SELECT access.
4. Restart the app. Try “Trains from BZA to HYB” or “Schedule of 09999” using the sample. Look for `postgresql` in the stream. Station codes and unique exact names or aliases use the local station dictionary. Other wording may use ChromaDB.
5. Run `python -m unittest discover -s tests -p 'test_*.py'` from the project root. Provider and connection calls in endpoint tests are simulated.

The pair query returns up to 20 distinct train numbers, one matching variant per train. Numbered schedules use the first imported variant. The snapshot does not establish service on a specific date, availability or actual delays. Leave the URL blank to keep using ChromaDB for static questions. MongoDB still handles analytics and feedback.

## License

Educational and portfolio purposes.

---

> Built with FastAPI · LangChain · ChromaDB · MongoDB Atlas · Google Gemini · OpenRouter · RapidAPI
> Live at: **https://railway-rag.onrender.com**

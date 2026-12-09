# RAG Backend

A FastAPI backend for document processing, question answering, and interview booking. It provides two main workflows:

1. **Document Ingestion API** – upload `.pdf` / `.txt` files, extract text, split the content using one of two selectable chunking strategies, generate embeddings, store vectors in **Qdrant**, and save document metadata in **SQL** (SQLite by default).

2. **Conversational RAG API** – handle questions about uploaded documents using vector search and Gemini, support follow-up questions through **Redis** chat memory, and provide interview booking based on the user's name, email, date, and time. Booking details are validated and stored in the SQL database.

## Architecture

```
POST /api/v1/documents                         POST /api/v1/chat
        │                                              │
  extract text (PyMuPDF / txt)               load history + booking draft (Redis)
        │                                              │
  chunk: "fixed" or "sentence"               LLM: intent = book | question ?
        │                                       │                    │
  embed chunks (Gemini)                    booking path          question path
        │                                  validate fields       rewrite follow-up
  vectors → Qdrant                         ask for missing        embed → search Qdrant
  metadata → SQL                           save to SQL            grounded prompt → LLM
                                                │                    │
                                          save messages to Redis memory
```

## Project layout

```
app/
  main.py            app factory
  container.py       builds and wires all services
  schemas.py         request/response models (pydantic)
  api/               ingestion.py, chat.py, deps.py   (thin HTTP layer)
  services/          extraction, chunking, embeddings, vector_store,
                     llm, memory, booking, rag, ingestion   (all logic)
  db/                models.py, session.py            (SQLAlchemy)
  core/config.py     settings from environment
tests/               26 tests (fake LLM, in-memory Qdrant/Redis/SQLite)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then put your GEMINI_API_KEY in it
docker compose up -d                                  # starts Qdrant (6333) and Redis (6379)
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for the interactive API docs.

No Docker? Leave `QDRANT_URL` empty in `.env` to use a local on-disk Qdrant, and run a Redis server any way you like.

## Example calls

```bash
# 1. Upload a document (strategy: fixed | sentence)
curl -F "file=@notes.pdf" -F "strategy=sentence" -F "chunk_size=800" -F "overlap=100" \
     http://localhost:8000/api/v1/documents

# 2. Ask a question
curl -X POST http://localhost:8000/api/v1/chat -H "Content-Type: application/json" \
     -d '{"session_id":"demo","message":"What is this document about?"}'

# 3. Follow-up (memory resolves "it")
curl -X POST http://localhost:8000/api/v1/chat -H "Content-Type: application/json" \
     -d '{"session_id":"demo","message":"Who wrote it?"}'

# 4. Book an interview (details can arrive over several messages)
curl -X POST http://localhost:8000/api/v1/chat -H "Content-Type: application/json" \
     -d '{"session_id":"demo","message":"I would like to book an interview"}'
curl -X POST http://localhost:8000/api/v1/chat -H "Content-Type: application/json" \
     -d '{"session_id":"demo","message":"I am Swati Shah, swati@example.com, next Monday at 2pm"}'

# 5. See stored bookings
curl http://localhost:8000/api/v1/bookings
```

## Tests and type checks

```bash
pytest -q          # 26 tests, no API key needed
mypy app tests     # strict mode
```

## Design decisions

- **Custom RAG, not a chain.** `services/rag.py` does retrieval, prompt building and generation explicitly.
- **LLM reads, code validates.** For bookings the LLM only extracts fields; email, date (must be in the
  future) and time are validated in Python before anything is saved.
- **Swappable parts.** `Embedder` and `LLM` are small protocols; Gemini is the default implementation and
  the tests use fakes.
- **Chat memory in Redis**, one list per `session_id`, trimmed to the last N turns and expiring after 24 h.
- **Two chunkers**: `fixed` (character windows with overlap) and `sentence` (whole sentences packed up to a size limit).

## Known limitations

- Scanned PDFs (images without text) are rejected; there is no OCR.
- Retrieval is vector-only (no keyword/hybrid search or re-ranking).
- The booking flow does not check for double-booked time slots.
- Authentication and rate limiting are not included.

# SourceLens - AI-Based Knowledge Retrieval Platform with Query Resolution

> **Ask. Explore. Understand.**

SourceLens is an AI-based knowledge retrieval platform that enables natural language question answering over organizational documents. The system uses semantic vector search combined with large language model generation to provide grounded, citation-backed answers with transparency into the retrieval and generation process.

## Features

- **Multi-Format Document Ingestion:** Support for PDF, DOCX, TXT, and CSV with automatic text extraction
- **Semantic Retrieval:** Local embedding generation (BAAI/bge-small-en-v1.5) with FAISS vector indexing
- **Multi-Agent Workflow:** LangGraph orchestration with specialized agents for classification, clarification, retrieval, generation, and grounding
- **Evidence Sufficiency:** LLM-based evaluation with abstention when evidence is insufficient
- **Grounded Responses:** Answers with explicit citations to source documents
- **Confidence Scoring:** Multi-factor confidence calculation (HIGH, MODERATE, LOW)
- **Multi-Turn Conversations:** Contextual follow-up support with reference resolution
- **Voice Interaction:** Web Speech API for speech recognition and synthesis
- **Analytics Dashboard:** Query pattern analysis and knowledge gap detection
- **Cost Efficiency:** Local embeddings reduce external API dependency

## Architecture

SourceLens follows a client-server architecture:

- **Frontend (`sourcelens-frontend`):** Next.js-based web application with React components
- **Backend (`sourcelens-backend` / `SourceLens API`):** FastAPI-based REST API with LangGraph workflow orchestration
- **Storage:** JSON-based file storage for documents/chunks/conversations, SQLite for analytics, FAISS for vector indexes
- **External Provider:** Google Gemini API for LLM operations

For detailed architecture documentation, see [docs/submission/TECHNICAL_ARCHITECTURE.md](docs/submission/TECHNICAL_ARCHITECTURE.md).

## Technology Stack

### Backend
- Python 3.12+
- FastAPI 0.141.1
- LangGraph 0.6.2
- Google Generative AI 1.42.0
- FAISS-CPU 1.12.0
- PyMuPDF 1.26.1 (PDF parsing)
- python-docx 1.2.0 (DOCX parsing)
- FastEmbed (local embeddings)

### Frontend (`sourcelens-frontend`)
- Next.js 15.5.28
- React 19.1.10
- TypeScript 5.9.3
- Lucide React (icons)
- Playwright 1.65.1 (testing)

## Installation Prerequisites

- Python 3.12 or later
- Node.js 18 or later
- Google Gemini API key

## Environment Configuration

### Clone the Repository

```bash
git clone https://github.com/Siddhu007006/SourceLens.git
cd SourceLens
```

### Backend (`sourcelens-backend`)

1. Create a virtual environment:
```bash
cd backend
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure environment variables:
```bash
copy .env.example .env  # Windows
# cp .env.example .env  # macOS/Linux
```

4. Add your Gemini API key to `backend/.env`:
```env
GEMINI_API_KEY=your_api_key_here
```

### Frontend (`sourcelens-frontend`)

1. Install dependencies:
```bash
cd frontend
npm install
```

2. Configure API URL (optional, defaults to `http://127.0.0.1:8000/api/v1`):
```bash
# Create frontend/.env.local
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000/api/v1
```

## Running the Application

### Backend

```bash
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

SourceLens API documentation available at: http://127.0.0.1:8000/docs

### Frontend (`sourcelens-frontend`)

```bash
cd frontend
npm run dev
```

Open http://localhost:3000 in your browser.

## Running Tests

### Backend Tests

```bash
cd backend
pytest tests/ -v
```

**Current Status:** 640 passed, 1 skipped, 0 failed

### Frontend (`sourcelens-frontend`) Tests

```bash
cd frontend
npx playwright test
```

**Current Status:** 89 passed, 0 failed, 0 skipped

### TypeScript Check

```bash
cd frontend
npm run typecheck
```

**Current Status:** Passed

### Production Build

```bash
cd frontend
npm run build
npm start
```

**Current Status:** Passed

## Evaluation Summary

### C1 Final Evaluation

**Critical Validation Gate:** 4/4 passed ✅
- Answerable queries correctly answered with grounding
- Unavailable queries correctly abstained

**Comprehensive Evaluation:** 40/60 executed ⚠️
- Execution success rate: 66.7%
- Provider-blocked: 33.3% (20 cases blocked by 503 UNAVAILABLE errors)

**Metrics (40/60 cases):**
- Abstention accuracy: 83.3% (excellent)
- Clarification accuracy: 77.5% (good)
- Mean latency: 23.51s
- Median latency: 17.25s
- P95 latency: 83.28s

For detailed evaluation results, see [docs/submission/EVALUATION_RESULTS.md](docs/submission/EVALUATION_RESULTS.md).

## Documentation

- [docs/submission/TECHNICAL_ARCHITECTURE.md](docs/submission/TECHNICAL_ARCHITECTURE.md) - Comprehensive technical architecture documentation
- [docs/submission/PROJECT_REPORT.md](docs/submission/PROJECT_REPORT.md) - Academic project report
- [docs/submission/EVALUATION_RESULTS.md](docs/submission/EVALUATION_RESULTS.md) - Detailed evaluation results
- [docs/submission/DEMONSTRATION_GUIDE.md](docs/submission/DEMONSTRATION_GUIDE.md) - Step-by-step demonstration guide
- [docs/submission/UNRESOLVED_LIMITATIONS.md](docs/submission/UNRESOLVED_LIMITATIONS.md) - Known limitations and issues
- [docs/submission/SUBMISSION_ARTIFACTS.md](docs/submission/SUBMISSION_ARTIFACTS.md) - Submission artifacts checklist

## API Endpoints

All endpoints use `/api/v1` prefix.

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/documents/upload` | Upload document (PDF, DOCX, TXT, CSV) |
| GET | `/documents` | List all documents |
| DELETE | `/documents/{document_id}` | Delete document |
| POST | `/query` | Submit question for resolution |
| GET | `/conversations` | List conversations |
| GET | `/conversations/{id}` | Get conversation details |
| GET | `/analytics` | Get analytics data |

For detailed API documentation, see [docs/submission/TECHNICAL_ARCHITECTURE.md](docs/submission/TECHNICAL_ARCHITECTURE.md#api-documentation).

## Known Limitations

1. **Provider Dependency:** System depends on Gemini API for LLM operations. Free Tier quota (500 requests/day) limits usage.

2. **Provider Instability:** Frequent 503 UNAVAILABLE errors from Gemini API can block evaluation and usage.

3. **Incomplete Evaluation:** 20/60 evaluation cases blocked by provider instability; 7 multi-turn scenarios not executed.

4. **Local Embedding Model:** BAAI/bge-small-en-v1.5 is smaller than state-of-the-art models.

5. **Index Rebuild:** Deleting documents requires full FAISS index rebuild.

6. **No User Authentication:** No user accounts or access control.

7. **Limited Voice Support:** Web Speech API has limited browser support.

## Security and Data Handling

- Never commit `.env` or real provider credentials to version control
- Runtime documents, vectors, metadata, and conversation history stored in `backend/storage/` (gitignored)
- Uploaded originals parsed in-memory; extracted chunk text and metadata persisted
- Conversation history stored by session ID with configurable limit

## Repository Structure

```
.
├── backend/
│   ├── app/
│   │   ├── agents/              # Agent implementations
│   │   ├── api/                 # FastAPI routes
│   │   ├── core/                # Configuration, exceptions, logging
│   │   ├── generation/          # Response generation, grounding
│   │   ├── graph/               # LangGraph workflow
│   │   ├── ingestion/           # Document parsing and chunking
│   │   ├── models/              # Data schemas
│   │   ├── retrieval/           # Vector search and reranking
│   │   ├── storage/             # Persistence layer
│   │   └── analytics/           # Analytics recording
│   ├── evaluation/              # Evaluation scripts and results
│   ├── storage/                 # Runtime data (gitignored)
│   ├── tests/                   # Backend tests
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── app/                     # Next.js app router
│   ├── components/              # React components
│   ├── lib/                     # Utilities and API client
│   ├── tests/                   # Playwright tests
│   └── package.json
├── docs/
│   └── submission/              # Submission documentation
│       ├── TECHNICAL_ARCHITECTURE.md
│       ├── PROJECT_REPORT.md
│       ├── EVALUATION_RESULTS.md
│       ├── DEMONSTRATION_GUIDE.md
│       ├── UNRESOLVED_LIMITATIONS.md
│       └── SUBMISSION_ARTIFACTS.md
└── README.md
```

## License

This project is developed for academic purposes as part of the Infosys Springboard program.

## Acknowledgments

- Google Generative AI for LLM services
- LangChain/LangGraph for workflow orchestration
- FAISS by Meta for vector similarity search
- BAAI for the bge-small-en-v1.5 embedding model
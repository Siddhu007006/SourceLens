# SourceLens Technical Architecture Documentation

- **Product:** SourceLens — *Ask. Explore. Understand.*
- **Official Academic Title:** AI-Based Knowledge Retrieval Platform with Query Resolution
- **Repository:** https://github.com/Siddhu007006/SourceLens

## System Overview

### Problem Addressed

Organizations accumulate large volumes of documents across multiple domains (HR policies, IT procedures, academic administration, etc.). Finding specific information across these documents is time-consuming and error-prone. Traditional keyword search fails to understand semantic meaning, requires exact terminology, and cannot synthesize answers from multiple sources.

### System Objectives

SourceLens is an AI-based knowledge retrieval platform that:
- Accepts natural language questions from users
- Retrieves relevant information from ingested documents
- Generates grounded, citation-backed answers
- Provides transparency into the retrieval and generation process
- Detects knowledge gaps when information is unavailable
- Supports multi-turn conversations with contextual understanding
- Includes voice interaction capabilities
- Provides analytics on query patterns and knowledge gaps

### Scope and Major Capabilities

**Document Ingestion:**
- Supported formats: PDF, DOCX, TXT, CSV
- Automatic text extraction and normalization
- Semantic chunking (700 tokens, 100 token overlap)
- Local embedding generation (BAAI/bge-small-en-v1.5, 384 dimensions)
- FAISS vector indexing
- Document domain assignment (HR, IT Support, Academic Administration)
- Persistent metadata storage

**Query Resolution:**
- Multi-agent LangGraph workflow orchestration
- Query classification (factual, procedural, comparative, ambiguous)
- Contextual reference resolution for follow-up questions
- Query refinement for ambiguous queries
- Evidence sufficiency evaluation with abstention
- Grounded response generation with citations
- Confidence scoring (HIGH, MODERATE, LOW)
- Clarification routing for ambiguous queries
- Retry with query rewriting for unsupported answers

**Conversation Management:**
- Persistent conversation history
- Contextual follow-up support
- Independent conversation isolation
- Conversation restoration

**Analytics:**
- Query pattern analysis
- Knowledge gap detection
- Resolution status tracking
- Domain-based filtering

**Voice Interaction:**
- Web Speech API for recognition
- Speech synthesis for answer playback
- Pause/resume/stop controls
- Language configuration

### Technology Stack

**Backend:**
- Python 3.12+
- FastAPI 0.141.1 (web framework)
- Uvicorn 0.37.0 (ASGI server)
- LangGraph 0.6.2 (workflow orchestration)
- Google Generative AI 1.42.0 (LLM provider)
- FAISS-CPU 1.12.0 (vector similarity search)
- NumPy 2.2.6 (numerical operations)
- PyMuPDF 1.26.1 (PDF parsing)
- python-docx 1.2.0 (DOCX parsing)
- FastEmbed (local embeddings)
- SQLite (persistence via JSON files)

**Frontend:**
- Next.js 15.5.28 (React framework)
- React 19.1.10
- TypeScript 5.9.3
- Lucide React (icons)
- React Markdown (answer rendering)
- Playwright 1.65.1 (E2E testing)

**Testing:**
- Pytest 8.4.2
- Playwright 1.65.1

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         Frontend (Next.js)                   │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │  Chat    │  │ Documents│  │ History  │  │ Analytics │  │
│  │Workspace │  │ Workspace│  │          │  │ Dashboard│  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  │
│       │             │             │             │         │
│       └─────────────┴─────────────┴─────────────┘         │
│                            │                                │
│                      REST API Client                       │
└────────────────────────────┼──────────────────────────────┘
                             │
                    HTTP (FastAPI)
                             │
┌────────────────────────────┼──────────────────────────────┐
│                      Backend (FastAPI)                      │
│  ┌────────────────────────────────────────────────────┐   │
│  │           API Routes (FastAPI)                       │   │
│  │  - /api/v1/documents (upload, list, delete)         │   │
│  │  - /api/v1/query (question submission)              │   │
│  │  - /api/v1/conversations (history, restoration)      │   │
│  │  - /api/v1/analytics (query patterns, gaps)          │   │
│  └───────────────────────────┬────────────────────────────┘   │
│                            │                                  │
│  ┌──────────────────────────▼────────────────────────────┐   │
│  │         LangGraph Query Workflow                       │   │
│  │  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐    │   │
│  │  │Classify│→ │Rewrite │→ │Retrieve│→ │Rerank │    │   │
│  │  └────────┘  └────────┘  └────────┘  └────────┘    │   │
│  │  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐    │   │
│  │  │Filter  │→ │Suffice │→ │Generate│→ │Ground │    │   │
│  │  └────────┘  └────────┘  └────────┘  └────────┘    │   │
│  └───────────────────────────┬────────────────────────────┘   │
│                            │                                  │
│  ┌──────────────────────────▼────────────────────────────┐   │
│  │              Storage Layer                              │   │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐             │   │
│  │  │Documents │  │FAISS     │  │Conversation│            │   │
│  │  │(JSON)    │  │Indexes   │  │(JSON)     │             │   │
│  │  └──────────┘  └──────────┘  └──────────┘             │   │
│  └───────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
                             │
                    External Providers
                    ┌─────────────────┐
                    │  Gemini API     │
                    │  (Classification │
                    │   Generation    │
                    │   Grounding)    │
                    └─────────────────┘
```

## Document Ingestion Pipeline

### Supported Formats

- **PDF:** PyMuPDF (pymupdf) for text extraction
- **DOCX:** python-docx for text extraction
- **TXT:** Direct file reading
- **CSV:** Text extraction from CSV files

### Upload and Validation

**Endpoint:** `POST /api/v1/documents/upload`

**Validation:**
- File size limits (configured in settings)
- File type validation (extension check)
- Text extraction verification
- Duplicate document detection (by filename)

### Document Parsing

**PDF Parsing (PyMuPDF):**
```python
# Extract text from all pages
document = fitz.open(file_path)
text = ""
for page in document:
    text += page.get_text()
```

**DOCX Parsing (python-docx):**
```python
# Extract text from paragraphs
doc = Document(file_path)
text = "\n".join(para.text for para in doc.paragraphs)
```

### Text Normalization

**Operations:**
- Whitespace normalization
- Special character handling
- Encoding conversion (UTF-8)
- Section boundary detection

### Chunking

**Configuration:**
- Chunk size: 700 tokens
- Chunk overlap: 100 tokens
- Tokenizer: BAAI/bge-small-en-v1.5 tokenizer

**Strategy:**
1. Normalize text
2. Split into sections by headers (if available)
3. Tokenize each section
4. Create overlapping chunks of 700 tokens
5. Preserve section boundaries when possible

### Embedding Generation

**Model:** BAAI/bge-small-en-v1.5
**Dimensions:** 384
**Provider:** Local (FastEmbed with ONNX Runtime)
**Execution:** CPU-only (GPU disabled for compatibility)

**Rate Limiting:**
- Configurable requests per minute (default: 60)
- Configurable tokens per minute (default: 100,000)
- Configurable requests per day (default: 15,000)

### Metadata Persistence

**Document Metadata (documents.json):**
```json
{
  "document_id": "uuid",
  "filename": "document.pdf",
  "file_size_bytes": 12345,
  "chunk_count": 15,
  "domain": "HR",
  "created_at": "ISO-8601 timestamp",
  "indexed": true
}
```

**Chunk Metadata (chunks.json):**
```json
{
  "chunk_id": "uuid",
  "document_id": "uuid",
  "chunk_index": 0,
  "text": "chunk text...",
  "page_number": 1,
  "section": "section name"
}
```

### FAISS Indexing

**Index Type:** IndexFlatIP (inner product)
**Dimensions:** 384
**Storage:** File-based (faiss.index)

**Operations:**
- `add(vectors)`: Add embeddings to index
- `search(query_vector, k)`: Retrieve top-k similar vectors
- `save(file_path)`: Persist index to disk
- `load(file_path)`: Load index from disk

**Isolation:**
- One index per document set
- Separate FAISS files for different document collections
- Index file path: `{storage_path}/indexes/{index_id}.faiss`

### Document Domain Assignment

**Supported Domains:**
- HR (Human Resources)
- IT Support
- Academic Administration

**Assignment Method:**
- Manual assignment during upload
- Stored in document metadata
- Used for analytics filtering
- Not used for retrieval (retrieval is document-agnostic)

### Document Deletion Behavior

**Process:**
1. Remove document metadata from documents.json
2. Remove chunk metadata from chunks.json
3. Remove chunks from FAISS index (requires index rebuild)
4. Delete source file (optional)

**Index Rebuild:**
- When document is deleted, FAISS index is rebuilt from remaining documents
- All embeddings regenerated (time-intensive for large document sets)

## Multi-Agent Query Resolution Pipeline

### Query Understanding

**Input:** User question string
**Output:** Structured query understanding

**Steps:**
1. Validation (empty check, length check)
2. Conversation history loading
3. Pending clarification response processing (if applicable)

### Conversation Memory Retrieval

**Storage:** JSON file per conversation
**Key Fields:**
- conversation_id
- document_ids (scoped documents)
- exchanges (query-response pairs with metadata)
- created_at, updated_at

**Retrieval Scope:**
- By conversation_id
- Returns last N exchanges (configurable, default: 5)
- Includes query, answer, citations, grounding status

### Contextual Reference Resolution

**Agent:** Clarification Agent (`app/agents/clarification.py`)

**Process:**
1. Detect pronouns and ambiguous references ("it", "that", "this")
2. Search conversation history for antecedents
3. Resolve references to specific entities from previous context
4. If multiple plausible antecedents: request clarification
5. If no antecedent found: request clarification

**Example:**
- User: "What is the VPN password?"
- System: [Provides answer]
- User: "How do I change it?"
- System: Resolves "it" → "VPN password", then answers

### Query Refinement

**Agent:** Query Rewriter (`app/generation/query_rewriter.py`)

**Conditions for Rewriting:**
- Query is ambiguous
- Query contains unclear terminology
- Context quality check indicates poor retrieval

**Process:**
1. Send original query + conversation context to Gemini
2. Request rewritten query with clarified intent
3. Replace original query with rewritten version
4. Proceed with retrieval using rewritten query

**Skip Condition:**
- Query is already clear and well-formed (determined by Gemini)

### Classification

**Agent:** Query Classifier (`app/query_classifier.py`)

**Categories:**
- Factual: Specific fact requests ("What is X?")
- Procedural: Process instructions ("How do I X?")
- Comparative: Comparison requests ("Compare X and Y")
- Ambiguous: Unclear intent ("What is the policy?")

**Provider:** Gemini (gemini-3.5-flash-lite)
**Output:** Structured classification with confidence

**Routing:**
- Ambiguous → Clarification Agent
- Factual/Procedural/Comparative → Query Understanding path

### Requirement Extraction

**Agent:** Multi-Part Analyzer (`app/agents/multi_part_analyzer.py`)

**Purpose:** Detect multiple requirements in a single query

**Process:**
1. Analyze query for compound requirements
2. Extract individual requirements
3. Mark as multi-part if >1 requirement detected

**Optimization:** Skipped for simple queries (single requirement)

### Clarification

**Agent:** Clarification Agent (`app/agents/clarification.py`)

**Trigger Conditions:**
- Classification = Ambiguous
- Contextual reference resolution fails
- Query refinement fails

**Response:** Clarification question requesting user to specify intent

**Storage:** Clarification state stored with timeout (30 minutes)

### Semantic Retrieval

**Agent:** Retrieval Agent (`app/retrieval/vector_store.py`)

**Process:**
1. Generate embedding for query (local model)
2. Search FAISS index (Top-K: 20)
3. Return candidate chunks with similarity scores

**Similarity Metric:** Inner product (FAISS IndexFlatIP)
**Threshold:** 0.25 (minimum similarity for inclusion)

### Ranking and Context Filtering

**Reranker:** Cross-encoder reranking (`app/retrieval/reranker.py`)

**Process:**
1. Rerank top-20 candidates using cross-encoder
2. Select top-5 chunks
3. Filter by domain (if domain specified)
4. Filter by relevance threshold

**Optimization:** Batch metadata loading (20x reduction in database round-trips)

### Evidence Sufficiency

**Agent:** Evidence Sufficiency Evaluator (`app/generation/sufficiency.py`)

**Purpose:** Determine if retrieved evidence is sufficient to answer the question

**Process:**
1. Send query + selected chunks to Gemini
2. Request sufficiency assessment
3. Return: sufficient, partial, or insufficient

**Outcomes:**
- Sufficient → Proceed to generation
- Partial → Proceed to generation with warning
- Insufficient → Abstain (return "insufficient information" message)

**Optimization:** Skipped for queries with no selected chunks (immediate insufficient)

### Grounded Response Generation

**Agent:** Response Generator (`app/generation/generator.py`)

**Process:**
1. Send query + sufficient evidence to Gemini
2. Request grounded answer with citations
3. Receive response with inline citations ([S1], [S2], etc.)
4. Parse citations and map to chunk IDs

**Provider:** Gemini (gemini-3.5-flash-lite)
**Temperature:** 0.3 (low temperature for factual responses)

### Confidence and Citation Handling

**Confidence Calculation:** Numeric Confidence Scorer (`app/numeric_confidence.py`)

**Factors:**
- Grounding status (supported > partially_supported > unsupported)
- Answer confidence score from LLM
- Citation count
- Retrieval similarity scores

**Levels:**
- HIGH: >0.6
- MODERATE: 0.3-0.6
- LOW: <0.3

**Citation Mapping:**
- LLM returns inline citations: [S1], [S2], etc.
- Backend maps S1 → chunk_id in selected_chunks
- Frontend displays citation with document info

### Conversation Persistence

**Storage:** JSON file per conversation

**Structure:**
```json
{
  "conversation_id": "uuid",
  "document_ids": ["uuid1", "uuid2"],
  "exchanges": [
    {
      "query": "user question",
      "answer": "system answer",
      "citations": [...],
      "grounding_status": "supported",
      "confidence": "HIGH",
      "timestamp": "ISO-8601"
    }
  ],
  "created_at": "ISO-8601",
  "updated_at": "ISO-8601"
}
```

### Analytics Recording

**Agent:** Analytics Recorder (`app/analytics/recorder.py`)

**Tracked Metrics:**
- Query text and classification
- Resolution status (answered, abstained, clarified, failed)
- Document scope
- Citations count
- Retrieval count
- Error occurrence
- Provider error flag
- Processing duration

**Storage:** SQLite database (analytics.db)

**Resolution Status Classification:**
- Answered: Successful generation with grounding
- Abstained: Insufficient evidence
- Clarified: Clarification requested
- Provider Failure: Provider error (503, 429, etc.)
- System Failure: Application error

## Storage Architecture

### Document Metadata Storage

**File:** `{storage_path}/documents.json`

**Schema:**
```json
{
  "document_id": "uuid",
  "filename": "document.pdf",
  "file_size_bytes": 12345,
  "chunk_count": 15,
  "domain": "HR",
  "created_at": "2024-01-01T00:00:00Z",
  "indexed": true
}
```

**Isolation:** One global documents.json for all documents

### Vector Index Storage

**File:** `{storage_path}/indexes/{index_id}.faiss`

**Schema:** Binary FAISS index file

**Isolation:** One index per document set (typically one global index)

**Rebuild Strategy:** Full rebuild on document deletion

### Conversation Records

**File:** `{storage_path}/conversations/{conversation_id}.json`

**Schema:** See "Conversation Persistence" above

**Isolation:** One file per conversation
**Cleanup:** Expired clarification states cleaned up periodically

### Clarification Records

**File:** `{storage_path}/clarification_states/{conversation_id}.json`

**Schema:**
```json
{
  "conversation_id": "uuid",
  "clarification_question": "What specifically...?",
  "created_at": "ISO-8601",
  "expires_at": "ISO-8601"
}
```

**Isolation:** One file per pending clarification
**Cleanup:** Expired states removed on conversation load

### Analytics Records

**File:** `{storage_path}/analytics.db` (SQLite)

**Schema:**
```sql
CREATE TABLE queries (
    id INTEGER PRIMARY KEY,
    event_id TEXT UNIQUE,
    original_query TEXT,
    conversation_id TEXT,
    document_ids TEXT,
    query_type TEXT,
    resolution_status TEXT,
    citations_count INTEGER,
    retrieved_count INTEGER,
    processing_duration_seconds REAL,
    error_occurred BOOLEAN,
    is_provider_error BOOLEAN,
    failure_category TEXT,
    timestamp DATETIME
);
```

**Isolation:** One global SQLite database

### Knowledge Gap Detection

**Method:** Analytics query aggregation

**Query:**
```sql
SELECT
    original_query,
    COUNT(*) as frequency,
    resolution_status
FROM queries
WHERE resolution_status = 'abstained'
GROUP BY original_query
ORDER BY frequency DESC
LIMIT 50
```

**Display:** Top 50 most frequently abstained queries in analytics dashboard

**Storage:** Computed on-demand from analytics.db

## Frontend Architecture

### Main Application Components

**Pages:**
- `/` - Chat workspace (main query interface)
- `/documents` - Document management
- `/history` - Conversation history
- `/analytics` - Analytics dashboard

**Layout Components:**
- Sidebar (navigation)
- Main content area
- Response transparency panel (collapsible)

### Chat Workspace

**Components:**
- Query input (text field with voice button)
- Conversation display (query-response pairs)
- Evidence panel (citations, grounding, confidence)
- Voice controls (record, stop, playback)

**State Management:**
- React hooks for local state
- API client for backend communication
- Conversation ID management

### Documents Workspace

**Components:**
- File upload (drag-and-drop, file picker)
- Document list (table with metadata)
- Domain assignment (dropdown)
- Delete confirmation (modal)

**Operations:**
- Upload documents
- View document metadata
- Assign domain
- Delete documents

### History

**Components:**
- Conversation list (card layout)
- Search/filter (by date, domain)
- Restore conversation (click to open in chat workspace)
- Delete conversation (with confirmation)

### Analytics Dashboard

**Components:**
- Query pattern charts (bar chart)
- Resolution status distribution (pie chart)
- Knowledge gap table (top 50)
- Domain filter (dropdown)
- Date range filter (date picker)

**Data Source:** `/api/v1/analytics` endpoint

### Response Evidence Panel

**Components:**
- Grounding status badge (supported/partially_supported/unsupported)
- Confidence score (HIGH/MODERATE/LOW)
- Citations list (document name, page, excerpt)
- Workflow events (stage timing, retry count)

**Display:** Collapsible panel on right side of chat workspace

### Voice Interaction

**Recognition:**
- Web Speech API (`webkitSpeechRecognition`)
- Start/stop controls
- Interim results display
- Language configuration (en-US default)

**Synthesis:**
- Web Speech API (`speechSynthesis`)
- Playback controls (play, pause, resume, stop)
- Voice selection (browser voices)
- Language configuration

**Fallback:** Graceful degradation if browser doesn't support Web Speech API

### API Client

**Base URL:** Configurable (default: `http://127.0.0.1:8000/api/v1`)

**Methods:**
- `POST /query` - Submit question
- `GET /documents` - List documents
- `POST /documents/upload` - Upload document
- `DELETE /documents/{id}` - Delete document
- `GET /conversations` - List conversations
- `GET /conversations/{id}` - Get conversation details
- `GET /analytics` - Get analytics data

**Error Handling:**
- HTTP error status codes
- JSON error responses
- User-friendly error messages

## API Documentation

### Endpoints

#### POST /api/v1/query

Submit a natural language question for resolution.

**Request:**
```json
{
  "question": "How many days of sick leave do I get?",
  "conversation_id": "optional-uuid",
  "document_ids": ["optional-document-uuid"]
}
```

**Response (Success):**
```json
{
  "conversation_id": "uuid",
  "clarification_required": false,
  "answer": "Employees are entitled to 10 days of paid sick leave per calendar year [S1].",
  "citations": [
    {
      "document_id": "uuid",
      "filename": "hr_leave_policies.pdf",
      "page_number": 1,
      "section": "Sick Leave Policy",
      "chunk_id": "uuid",
      "excerpt": "Sick Leave Policy\nEmployees are entitled to 10 days..."
    }
  ],
  "confidence": "HIGH",
  "answer_confidence_score": 0.75,
  "grounding_status": "supported",
  "query_type": "factual",
  "query_classification_confidence": 0.95,
  "retrieval_metadata": {
    "candidate_count": 20,
    "reranked_count": 5,
    "selected_count": 5,
    "rewrite_applied": false,
    "rewritten_query": null,
    "retry_count": 0
  },
  "transparency": {
    "events": [...],
    "stage_durations": {...}
  }
}
```

**Response (Clarification Required):**
```json
{
  "conversation_id": "uuid",
  "clarification_required": true,
  "answer": "What type of leave are you asking about (annual, sick, parental)?",
  "citations": [],
  "confidence": "LOW",
  "grounding_status": "clarification_required"
}
```

**Response (Insufficient Evidence):**
```json
{
  "conversation_id": "uuid",
  "clarification_required": false,
  "answer": "The loaded knowledge base does not contain sufficient information to answer your question about X.",
  "citations": [],
  "confidence": "LOW",
  "grounding_status": "insufficient_context"
}
```

**Error Responses:**
- `400 Bad Request`: Invalid input
- `500 Internal Server Error`: Application error
- `502 Bad Gateway`: Provider error
- `503 Service Unavailable`: Provider unavailable
- `504 Gateway Timeout`: Provider timeout

#### GET /api/v1/documents

List all uploaded documents.

**Response:**
```json
{
  "documents": [
    {
      "document_id": "uuid",
      "filename": "hr_policies.pdf",
      "file_size_bytes": 12345,
      "chunk_count": 15,
      "domain": "HR",
      "created_at": "2024-01-01T00:00:00Z"
    }
  ]
}
```

#### POST /api/v1/documents/upload

Upload a document for ingestion.

**Request:** `multipart/form-data`
- `file`: Document file (PDF, DOCX, TXT, CSV)
- `domain`: Document domain (HR, IT Support, Academic Administration)

**Response:**
```json
{
  "document_id": "uuid",
  "filename": "hr_policies.pdf",
  "chunk_count": 15,
  "domain": "HR",
  "indexed": true
}
```

#### DELETE /api/v1/documents/{document_id}

Delete a document and its chunks.

**Response:** `204 No Content`

#### GET /api/v1/conversations

List all conversations.

**Query Parameters:**
- `limit`: Maximum number of conversations (default: 50)
- `offset`: Pagination offset (default: 0)

**Response:**
```json
{
  "conversations": [
    {
      "conversation_id": "uuid",
      "created_at": "2024-01-01T00:00:00Z",
      "updated_at": "2024-01-01T01:00:00Z",
      "exchange_count": 5
    }
  ]
}
```

#### GET /api/v1/conversations/{conversation_id}

Get conversation details including all exchanges.

**Response:**
```json
{
  "conversation_id": "uuid",
  "document_ids": ["uuid1", "uuid2"],
  "exchanges": [
    {
      "query": "What is the leave policy?",
      "answer": "The leave policy includes...",
      "citations": [...],
      "grounding_status": "supported",
      "confidence": "HIGH",
      "timestamp": "2024-01-01T00:00:00Z"
    }
  ],
  "created_at": "2024-01-01T00:00:00Z",
  "updated_at": "2024-01-01T01:00:00Z"
}
```

#### GET /api/v1/analytics

Get analytics data for the dashboard.

**Query Parameters:**
- `domain`: Filter by domain (optional)
- `start_date`: Filter by start date (optional)
- `end_date`: Filter by end date (optional)

**Response:**
```json
{
  "query_patterns": {
    "total_queries": 100,
    "by_type": {
      "factual": 60,
      "procedural": 25,
      "comparative": 10,
      "ambiguous": 5
    }
  },
  "resolution_status": {
    "answered": 80,
    "abstained": 15,
    "clarified": 3,
    "failed": 2
  },
  "knowledge_gaps": [
    {
      "query": "What is the blockchain policy?",
      "frequency": 5
    }
  ]
}
```

## Configuration and Deployment

### Environment Variables

**Backend (.env):**
```env
# Gemini API Configuration
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=text-embedding-004

# Local Embedding Configuration
USE_LOCAL_EMBEDDINGS=true
LOCAL_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

# Rate Limiting
EMBEDDING_RPM_LIMIT=60
EMBEDDING_TPM_LIMIT=100000
EMBEDDING_RPD_LIMIT=15000
EMBEDDING_BATCH_SIZE=32

# Storage
STORAGE_PATH=./storage

# Retrieval Configuration
CHUNK_SIZE=700
CHUNK_OVERLAP=100
TOP_K=20
RERANK_TOP_K=5
SIMILARITY_THRESHOLD=0.25
```

**Frontend (.env.local):**
```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000/api/v1
```

### Provider Configuration

**Gemini API:**
- Model: gemini-3.5-flash-lite
- Embedding Model: text-embedding-004 (if not using local embeddings)
- Temperature: 0.3 (generation)
- Retry Strategy: Exponential backoff with jitter
- Max Retries: 4

### Local Embedding Settings

**Model:** BAAI/bge-small-en-v1.5
**Dimensions:** 384
**Provider:** FastEmbed with ONNX Runtime
**Execution:** CPU-only
**Download Location:** System cache (~/.cache/fastembed/)

### Storage Locations

**Backend:**
- Documents: `{storage_path}/documents.json`
- Chunks: `{storage_path}/chunks.json`
- Conversations: `{storage_path}/conversations/`
- Clarification States: `{storage_path}/clarification_states/`
- FAISS Indexes: `{storage_path}/indexes/`
- Analytics: `{storage_path}/analytics.db`

**Default Storage Path:** `./storage` (relative to backend directory)

### Backend and Frontend Dependencies

**Backend (requirements.txt):**
```
fastapi==0.141.1
uvicorn==0.37.0
pydantic==2.13.4
pydantic-settings==2.11.0
python-multipart==0.0.20
google-genai==1.42.0
langgraph==0.6.2
faiss-cpu==1.12.0
numpy==2.2.6
PyMuPDF==1.26.1
python-docx==1.2.0
pytest==8.4.2
httpx==0.28.1
truststore==0.10.5
fastembed
```

**Frontend (package.json):**
```json
{
  "dependencies": {
    "lucide-react": "^1.84.0",
    "next": "^15.5.28",
    "react": "^19.1.10",
    "react-dom": "^19.1.10",
    "react-markdown": "^9.1.0",
    "remark-gfm": "^4.0.1"
  },
  "devDependencies": {
    "@playwright/test": "^1.65.1",
    "@types/node": "22.19.1",
    "@types/react": "19.2.7",
    "@types/react-dom": "19.2.3",
    "typescript": "5.9.3"
  }
}
```

### Startup Commands

**Backend:**
```bash
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Frontend:**
```bash
cd frontend
npm run dev
```

**Production Build:**
```bash
cd frontend
npm run build
npm start
```

### Testing Commands

**Backend Tests:**
```bash
cd backend
pytest tests/ -v
```

**Frontend Tests:**
```bash
cd frontend
npx playwright test
```

**TypeScript Check:**
```bash
cd frontend
npm run typecheck
```

### Troubleshooting

**Backend fails to start:**
- Check .env file exists and contains GEMINI_API_KEY
- Verify Python 3.12+ is installed
- Run `pip install -r requirements.txt`

**Frontend build fails:**
- Run `npm install` to install dependencies
- Check Node.js version (18+ recommended)

**Documents not indexing:**
- Check storage_path directory exists and is writable
- Verify FAISS index file is not corrupted
- Check embedding rate limiting logs

**Provider errors (503, 429):**
- Check Gemini API key is valid
- Verify quota limits (Free Tier: 500 requests/day)
- Reduce request rate if hitting rate limits

**Voice not working:**
- Check browser supports Web Speech API (Chrome/Edge recommended)
- Verify microphone permissions are granted
- Check speaker is connected and not muted
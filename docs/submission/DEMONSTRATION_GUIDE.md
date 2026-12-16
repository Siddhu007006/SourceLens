# SourceLens Demonstration Guide

This guide provides step-by-step instructions for demonstrating SourceLens using the three knowledge domains: HR, IT Support, and Academic Administration.

## Prerequisites

1. Backend server running at `http://127.0.0.1:8000`
2. Frontend running at `http://localhost:3000`
3. Sample documents uploaded (see Document Setup below)
4. Google Gemini API key configured
5. Chrome or Edge browser (for Web Speech API support)

## Document Setup

Upload representative documents for each domain:

**HR Domain:**
- HR leave policies (PDF)
- HR benefits guide (PDF)
- HR workplace policies (PDF)

**IT Support Domain:**
- IT password management (PDF)
- IT network policies (PDF)
- IT software installation guide (PDF)

**Academic Administration Domain:**
- Academic attendance policies (PDF)
- Academic grading policies (PDF)
- Academic appeal procedures (PDF)

**Upload Process:**
1. Navigate to Documents workspace
2. Click "Upload Documents"
3. Select files (drag-and-drop or file picker)
4. Assign domain from dropdown (HR, IT Support, Academic Administration)
5. Click "Upload"
6. Verify successful indexing (chunk count displayed)

## Demonstration Workflows

### Workflow 1: Launch SourceLens

1. Open browser to `http://localhost:3000`
2. Verify chat workspace loads
3. Verify document list is visible in sidebar
4. Verify navigation (Chat, Documents, History, Analytics) works

### Workflow 2: Upload Representative Documents

1. Navigate to Documents workspace
2. Upload HR leave policies PDF
3. Assign domain: HR
4. Upload IT password management PDF
5. Assign domain: IT Support
6. Upload Academic attendance policies PDF
7. Assign domain: Academic Administration
8. Verify all documents show in list with correct chunk counts

### Workflow 3: Factual Question

**Query:** "How many days of sick leave are employees entitled to per year?"

**Expected Behavior:**
- System returns answer: "Employees are entitled to 10 days of paid sick leave per calendar year [S1]."
- Citation displayed with document name and page number
- Grounding status: supported
- Confidence: HIGH

**Demonstration Points:**
- Natural language input
- Semantic retrieval (not keyword match)
- Citation with source reference
- Confidence indicator

### Workflow 4: Procedural Question

**Query:** "How do I reset my password?"

**Expected Behavior:**
- System returns step-by-step password reset procedure
- Citations to relevant IT policy sections
- Grounding status: supported
- Confidence: MODERATE or HIGH

**Demonstration Points:**
- Procedural query understanding
- Multi-step procedure synthesis
- Citations for each step

### Workflow 5: Comparative Question

**Query:** "Compare wired and wireless network access"

**Expected Behavior:**
- System returns comparison of wired vs wireless access
- Differences highlighted
- Citations from network policy document
- Grounding status: supported
- Confidence: LOW or MODERATE

**Demonstration Points:**
- Comparative query understanding
- Synthesis from multiple sections
- Structured comparison output

### Workflow 6: Unavailable Information Abstention

**Query:** "What is the blockchain password policy?"

**Expected Behavior:**
- System returns: "The loaded knowledge base does not contain sufficient information to answer your question about blockchain password policy."
- No citations
- Grounding status: insufficient_context
- Confidence: LOW

**Demonstration Points:**
- Evidence sufficiency evaluation
- Honest abstention (no hallucination)
- Clear explanation of unavailability

### Workflow 7: Clarification

**Query:** "What is the policy?"

**Expected Behavior:**
- System requests clarification: "What type of policy are you asking about (leave, attendance, conduct, etc.)?"
- Grounding status: clarification_required
- Confidence: LOW

**Demonstration Points:**
- Ambiguous query detection
- Clarification request generation
- User guidance for refinement

### Workflow 8: Contextual Follow-Up

**First Query:** "What is the VPN password?"
**Follow-Up:** "How do I change it?"

**Expected Behavior:**
- First query: Returns VPN password information
- Follow-up: Resolves "it" to "VPN password", returns password change procedure
- Conversation context preserved

**Demonstration Points:**
- Conversation memory
- Contextual reference resolution
- Follow-up query understanding

### Workflow 9: Conversation History and Restoration

1. Ask multiple questions in a conversation
2. Navigate to History workspace
3. Verify conversation appears in list
4. Click conversation to restore
5. Verify all exchanges reloaded
6. Ask follow-up question in restored conversation

**Demonstration Points:**
- Conversation persistence
- History listing
- Conversation restoration
- Context preservation after restoration

### Workflow 10: Speech Recognition

**Prerequisites:** Microphone permissions granted, Chrome/Edge browser

1. Click microphone icon in query input
2. Speak: "How many days of annual leave do I get?"
3. Verify transcript appears in input field
4. Submit query
5. Verify answer returned

**Demonstration Points:**
- Web Speech API integration
- Real-time transcription
- Voice-to-text accuracy
- Fallback to text input if unsupported

### Workflow 11: Speech Synthesis and Playback Controls

**Prerequisites:** Speaker connected, Chrome/Edge browser

1. Submit a query that returns an answer
2. Click speaker icon to start playback
3. Verify audio playback of answer
4. Click pause button
5. Verify playback pauses
6. Click resume button
7. Verify playback resumes
8. Click stop button
9. Verify playback stops

**Demonstration Points:**
- Web Speech API synthesis
- Playback controls (play, pause, resume, stop)
- Voice selection (if multiple voices available)
- Audio quality

### Workflow 12: Inspect Retrieved Evidence and Citations

1. Submit a query
2. Click evidence panel (right side)
3. Verify citations displayed with:
   - Document name
   - Page number
   - Section (if available)
   - Text excerpt
4. Click citation to view full excerpt
5. Verify grounding status badge
6. Verify confidence score

**Demonstration Points:**
- Evidence transparency
- Citation metadata
- Source verification
- Grounding status display
- Confidence scoring

### Workflow 13: Inspect Confidence and Grounding Information

1. Submit various queries (factual, procedural, unavailable)
2. Observe confidence scores (HIGH, MODERATE, LOW)
3. Observe grounding statuses (supported, partially_supported, insufficient_context)
4. Note correlation between confidence and grounding

**Demonstration Points:**
- Confidence calculation
- Grounding validation
- Multi-factor confidence scoring
- Status badge consistency

### Workflow 14: Open Analytics

1. Navigate to Analytics workspace
2. Verify query pattern chart displays
3. Verify resolution status pie chart displays
4. Verify knowledge gap table displays
5. Verify domain filter works
6. Verify date range filter works

**Demonstration Points:**
- Analytics dashboard
- Query pattern visualization
- Resolution status tracking
- Knowledge gap detection
- Filtering capabilities

### Workflow 15: Demonstrate Filtering

1. In Analytics workspace
2. Select "HR" from domain filter
3. Verify charts update to show HR-only data
4. Select date range (last 7 days)
5. Verify charts update for selected range
6. Reset filters
7. Verify all data displayed

**Demonstration Points:**
- Domain-based filtering
- Date range filtering
- Real-time chart updates
- Filter reset

### Workflow 16: Demonstrate Knowledge Gap Detection

1. Ask several unavailable information questions
2. Navigate to Analytics workspace
3. Scroll to knowledge gap table
4. Verify frequently abstained queries appear
5. Observe frequency counts
6. Note patterns in missing information

**Demonstration Points:**
- Knowledge gap identification
- Frequency aggregation
- Gap pattern analysis
- Documentation improvement insights

## Live vs. Recorded Evidence

**Live Demonstration (Requires Running System):**
- All workflows above (except where noted)
- Real query processing
- Actual API responses
- Live voice interaction

**Recorded Evidence (Screenshots/Logs):**
- Note: No screenshots included in this guide
- Screenshots should be captured during live demonstration
- Logs available in backend storage and analytics database

## Scenarios Requiring Live Provider

All workflows above require the Gemini API to be available. If the provider is unavailable (503 or 429 errors), the system will return error messages or abstain responses.

## Scenarios Requiring Physical Hardware

**Voice Recognition:**
- Requires working microphone
- Requires microphone permissions
- Best tested in Chrome or Edge

**Voice Synthesis:**
- Requires working speakers
- Browser-dependent voice quality
- Best tested in Chrome or Edge

## Presentation Narration

**Introduction (2 minutes):**
- SourceLens is an AI-based knowledge retrieval platform
- Addresses limitations of traditional keyword search
- Uses semantic understanding and LLM generation
- Provides grounded, citation-backed answers

**Architecture Overview (3 minutes):**
- Multi-agent LangGraph workflow
- Specialized agents for classification, clarification, retrieval, generation
- Local embeddings for cost efficiency
- FAISS for vector similarity search
- FastAPI/Next.js full-stack application

**Key Features (5 minutes):**
- Document ingestion (PDF, DOCX, TXT, CSV)
- Semantic retrieval with citations
- Evidence sufficiency with abstention
- Multi-turn conversations
- Voice interaction
- Analytics dashboard

**Demonstration (10 minutes):**
- Walk through workflows 1-16 above
- Emphasize natural language understanding
- Show citation transparency
- Demonstrate abstention behavior
- Show voice interaction
- Display analytics insights

**Technical Contributions (3 minutes):**
- Multi-agent orchestration with LangGraph
- Evidence sufficiency evaluation
- Contextual reference resolution
- Provider failure detection
- Cost-efficient local embeddings

**Limitations and Future Work (2 minutes):**
- Provider dependency and quota limits
- Incomplete evaluation due to provider instability
- No user authentication
- Future enhancements: per-domain indexes, document versioning, user accounts

**Conclusion (1 minute):**
- Successfully delivers functional knowledge retrieval platform
- Achieves 83.3% abstention accuracy for unavailable information
- Achieves 77.5% clarification accuracy
- Suitable for academic project delivery
- Clear path for future enhancements

## Total Demonstration Time

Approximately 25-30 minutes including introduction, demonstration, and conclusion.
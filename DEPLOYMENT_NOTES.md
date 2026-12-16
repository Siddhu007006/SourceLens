# SourceLens — Deployment Notes

- **Product:** SourceLens (*Ask. Explore. Understand.*)
- **Official Academic Title:** AI-Based Knowledge Retrieval Platform with Query Resolution
- **Repository:** https://github.com/Siddhu007006/SourceLens

## Deployment Preparation Status

### Verified Components

✅ **Backend Dependencies (`backend/requirements.txt`, `sourcelens-backend`)**
- All required dependencies are listed
- Added missing dependencies: `fastembed==0.5.0` and `onnxruntime==1.19.2`
- Using `faiss-cpu` for CPU compatibility (not faiss-gpu)

✅ **Frontend Dependencies (`frontend/package.json`, `sourcelens-frontend`)**
- All required dependencies are listed
- Playwright included for testing
- TypeScript included for type checking

✅ **Environment Configuration**
- `backend/.env.example` contains all required variables
- `frontend/.env.example` contains API base URL configuration

✅ **Path Configuration**
- No absolute paths found in source code
- All paths use relative paths or environment variables

### CPU Compatibility Notes

**Local Embeddings Configuration:**
- Default configuration uses Gemini API embeddings (provider-based)
- Local embeddings (FastEmbed) can be enabled by setting `use_local_embeddings=true` in backend/.env
- For CPU-only deployments, set `use_gpu_embeddings=false` in backend/.env
- The BAAI/bge-small-en-v1.5 model is CPU-compatible and lightweight

**GPU Acceleration (Optional):**
- If GPU is available, `use_gpu_embeddings=true` enables CUDA acceleration
- Requires `onnxruntime-gpu` instead of `onnxruntime` (not in requirements.txt by default)
- To enable GPU support, install: `pip install onnxruntime-gpu` and set `use_gpu_embeddings=true`

### Deployment Checklist

0. **Clone Repository:**
   ```bash
   git clone https://github.com/Siddhu007006/SourceLens.git
   cd SourceLens
   ```

1. **Backend Setup (`sourcelens-backend` / SourceLens API):**
   ```bash
   cd backend
   python -m venv .venv
   source .venv/bin/activate  # or .venv\Scripts\Activate.ps1 on Windows
   pip install -r requirements.txt
   cp .env.example .env
   # Edit .env with your GEMINI_API_KEY
   python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

2. **Frontend Setup (`sourcelens-frontend`):**
   ```bash
   cd frontend
   npm install
   cp .env.example .env.local
   # Edit .env.local if backend is not at http://localhost:8000
   npm run build
   npm start
   ```

3. **Production Considerations:**
   - Set appropriate CORS origins in backend/.env
   - Configure file size limits based on requirements
   - Ensure sufficient disk space for document storage and FAISS indexes
   - Monitor Gemini API quota usage (500 requests/day on free tier)

### Known Limitations

1. **Provider Dependency:** System requires Gemini API key for LLM operations
2. **API Quota:** Free tier limited to 500 requests/day
3. **Index Rebuild:** Deleting documents requires full FAISS index rebuild
4. **No Authentication:** No user accounts or access control implemented
5. **Local Storage:** Uses file-based storage (not suitable for distributed deployments)

### Data Persistence

- Documents: `backend/data/storage/documents/`
- Chunks: `backend/data/storage/chunks/`
- Conversations: `backend/data/storage/conversations.sqlite3`
- FAISS Index: `backend/data/index/`
- All storage directories are gitignored

### Backup and Recovery

- Backup the entire `backend/data/` directory to preserve all user data
- SQLite database can be backed up using standard SQLite backup tools
- FAISS indexes can be rebuilt from documents if needed

### Monitoring

- Backend logs available via configured LOG_LEVEL in .env
- Consider implementing health check endpoint for production monitoring
- Monitor API usage to stay within quota limits
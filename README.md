# Amazon AI Research Assistant

A local Streamlit portfolio app for business research, using your existing
Amazon documents from Module 7 and concepts from Module 8.

## Run in VS Code on Windows

1. Extract the ZIP into the existing Generative_AI folder. It creates
   `17_amazon_rag_assistant`.
2. Keep your existing parent `.env` with GOOGLE_API_KEY or GEMINI_API_KEY.
   Do not publish it or API keys.
3. From the Generative_AI terminal, run:

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run .\17_amazon_rag_assistant\app.py --server.port 8502
   ```

   Open http://localhost:8502 if a browser does not open automatically.

## Document collection

The sidebar searches the existing
`07_rag/10_amazon_business_rag` directory for Amazon text documents and text
files in document/data directories. Files are read locally. If automatic
discovery misses the files, upload your three existing Amazon TXT files from
the project. The app never fetches external documents.

The app uses sentence-transformers/all-MiniLM-L6-v2 from your existing local
Hugging Face model cache. It deliberately disables new model downloads.
If you used a different embedding model in your previous RAG project, enter
that exact cached model identifier or local model directory in the sidebar.
The optional RAG_EMBEDDING_MODEL environment variable changes the default.

The standalone app creates a small in-memory NumPy embedding index from the
text documents, rather than assuming a particular FAISS/Chroma storage format.
Chunk counts may differ from the original implementation.

## Research workflow

- **Basic RAG:** question embedding → cosine similarity → relevant chunks →
  Gemini grounded answer.
- **Advanced RAG:** Gemini query planning/decomposition → optional exact source
  metadata filter → multiple vector searches → reciprocal rank fusion and
  local hybrid reranking → grounded answer.
- **Optional Cohere reranker:** enable in the sidebar to use the existing
  COHERE_API_KEY and rerank-v3.5 (or COHERE_RERANK_MODEL). If unavailable,
  including quota or package issues, the application uses local reranking.
  This feature may use API quota. Cohere docs: https://docs.cohere.com/docs/reranking-quickstart
- **Source evidence:** numbered references correspond to displayed source
  passages. Verify factual claims; LLM citations are not guaranteed accurate.
- **Compare:** run the same question with both approaches, compare answers,
  evidence, and response times.
- **Evaluation:** displays the four historical RAGAS metrics from three
  completed test cases per method. This is not a live RAGAS run or proof of
  the new app's accuracy.

## Demonstration questions

- What was Amazon's annual revenue in 2025?
- What was the purpose of the Blue Jay robotics system?
- Compare Amazon's 2025 financial results and robotics innovations.
- What was Amazon's revenue in 2050? (The assistant should acknowledge
  missing evidence.)

## Scope

The original project scripts and evaluation files are unchanged. The package
is a standalone reconstruction from the known workflow, not a copy of your
original backend code. It uses your existing resources and credentials and
does not include the original source material or stored API keys.

The application is a local learning prototype. Syntax, document loading,
chunking, vector retrieval, fallback and citation processing were tested
locally with synthetic text and a mock model. Real model/API responses need
to be tested on your own laptop. A fresh RAGAS evaluation using the current
retrieval settings is necessary for a performance claim.

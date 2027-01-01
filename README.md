# Amazon AI Research Assistant

A document-grounded Generative AI web application that supports business research using Basic and Advanced Retrieval-Augmented Generation (RAG), source citations and a side-by-side retrieval comparison.

**Built with:** Python · Streamlit · Gemini · Sentence Transformers · NumPy · Pandas · optional Cohere

## Business problem

Financial reports and business innovation documents contain valuable information, but finding specific facts and combining evidence across documents can be time-consuming. A general-purpose LLM can produce unsupported answers when it has not been given the relevant source material.

This project implements a RAG assistant that retrieves evidence from a user-provided Amazon document collection before generating an answer. It also demonstrates why more sophisticated retrieval methods must be evaluated rather than assumed to be better.

## Features

| Workspace | Functionality |
| --- | --- |
| Ask documents | Choose Basic or Advanced RAG, ask business questions and inspect numbered source passages |
| Compare RAG methods | Run both methods against the same question and documents; compare answers, evidence, latency and retrieval details |
| Evaluation | Review historical RAGAS scores from previous three-case experiments, with a comparison chart and CSV export |
| Document library | Discover existing local text documents or upload a collection; inspect document and passage counts |

## System architecture

~~~mermaid
flowchart TD
    D["Amazon text documents"] --> C["Overlapping text chunks"]
    C --> E["Sentence Transformer embeddings"]
    E --> N["In-memory NumPy vector index"]
    Q["Streamlit research question"] --> B{"Retrieval method"}
    B -->|"Basic"| S["Question embedding and cosine similarity"]
    B -->|"Advanced"| P["Query decomposition and optional source filters"]
    P --> M["Multiple vector searches"]
    N --> S
    N --> M
    M --> R["Reciprocal rank fusion and hybrid reranking"]
    R --> O["Optional Cohere reranker"]
    S --> X["Retrieved source passages"]
    R --> X
    O --> X
    X --> G["Gemini evidence-grounded answer"]
    G --> A["Answer with numbered citations"]
    X --> A
    A --> UI["Streamlit evidence and comparison views"]
    H["Prior RAGAS experiment results"] --> EV["Evaluation dashboard"]
~~~

## Retrieval approaches

### Basic RAG

1. Split the source documents into overlapping chunks.
2. Generate semantic embeddings for the chunks and the user question.
3. Retrieve the highest-ranking passages using cosine similarity.
4. Provide the passages to Gemini as evidence for the answer.

### Advanced RAG

1. Generate one or more focused retrieval queries, decomposing multi-part questions where appropriate.
2. Optionally restrict retrieval using exact source metadata when the question identifies a document.
3. Run multiple vector searches and combine candidates using reciprocal rank fusion.
4. Rerank with a hybrid score based on semantic similarity, keyword overlap and fused rank. Cohere reranking is optional, using its API when enabled.
5. Generate an evidence-grounded answer with numbered references.

The interface displays the actual retrieval queries, filters, ranking method and source text. If query planning or Cohere reranking is unavailable, the application has local fallback paths.

## Historical RAGAS evaluation

The following results are from **earlier Amazon RAG experiments** (three test cases per method, four metrics per case). Each method completed 12 metric evaluations. The Streamlit application displays these recorded scores; it does **not** calculate new RAGAS scores.

| Metric | Basic RAG | Advanced RAG | Difference (advanced − basic) |
| --- | ---: | ---: | ---: |
| Faithfulness | 1.0000 | 1.0000 | 0.0000 |
| Answer Relevancy | 0.9745 | 0.9360 | -0.0385 |
| Context Precision | 1.0000 | 0.8611 | -0.1389 |
| Context Recall | 1.0000 | 0.6667 | -0.3333 |

**Key finding:** Basic RAG outperformed Advanced RAG on three metrics in this small historical comparison, while faithfulness was tied. This illustrates that additional retrieval complexity does not guarantee better performance. A larger representative test set and a fresh evaluation of the current implementation are required before making general performance claims.

The live comparison page reports actual response time and retrieved passage counts. These diagnostics are not accuracy scores.

## Example research questions

- What was Amazon's annual revenue in 2025?
- What was the purpose of the Blue Jay robotics system?
- Compare Amazon's 2025 financial results and robotics innovations.
- What was Amazon's revenue in 2050? (The expected behavior is to acknowledge missing evidence.)

In the earlier RAG practical, the source documents supported an annual 2025 revenue figure of approximately $716.9 billion and did not contain a 2050 revenue figure. Every answer should be verified against the displayed evidence and its reporting period.

## Repository structure

| File | Responsibility |
| --- | --- |
| app.py | Streamlit interface, caching, comparison and source display |
| rag_engine.py | Document discovery, chunking, embedding, retrieval, query planning, reranking and answer generation |
| evaluation.py | Previously recorded evaluation metrics and explanations |
| config.py | Local configuration and Gemini client |
| requirements.txt | Python dependencies |

## Run locally

### Prerequisites

- Python 3.13 (development environment) and VS Code
- A Gemini API key
- A collection of permitted business-research text documents
- A locally cached Sentence Transformer model

The original Amazon documents, API credentials and model weights are not included in this repository.

### Fresh installation

~~~powershell
git clone https://github.com/dhanyaa25/amazon-ai-research-assistant.git
cd amazon-ai-research-assistant
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

The default embedding model is sentence-transformers/all-MiniLM-L6-v2. The app deliberately loads the model from the local cache and does not download it on every launch. If it is not already cached, a new user can explicitly download and cache it once with:

~~~powershell
.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
~~~

Existing learners can skip this step if their model is already cached, or enter the identifier or local directory of their existing model in the sidebar.

Create a private .env file in the repository directory:

~~~dotenv
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
~~~

Never commit the actual API key. Adjust GEMINI_MODEL if the default is unavailable to your account. Optional Cohere reranking requires the cohere package, a COHERE_API_KEY in .env and the sidebar checkbox; the default uses local hybrid reranking.

### Launch the application

From the repository directory:

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
~~~

If using the existing Generative_AI workspace, run from the parent directory:

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run .\17_amazon_rag_assistant\app.py --server.port 8502
~~~

Open **http://localhost:8502** while Streamlit is running.

### Load the documents

The sidebar can discover existing Amazon text documents in the Module 7 project directory (07_rag/10_amazon_business_rag), or accept uploaded .txt files. Only upload documents you are authorized to process. The app rebuilds an in-memory embedding index from these files; it does not use a persisted FAISS or Chroma index or fetch external documents automatically.

## Technology stack

| Technology | Role |
| --- | --- |
| Python | Application logic |
| Streamlit | Research user interface |
| Sentence Transformers | Semantic embeddings |
| NumPy | Vector index and cosine similarity |
| Gemini | Query planning and evidence-grounded generation |
| Cohere (optional) | Semantic reranking |
| Pandas | Historical RAGAS comparison and export |
| python-dotenv | Local configuration |

## Validation and limitations

- Document discovery, chunking, vector retrieval, fallback and citation processing were tested with synthetic text and mock models. The Streamlit interface was exercised locally using the existing Amazon learning documents.
- RAG reduces the risk of unsupported information but does not eliminate hallucinations. Inspect the actual numbered passages before relying on an answer.
- The current frontend is a standalone implementation that rebuilds its index, so retrieval settings and chunk counts may differ from the earlier RAGAS experiments.
- Historical evaluation used only three test cases. It is not a live benchmark or evidence of production-level accuracy.
- Gemini and optional Cohere calls depend on account access, API quota and service availability. Do not send confidential source documents.
- This application is a local portfolio prototype, not a publicly hosted service.

**Portfolio focus:** retrieval engineering, evidence-grounded LLM applications, transparent retrieval comparison and critical interpretation of evaluation metrics.
## Application Screenshot

### AI-Powered Business Research Assistant

![Amazon RAG Assistant](amazon_rag_demo.png)

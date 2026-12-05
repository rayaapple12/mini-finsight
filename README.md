# Mini FinSight — Financial Document Intelligence Agent

Mini FinSight is a document-grounded assistant for answering questions about the Alpha Traders Pvt Ltd and Beta Foods Ltd financial reports. It combines retrieval-augmented generation (RAG), a LangGraph workflow, a persistent Chroma vector store, and Python financial calculations.

The project is designed to demonstrate how financial facts can be retrieved from source documents, how calculations can be kept deterministic, and how unsupported questions can be handled without inventing information.

## Features

- Loads the supplied `.txt` reports, splits them into overlapping text chunks, and preserves company and source metadata.
- Embeds and indexes chunks in a persistent Chroma collection.
- Retrieves relevant report passages for questions.
- Uses Python functions for revenue growth, net profit margins, margin comparisons, and cross-company revenue differences. Calculation questions do not invoke the LLM for arithmetic.
- Grounds factual responses in retrieved report evidence and displays the sources returned by the graph.
- Returns exactly `Information not available` when report evidence is insufficient.
- Provides a Streamlit chat interface with session chat history, report filenames, and a clear-chat control.
- Includes unit tests for calculations, ingestion, vector-store indexing, and graph behavior.

The Streamlit app is query-only: it does not provide file uploads or automatically index reports when it starts.

## Technologies

| Technology | Role in Mini FinSight |
| --- | --- |
| Python 3.12 | Application code and deterministic financial calculations. |
| LangGraph | Orchestrates retrieval, evidence checking, calculation or answer generation, and validation. |
| LangChain | Supplies document, prompt, and chat-model integrations used by the workflow. |
| ChromaDB and `langchain-chroma` | Persistent vector storage and similarity retrieval. |
| Sentence Transformers and `langchain-huggingface` | Create report and question embeddings with `sentence-transformers/all-MiniLM-L6-v2`. |
| `langchain-google-genai` | Google Gemini chat-model integration; the configured default is `gemini-3.5-flash-lite`. |
| `langchain-openai` | Alternate chat-model integration supported by the provider configuration. |
| `python-dotenv` | Loads local environment configuration from the project-root `.env` file. |
| Pydantic | Declared dependency in the LangChain integration stack; the application does not define its own Pydantic models. |
| Streamlit | Optional user interface, installed through the `ui` extra. |
| Pytest | Unit tests, installed through the `dev` extra. |
| `build` | Development tool for producing Python wheel distributions. |

`pyproject.toml` keeps application dependencies in the default runtime set, Streamlit in the optional `ui` extra, and Pytest plus wheel-building tools in the `dev` extra. Install both extras to run the full test suite and the UI.

## Architecture and workflow

```mermaid
flowchart LR
    Reports["Financial .txt reports"] --> Load["load_reports()"]
    Load --> Split["Recursive text splitting<br/>500 characters / 50 overlap"]
    Split --> Embed["HuggingFace embeddings"]
    Embed --> Store[("Persistent Chroma<br/>financial_reports collection")]

    User["User question"] --> UI["Streamlit chat"]
    UI --> Graph["LangGraph"]
    Graph --> Retrieve["Retrieval node<br/>similarity search, top 4"]
    Store --> Retrieve
    Retrieve --> Evidence["Evidence check and routing"]

    Evidence -->|Insufficient evidence| Validate["Validation and source handling"]
    Evidence -->|Calculation question| Calculate["Python calculation node"]
    Evidence -->|Supported factual question| Generate["LLM answer-generation node"]
    Calculate --> Validate
    Generate --> Validate
    Validate --> UI
```

### Ingestion, chunking, and retrieval

`ingestion.py` loads `.txt` files from `data/reports/`. It uses `RecursiveCharacterTextSplitter` with a default chunk size of 500 characters and an overlap of 50 characters. Each chunk retains company and source filename metadata, along with a chunk index and stable chunk ID.

`vector_store.py` creates embeddings with the HuggingFace Sentence Transformers model `sentence-transformers/all-MiniLM-L6-v2` and stores the chunks in the `financial_reports` Chroma collection under `data/chroma_db/`. Stable IDs are passed to Chroma when indexing, so repeated indexing uses the same identifiers.

When a question is submitted, the retrieval node searches the existing persistent collection for the four most similar chunks. The graph uses the retrieved text and metadata for evidence checks, calculations, and source attribution.

### LangGraph nodes and routing

`graph.py` defines a typed workflow state and the following main stages:

1. **Retrieval** — fetch relevant chunks from the existing Chroma collection.
2. **Evidence checking** — determine whether the retrieved material supports the question and route by question type.
3. **Calculation** — extract report figures and call Python calculation functions for supported calculation questions.
4. **Answer generation** — generate a response grounded in retrieved evidence for supported factual questions.
5. **Validation** — reject empty, unsupported, or uncited answers and apply the exact missing-information fallback where appropriate.

Calculation questions are handled by Python and do not require the LLM to do arithmetic. Factual questions use the configured chat model to assess and phrase report-supported answers. The graph returns source information from retrieved document metadata rather than creating citations independently.

### Financial calculation tools

`calculations.py` contains pure-Python functions for:

- Revenue growth percentage.
- Net profit margin percentage.
- Comparing two companies' net profit margins.
- Absolute revenue difference between two companies.

For example, revenue growth is calculated as `(current revenue - previous revenue) / previous revenue * 100`. A net profit margin is `net profit / revenue * 100`. Keeping these operations in Python makes the numerical results deterministic and testable rather than relying on an LLM to calculate them.

### Sources and missing information

Supported answers include the source company and report filename returned by the graph. The reports currently cover Alpha Traders Pvt Ltd and Beta Foods Ltd; the system does not search external sources. If the reports do not provide sufficient evidence, the final answer is exactly:

> Information not available

## Project structure

```text
mini-finsight/
├── calculations.py
├── config.py
├── graph.py
├── ingestion.py
├── streamlit_app.py
├── vector_store.py
├── verify_retrieval.py
├── data/
│   ├── reports/
│   │   ├── alpha_traders.txt
│   │   └── beta_foods.txt
│   └── chroma_db/              # Persistent vector-store data
├── tests/
│   └── unit/
├── outputs/
│   └── assignment_results.md
├── .env.example
├── pyproject.toml
└── .gitignore
```

The application modules are intentionally kept at the project root and are listed as setuptools `py-modules`; the `src/` directory is not the active source layout. The local `.env` file is not included in this tree. `.gitignore` excludes it, virtual environments, generated Chroma data, and build artifacts. `.env.example` contains only a placeholder and no credentials. The `data/chroma_db/` directory is populated when the reports are indexed.

## Installation and setup (Windows)

Use Python 3.12, as specified by `pyproject.toml`. Run these commands from the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ui]"
```

Create a local `.env` file from the safe template, then open it in an editor:

```powershell
Copy-Item .env.example .env
notepad .env
```

Replace the placeholder value for `GOOGLE_API_KEY` in the local `.env` file with your own Gemini API key. Do not paste the key into terminal commands, share it, or commit `.env`; it is excluded by `.gitignore`. Unless overridden in the local environment, the configured provider and model are `google` and `gemini-3.5-flash-lite`. To use the supported OpenAI provider instead, configure `LLM_PROVIDER` as `openai`, choose a model available to your account, and set `OPENAI_API_KEY` privately in `.env`.

### Index the reports

Run indexing from the project root after installing dependencies. This loads the report text, splits it, generates embeddings, and stores the chunks in persistent Chroma:

```powershell
python -c "from vector_store import ingest_and_index_reports; print(ingest_and_index_reports())"
```

The first embedding run may need to download the Sentence Transformers model. The Streamlit app uses the existing vector store; it does not run this indexing step itself. Re-run the command after changing or adding reports.

### Run the Streamlit application

```powershell
python -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). To use port 8502:

```powershell
python -m streamlit run streamlit_app.py --server.port 8502
```

### Verify retrieval

With the report collection already indexed, run:

```powershell
python verify_retrieval.py
```

### Run the tests

```powershell
python -m pytest -q
```

The unit tests use mocks for external model and vector-store interactions where appropriate; they do not make paid LLM requests. Passing unit tests does not by itself verify live API access.

### Build a wheel

The `build` tool is included in the `dev` extra. From the project root, create a wheel with:

```powershell
python -m build --wheel
```

The generated `build/` and `dist/` directories are excluded by `.gitignore`.

## Example questions and results

| Question | Result |
| --- | --- |
| What was Alpha Traders' revenue growth in FY2024 compared with FY2023? | 20% |
| Which company had the higher net profit margin in FY2024? | Beta Foods Ltd — 12%, compared with Alpha Traders Pvt Ltd at 10%. |
| Why did Alpha Traders' net profit decline in FY2024? | A sharp increase in raw material costs. |
| Who is the CEO of Alpha Traders? | `Information not available` |

The assignment results are also recorded in [outputs/assignment_results.md](outputs/assignment_results.md).

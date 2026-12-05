# Mini FinSight : Financial Document Intelligence Agent

Mini FinSight is a small AI application I built to explore financial reports and answer questions about company performance. It uses RAG to retrieve relevant information from reports and Python to handle financial calculations.

## Features

-Ask questions about financial reports using AI.

-Compare company revenue, profit and profit margins.

-Retrieve relevant report sections using ChromaDB.

-Use LangGraph to manage the question-answering workflow.

-View supporting report passages behind AI answers.

-Interactive dashboard with financial metrics and insights.

-Returns Information not available when the reports don't contain the answer.

-The Streamlit app is query-only: it does not provide file uploads or automatically index reports when it starts.

## Tech Stack

Python · LangChain · LangGraph · ChromaDB · Sentence Transformers · Google Gemini · Streamlit · Pytest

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

## Setup

git clone https://github.com/rayaapple12/mini-finsight.git
cd mini-finsight

python -m venv .venv

Activate the virtual environment and install the project:

# Windows
.venv\Scripts\activate

pip install -e ".[ui,dev]"

Create a .env file using .env.example and add your Google API key:

GOOGLE_API_KEY=your_google_api_key

Run the application:

streamlit run streamlit_app.py

### Run the Streamlit application

```powershell
python -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). To use port 8502:

```powershell
python -m streamlit run streamlit_app.py --server.port 8502
```


## Example questions and results

| Question | Result |
| --- | --- |
| What was Alpha Traders' revenue growth in FY2024 compared with FY2023? | 20% |
| Which company had the higher net profit margin in FY2024? | Beta Foods Ltd — 12%, compared with Alpha Traders Pvt Ltd at 10%. |
| Why did Alpha Traders' net profit decline in FY2024? | A sharp increase in raw material costs. |
| Who is the CEO of Alpha Traders? | `Information not available` |

The task results are also recorded in [outputs/assignment_results.md](outputs/assignment_results.md).

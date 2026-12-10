# PeoplePilot

**An AI-powered HR policy assistant built with agentic Retrieval-Augmented Generation (RAG).**

PeoplePilot answers employee questions using a company's HR policy documents rather than relying on general model knowledge. It combines a LangChain tool-calling agent, Jina embeddings, Qdrant Cloud retrieval, Portkey-routed language models, input/output safety checks, a Streamlit chat interface, and LangSmith evaluation.

> **Status:** Portfolio/demo project. The code integrates external hosted services and requires credentials to run. Safety checks reduce risk but should not be treated as a guarantee against prompt injection or disclosure.

## Features

- **Policy-grounded answers:** Retrieves relevant passages from a local HR policy text file indexed in Qdrant Cloud.
- **Tool-calling agent:** Uses a LangChain agent to invoke an HR policy search tool when answering questions.
- **Input and output guardrails:** Screens questions and generated answers using a separate Groq safeguard model, returning a refusal when checks fail.
- **LLM gateway:** Routes the application model and evaluation judge through separate Portkey provider slugs.
- **Reusable vector collection:** Connects to an existing Qdrant collection when available, avoiding unnecessary re-embedding.
- **Streamlit chat UI:** Supports an interactive chat session with visible message history.
- **Evaluation and tracing:** Runs policy QA test cases with correctness and groundedness judges using LangSmith.
- **Docker support:** Includes a container image and Docker Compose services for the UI and evaluation.

## Architecture

```mermaid
flowchart TD
    Policy["HR policy text file"] --> Load["Load and split into chunks"]
    Load --> Embed["Jina embeddings"]
    Embed --> Qdrant[("Qdrant Cloud")]

    User["Employee question"] --> UI["Streamlit / CLI"]
    UI --> InGuard["Input guardrail (Groq safeguard)"]
    InGuard --> Agent["LangChain tool-calling agent"]
    Agent --> Search["HR policy retrieval tool"]
    Search <--> Qdrant
    Search --> Agent
    Agent <--> Gateway["Portkey gateway"]
    Gateway <--> LLM["Groq-hosted LLM"]
    Agent --> OutGuard["Output guardrail (Groq safeguard)"]
    OutGuard --> Answer["Answer / refusal"]

    Eval["Evaluation script"] --> Agent
    Eval --> Judge["Portkey-routed judge"]
    Eval --> Smith["LangSmith datasets / experiments"]
    Judge --> Smith
```

**Runtime flow:** On startup, PeoplePilot reuses a Qdrant collection if it already exists; otherwise it loads `data/hr_policy.txt`, chunks and embeds the text, and creates the collection. Questions are checked before agent invocation, and answers are checked again before display.

## Tech stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11 (Docker image) |
| UI | Streamlit |
| Agent | LangChain agent / LangGraph-based execution |
| Main model | Groq-hosted `openai/gpt-oss-120b`, routed via Portkey |
| Safety model | Groq-hosted `openai/gpt-oss-safeguard-20b` |
| Embeddings | Jina `jina-embeddings-v2-base-en` |
| Vector database | Qdrant Cloud |
| Gateway | Portkey |
| Evaluation / tracing | LangSmith and OpenEvals |
| Packaging | Docker and Docker Compose |

## Project structure

```text
PeoplePilot/
├── app.py                   # Streamlit chat entry point
├── main.py                  # CLI demo entry point
├── evaluate.py              # Launch the evaluation suite
├── delete_dataset.py        # One-off LangSmith dataset cleanup
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── data/
│   └── hr_policy.txt        # Policy document used for retrieval
├── hr_assistant/
│   ├── agent.py             # Tool-calling agent
│   ├── config.py            # Configuration and model names
│   ├── document_loader.py   # Policy document loading
│   ├── splitter.py          # Text chunking
│   ├── embeedings.py        # Jina embedding setup (existing filename)
│   ├── vector_store.py      # Qdrant connection and retrieval
│   ├── tools.py             # Search tool
│   ├── gateway.py           # Portkey client and judge client
│   ├── llm.py               # Application model construction
│   ├── guadrails.py         # Safety checks (existing filename)
│   ├── pipeline.py          # Ingestion, setup, and query orchestration
│   ├── evaluation.py        # Test cases and evaluators
│   ├── tracing.py           # LangSmith tracing setup
│   └── logger.py            # Logging
└── rag.ipynb                # Exploratory notebook
```

Some module filenames contain spelling mistakes (`embeedings.py` and `guadrails.py`). The names above intentionally match the current repository, so the documentation remains accurate.

## Prerequisites

- **Python** (Python 3.11 is used in the Dockerfile)
- Accounts and credentials for **Groq**, **Jina**, **Qdrant Cloud**, and **Portkey**
- **LangSmith** credentials if you want to trace/evaluate runs
- Optional: **Docker** and Docker Compose for containerized execution

## Local setup

### 1. Clone the repository

```bash
git clone https://github.com/ashwiththota/PeoplePilot.git
cd PeoplePilot
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure credentials

Create a `.env` file in the project root (do **not** commit it):

```dotenv
GROQ_API_KEY=your_groq_api_key
JINA_API_KEY=your_jina_api_key
PORTKEY_KEY_API=your_portkey_api_key

QDRANT_URL=your_qdrant_cloud_url
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION_NAME=hr_policy

LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=hr_policy_assistant
```

Set `LANGSMITH_TRACING=true` once LangSmith is configured. The app reads configuration from the local environment or Streamlit secrets where available.

### 5. Configure Portkey

In your Portkey workspace, create provider slugs backed by Groq credentials:

- `@hrpolicy`: application model requests
- `@hrpolicyjudge`: evaluation judge requests

**Current implementation detail:** The Portkey client routes requests to one configured provider. Although the code defines a backup target, automatic Portkey fallback is **not enabled** in the current gateway implementation.

## Run the application

**Web chat:**

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

**CLI demo:**

```bash
python main.py
```

The CLI runs sample HR policy questions and prints the responses.

**Example questions:**

- What is the maternity leave policy?
- What is the notice period during probation?
- How should employees report a lost company device?
- What is the company's remote work policy?

The answers depend on the indexed policy text. If you edit the policy after creating the Qdrant collection, you may need to rebuild that collection so retrieval reflects the changes.

## Docker

The repository's `docker-compose.yml` defines a Streamlit service and an on-demand evaluation job. Both load configuration from `.env`.

Build and run the web app:

```bash
docker compose up --build
```

Then visit [http://localhost:8501](http://localhost:8501). Stop it with `Ctrl+C` (or run `docker compose down` in another terminal).

Run the evaluation job without starting the web app:

```bash
docker compose run --build --rm eval
```

## Evaluation

Run locally:

```bash
python evaluate.py
```

The evaluation module contains a fixed set of HR policy question/reference-answer pairs. It calls the live assistant, separately retrieves supporting context, and uses LLM-as-judge evaluators for:

1. **Correctness:** How well the response matches a reference answer.
2. **Groundedness:** How well the response is supported by retrieved policy passages.

Results are recorded as LangSmith experiments. Evaluation involves additional model calls and may be limited by provider quotas. No evaluation scores are asserted here because the suite has not been executed as part of this documentation update.

## Safety considerations

PeoplePilot applies a guardrail before running the agent and another before showing an answer. These checks are intended to help flag prompt injection, requests for other employees' personal information, unsafe disclosures, and unauthorized commitments.

LLM-based guards can fail. Avoid uploading real employee PII or confidential corporate documents to external services without permission and appropriate data-handling controls. The assistant is an informational tool, not an HR approval system.

## Troubleshooting

| Symptom | Suggested check |
| --- | --- |
| Missing API key error | Verify `.env` is in the repository root and contains the required keys. |
| Portkey provider error | Confirm `@hrpolicy` and `@hrpolicyjudge` exist and use valid provider credentials. |
| Qdrant connection failure | Verify `QDRANT_URL`, `QDRANT_API_KEY`, and collection name. |
| Embedding dimension mismatch | Rebuild the Qdrant collection after changing embedding models. |
| Outdated policy answers | Reindex the source document; the current pipeline reuses an existing collection. |
| Model rate limits during evaluation | Reduce request frequency or check provider quota. |

## Future improvements

- Add automated tests and CI checks.
- Make vector-store reindexing explicit and versioned.
- Improve source citations in chat responses.
- Add deployment instructions and screenshots.
- Add measured evaluation results and latency benchmarks.

---

Built as an AI engineering project exploring agentic RAG, retrieval, LLM gateways, safety checks, and evaluation.


## Deploy on Streamlit Community Cloud

1. Sign in with GitHub at [share.streamlit.io](https://share.streamlit.io) and connect the `ashwiththota` account.
2. Select **Create app** and choose **Existing app**. Set repository `ashwiththota/PeoplePilot`, branch `main`, and main file `app.py`.
3. Under **Advanced settings**, select **Python 3.11** and paste your credentials into the private **Secrets** field using the following TOML format (replace placeholders only in Streamlit Cloud):

   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   JINA_API_KEY = "your_jina_api_key"
   PORTKEY_KEY_API = "your_portkey_api_key"
   QDRANT_URL = "your_qdrant_url"
   QDRANT_API_KEY = "your_qdrant_api_key"
   QDRANT_COLLECTION_NAME = "hr_policy"
   LANGSMITH_TRACING = "false"
   ```

4. Ensure your Portkey workspace includes the `@hrpolicy` provider. The `@hrpolicyjudge` provider is only needed for evaluation.
5. Save the advanced settings and click **Deploy**. Test the app with an HR policy question.

**Keep secrets private:** Never commit `.env` or `.streamlit/secrets.toml`. Local configuration uses `.env`; Streamlit Cloud stores the TOML values in its own secrets manager. If Qdrant already has an indexed collection, the app reuses it.

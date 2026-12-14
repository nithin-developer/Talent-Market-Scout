# Joveo Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain**, **NVIDIA NIM (`ChatNVIDIA`)**, **Adzuna Jobs API**, **Pydantic v2**, and **Typer + Rich**. Given a hiring request, it evaluates ambiguity, pauses via LangGraph `interrupt()` when clarification is needed, uses LLM-directed tool calling to fetch real job postings, deduplicates and analyzes the market, and produces validated JSON and Markdown talent market briefs.

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> V[validate_request]
    V --> A[assess_clarity]
    A -->|clear| P[plan_search]
    A -->|ambiguous| C["clarify_request (interrupt)"]
    C -->|Command resume| A
    P --> S[search_agent + bind_tools]
    S -->|tool_calls| T[ToolNode: search_jobs]
    T --> S
    S -->|done| D[collect_and_dedupe]
    D --> E[evaluate_postings]
    E -->|"< MIN_POSTINGS & retries < 2"| B[broaden_search]
    B --> S
    E -->|">= MIN_POSTINGS or retries used"| M[analyze_market]
    E -->|"0 postings + API error"| F[fail_run]
    M --> G[generate_brief]
    G --> END([END])
    F --> END
```

### Design Principle
- **LLM (`ChatNVIDIA`):** ambiguity detection, search planning, tool-call orchestration, skill extraction, and narrative synthesis.
- **Deterministic Python:** 3-tier deduplication, posting counts, 7d/30d recency, NumPy salary percentiles (`min`, `P25`, `median`, `P75`, `max`), currency/period isolation, and per-posting skill counting.

---

## Setup

1. **Create virtual environment & install dependencies** (from `backend/`):
   ```powershell
   uv venv --python 3.11 .venv
   uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
   ```
   *(Or `python -m venv .venv` with Python 3.11 and `pip install -r requirements.txt`.)*

2. **Configure environment variables**:
   Copy `backend/.env.example` to `backend/.env` and set:
   - `NVIDIA_API_KEY`
   - `NVIDIA_MODEL` (default: `nvidia/nemotron-3.5-super-vl-120b-a12b`)
   - `ADZUNA_APP_ID`
   - `ADZUNA_APP_KEY`

---

## How to Run

From `backend/`:

```powershell
# Verify NVIDIA NIM connection
.\.venv\Scripts\python.exe -m app.test_nvidia

# Interactive CLI mode
.\.venv\Scripts\python.exe -m app.main

# Built-in clear sample ("Data Analyst, Bangalore")
.\.venv\Scripts\python.exe -m app.main --sample clear

# Built-in ambiguous sample ("Engineer, Texas" -> triggers HITL interrupt)
.\.venv\Scripts\python.exe -m app.main --sample ambiguous

# Inspect the latest generated report
.\.venv\Scripts\python.exe -m app.main --show-latest

# Run automated test suite
.\.venv\Scripts\python.exe -m pytest -v
```

Generated reports are saved to `backend/reports/market_brief.json` and `backend/reports/market_brief.md`. Pre-run live samples are included in `samples/`.

---

## Known Limitations
- **Adzuna snippet truncation & predicted salaries:** Adzuna search descriptions are truncated snippets (~500 chars), which can under-count skills compared to full job pages; Adzuna also flags some salaries as predicted (`salary_is_predicted`).
- **NIM `guided_json` & chunk latency:** `nvidia/nemotron-3.5-super-vl-120b-a12b` occasionally rejects `nvext.guided_json` on nested schemas or times out under load; `invoke_structured()` automatically falls back to plain JSON prompting, and `skill_analyzer.py` falls back to canonical keyword matching per chunk so runs never crash.
- **In-memory checkpointing:** `InMemorySaver` keeps thread checkpoints for the lifetime of the process; production multi-user deployments should swap in `SqliteSaver` or `PostgresSaver`.

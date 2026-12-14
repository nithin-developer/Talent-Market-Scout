# Joveo Talent Market Scout — Technical Write-Up

## 1. Architecture (Graph & State)
The agent is built as an explicit LangGraph `StateGraph(AgentState)` with a strict separation between **LLM reasoning** (`ChatNVIDIA` via NVIDIA NIM) and **deterministic Python analytics**:

- **`AgentState` (`TypedDict`):** Tracks `request` (`HiringRequest`), `messages` (using `add_messages` reducer for tool calls), `is_clear`, `clarification_questions`, `clarification_answers`, `search_plan`, `jobs` (deduplicated `JobPosting` dicts), `search_attempt`, `is_sufficient`, `limited_evidence`, `analysis`, `market_brief`, `run_id`, timestamps, `status`, `run_notes`, and `errors`.
- **Nodes & Routing:**
  - `validate_request` → `assess_clarity` → conditional `route_clarity` (`plan_search` vs `clarify_request`).
  - `plan_search` → `search_agent` (bound to `@tool search_jobs`) ↔ `ToolNode` via `tools_condition` → `collect_and_dedupe`.
  - `evaluate_postings` → conditional `route_sufficiency` (`broaden_search` up to `MAX_SEARCH_RETRIES=2`, `analyze_market`, or `fail_run` if API failed completely with 0 postings).
  - `analyze_market` (uses `batch_analyzer` at `<= 200` postings/batch when `> 200` postings) → `generate_brief` (Pydantic-validated `MarketBrief`) → `END`.

## 2. Human-in-the-Loop (Pause & Resume)
When `assess_clarity` determines a request is ambiguous (e.g., `"Engineer, Texas"`), `route_clarity` routes to `clarify_request`, which invokes LangGraph's `interrupt({"type": "clarification", "questions": ..., "original_request": ...})`. Because the graph is compiled with `InMemorySaver`, execution suspends cleanly with the full checkpoint persisted under `thread_id = run_id`.

When the user supplies answers in the CLI (or future API), `ScoutService.resume_analysis()` invokes `graph.invoke(Command(resume=answers), config={"configurable": {"thread_id": run_id}})`. `clarify_request` merges the answers into `state["request"]` without discarding prior fields (such as `seniority`) and routes back to `assess_clarity` so vague follow-up answers are caught and re-prompted.

## 3. Failure Modes & Honest Limitations
- **Adzuna snippet truncation:** Adzuna's search API returns truncated job descriptions rather than full HTML postings, which limits skill recall.
- **NIM structured output quirks:** During live testing, `nvidia/nemotron-3.5-super-vl-120b-a12b` occasionally returned HTTP 400 (`unknown field guided_json`) or empty responses on nested `BatchSkillExtraction` chunks. `invoke_structured()` mitigates this with plain-JSON fallback + Pydantic validation, and `skill_analyzer.py` falls back to canonical keyword matching per chunk.
- **Predicted vs. disclosed salaries:** Adzuna includes `salary_is_predicted` estimates; while currencies and periods are strictly isolated in `salary_analyzer.py`, predicted estimates are not yet separated from employer-disclosed ranges.

## 4. What's Next
- **FastAPI + React/TS Frontend (Phase 14+):** Expose `ScoutService` over REST endpoints (`POST /api/v1/analysis`, `/resume`, `/status`, `/report`) and connect a React + TypeScript UI.
- **Persistent Checkpointing & Parallel Batching:** Replace `InMemorySaver` with `PostgresSaver` / `SqliteSaver` for durable sessions and use LangGraph's `Send` API for parallel batch skill extraction.

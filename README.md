 HEAD
# Talent Market Scout Agent

A human-in-the-loop AI agent, built with LangGraph and LangChain, that turns a hiring
request ("Data Analyst, Bangalore") into an evidence-backed talent market brief: how
many jobs are open, what they pay, which skills employers want, and how hard the role
will be to hire.

## Architecture

The agent is a single LangGraph `StateGraph` (see `src/graph.py` and `src/state.py`):

```
intake --(clear?)--> clarify --> merge_answers --+
   |-- yes -----------------------------------------> plan_search --> fetch_llm <--+
                                                                          |         |
                                                                   (tool calls?)    |
                                                                    yes |  no       |
                                                                        v  v         |
                                                                  tool_node  dedup_postings
                                                                        ^            |
                                                                        +------------+
                                                                              |
                                                                       (enough postings?)
                                                                        no |    | yes
                                                                           v    v
                                                                broaden_search  analyze_market
                                                                       |              |
                                                                       +---> fetch_llm |
                                                                                       v
                                                                                 write_brief --> END
```

- **State** (`src/state.py`): a single `TypedDict` with four kinds of fields --
  parsed user intent (`role`, `location`, ...), routing inputs (`is_clear`,
  `broaden_attempts`), working evidence (`search_plan`, `postings`), and derived
  output (`demand_stats`, `brief`). Every field maps to exactly one of these, which
  is what keeps the graph explainable node-by-node.
- **Human-in-the-loop**: `clarify` calls `interrupt()` (nothing else -- LangGraph
  re-runs an interrupted node from the top on resume, so it must be side-effect
  free) and the graph pauses. `src/main.py` detects `result["__interrupt__"]`,
  prompts the user, and resumes with `Command(resume=answers)` on the same
  `thread_id`, backed by an `InMemorySaver` checkpointer.
- **Tool calling**: `fetch_llm` binds the `search_jobs` tool (`src/tools/adzuna_tool.py`,
  wrapping the Adzuna API) to the model. The model decides which title variants to
  search and when it has enough coverage -- Python only caps the total tool calls
  (`MAX_TOOL_CALLS`) as a safety bound, it doesn't hardcode the call sequence.
- **Traceability**: demand and compensation statistics (`src/nodes/analyze_market.py`)
  are computed in plain Python directly from the deduped posting list -- counts,
  medians, percentiles -- so every number in the brief traces back to a real
  posting. Only skill-name extraction (a genuine text-understanding task) uses the
  LLM, batched at `BATCH_SIZE=50` postings per call when there are many, then merged
  deterministically. The final `write_brief` LLM call only writes prose; confidence
  tags and the hiring-outlook verdict are recomputed in Python afterwards so the
  model can't misclassify the numbers it was given.

## Setup

1. `python3 -m venv .venv && source .venv/bin/activate` (requires Python 3.10+)
2. `pip install -r requirements.txt`
3. `cp .env.example .env` and fill in:
   - `GOOGLE_API_KEY` -- free tier key at https://aistudio.google.com/apikey
   - `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` -- free key at https://developer.adzuna.com/signup

## Running it

```bash
python -m src.main "Data Analyst, Bangalore" samples/data_analyst_bangalore
python -m src.main "Engineer, Texas" samples/engineer_texas
```

The second command is ambiguous (role discipline and location scope), so the agent
will pause and ask 1-3 clarifying questions on the terminal before continuing. Each
run prints the brief as JSON and, if an output directory is given, writes
`request.txt`, `brief.json`, `brief.md`, and (if a pause occurred) `qa.md` into it.

## Known limitations

- Adzuna only covers 19 countries; a location outside that list triggers a
  clarifying question rather than a best-effort guess.
- No live currency conversion -- if the user names a currency different from the
  searched country's native currency, the brief reports the native currency and
  flags the mismatch as an assumption rather than converting.
- Hourly-vs-annual salary detection uses a fixed threshold (1000 local-currency
  units), which can misclassify in low-cost-of-living markets.
- The clarification pause asks at most once per run -- a still-vague answer is
  taken as a best-effort guess (logged as an assumption) rather than re-prompting,
  to avoid an infinite clarify loop.
- No web UI, deployed app, search-plan approval pause, `Send`-based parallel
  batching, or long-term preference memory in this pass -- see the write-up's
  "what's next" section.

## Tests

`tests/test_dedup_and_stats.py` covers the deterministic logic (deduping, demand/
compensation stats) with no API keys needed:

```bash
python -m tests.test_dedup_and_stats
```

`tests/test_graph_smoke.py` runs the full graph end-to-end for both the clear and
ambiguous scenarios, including the interrupt/resume pause and a **real** Adzuna
call -- but with the LLM calls faked (canned responses), so it needs an Adzuna key
but not an LLM key/network path. It validates graph wiring, routing, and state
threading independently of prompt quality:

```bash
python -m tests.test_graph_smoke
```
# talent-market-scout-agent
AI-powered Talent Market Intelligence Agent using LangGraph, Gemini, Adzuna API and FastAPI.
 188f154d2b602180792d349a105851dcf1a25d3d

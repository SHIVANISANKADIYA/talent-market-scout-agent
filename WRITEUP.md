# Talent Market Scout Agent -- Write-up

## Architecture

The agent is one LangGraph `StateGraph` over a single `TypedDict` state
(`src/state.py`). Every field in that state is exactly one of four things: parsed
user intent (`role`, `location`, `seniority`, ...), a routing-decision input
(`is_clear`, `broaden_attempts`), working evidence (`search_plan`, `postings`,
`fetch_messages`), or a derived output (`demand_stats`, `compensation_stats`,
`skill_counts`, `brief`). I designed it this way specifically so I can point at any
field and say in one sentence what it's for -- there's no scratch state with
ambiguous purpose.

The graph has three routing decisions, not two, because the tool-calling loop needed
its own: `is_clear?` (intake -> clarify or plan_search), `has pending tool calls?`
(the ReAct-style fetch loop, capped at `MAX_TOOL_CALLS`), and `enough postings?`
(dedup -> broaden_search, at most twice, or analyze_market).

The one deliberate design choice I'd defend hardest: **the LLM writes prose, Python
decides every classification.** Demand and compensation statistics (counts, medians,
percentiles) are computed directly from the deduped posting list in plain Python
(`src/nodes/analyze_market.py`) -- no LLM arithmetic. Confidence tags and the
hiring-outlook verdict (`src/nodes/write_brief.py`) are likewise computed from fixed,
documented thresholds in Python and only *restated* by the LLM, never decided by it.
The only genuinely LLM-necessary step over the postings themselves is skill-name
extraction/canonicalization (a real text-understanding task), and even that's merged
deterministically afterwards. This was a direct response to the evaluation's
"output quality... every number traces back to real postings" criterion: I wanted a
reviewer to be able to ask "where did that number come from?" for any sentence in
the brief and get a Python function, not a model's guess, as the answer.

## Human-in-the-loop

`clarify_node` contains exactly one line: `interrupt({"questions": ...})`. Nothing
else is allowed in that node, because LangGraph re-runs an interrupted node from the
top when the graph resumes -- any code before the `interrupt()` call would
re-execute on resume, so the node has to be side-effect-free by construction, not by
discipline. The CLI driver (`src/main.py`) detects `result["__interrupt__"]`,
prompts for answers, and resumes with `Command(resume=answers)` on the same
`thread_id`, backed by an `InMemorySaver` checkpointer.

One choice worth flagging: `merge_answers_node` never re-checks `is_clear` and never
re-pauses, even if an answer is still vague. I decided an infinite clarify loop (or
even a second round of questions) was worse than proceeding with a best-effort
interpretation and logging the residual ambiguity as an assumption in `run_notes` --
the brief should always finish, even if occasionally with a caveat instead of a
perfect read of the request.

## Failure modes (honest)

- **Country coverage is hard-blocked, not soft.** Adzuna only serves 19 countries.
  A location outside that list isn't guessed at -- it forces the clarify pause, which
  is correct behavior but can be a confusing question for a user who didn't expect a
  "what country" question.
- **No currency conversion.** If a user names a currency different from the
  country they're searching, the brief reports the country's native currency and
  flags the mismatch as an assumption. This is the right call for not inventing an
  FX rate from nowhere, but it means a user who explicitly wants USD numbers for an
  Indian search doesn't get them -- only a flagged caveat.
- **Hourly-vs-annual detection is a single fixed threshold** (1000 local-currency
  units). It's a reasonable heuristic for the markets I tested against, but it will
  misclassify in a low-cost-of-living market where annual salaries are genuinely
  below that threshold, or a high-cost market where hourly rates exceed it.
- **The model decides tool-call coverage, which is a double-edged design choice.**
  Letting the LLM decide which title variants to search (rather than hardcoding the
  call sequence) is what the assessment asked for and makes the agent genuinely
  adaptive, but it also means fetch quality depends on the model actually using the
  title variants it was given well -- a weaker or more conservative model could call
  the tool once and stop, under-covering the market. `MAX_TOOL_CALLS` bounds the
  worst case (runaway calling) but not the opposite failure (under-calling).
- **At the time of writing, I validated the full graph topology, state threading,
  and the interrupt/resume mechanics with an offline smoke test** (fakes the LLM,
  uses the real Adzuna API -- `tests/test_graph_smoke.py`) **but had not yet run the
  agent against a live LLM**, because every major LLM provider's API domain was
  blocked by a corporate network policy on my primary machine during development.
  I'm finishing live validation (prompt quality, real sample runs, edge cases like
  the broaden-search loop and >200-posting batching) on a separate, unrestricted
  machine before submission -- flagging this here rather than silently glossing
  over it, since "what actually broke" is exactly what this section is for.

## What's next

With more time, in priority order: (1) a second pause where the user can
approve/edit the search plan before fetching, which would directly address the
"model under-covers the market" risk above by giving a human a checkpoint; (2)
retries/a fallback model on malformed structured output, for resilience against a
flaky LLM response rather than just a flaky API; (3) parallel batch analysis via
LangGraph's `Send` API once posting volumes are consistently large, to cut latency
on the >200-posting path; (4) a minimal web UI for the clarification pause, since a
terminal `input()` prompt is the right MVP but not what a CSM would actually want to
use; (5) the long-term-memory stretch goal (a LangGraph `Store` remembering a user's
preferred currency/location defaults across runs).

# Talent Market Scout Agent

An AI-powered, human-in-the-loop talent market intelligence agent built with **LangGraph, LangChain, Google Gemini, Adzuna API, and FastAPI**.

The application converts a hiring request, such as "Data Analyst, Bangalore", into an evidence-based talent market brief covering job demand, employer activity, compensation data, relevant skills, and hiring outlook.

## Features

- **Natural-language intake:** Accepts job titles and locations in a simple text request.
- **Human-in-the-loop clarification:** Uses LangGraph `interrupt()` to pause when role or location details are ambiguous and resumes using `Command(resume=...)`.
- **Agentic job search:** Uses a LangChain tool connected to the Adzuna API to search for relevant job postings.
- **Adaptive search:** Broadens the search when the initial results do not meet the target posting count.
- **Deduplication:** Removes duplicate job postings before analysis.
- **Market analytics:** Calculates posting volume, employer concentration, compensation statistics, and skill demand.
- **Structured output:** Uses Pydantic models to maintain a consistent report structure.
- **Web interface:** Provides a FastAPI-powered interface for submitting requests and answering clarification questions.
- **Exportable reports:** Generates JSON and Markdown reports.

## Architecture

The application uses a LangGraph `StateGraph` with typed state and checkpointing.

```text
User Request
     |
     v
   Intake
     |
     v
  Clarify (if needed)
     |
     v
 Merge Answers
     |
     v
 Plan Search
     |
     v
 Fetch LLM <----> Adzuna Search Tool
     |
     v
 Deduplicate Postings
     |
     v
 Enough Results?
    /       \
   No       Yes
   |         |
Broaden   Analyze Market
   |         |
   +----> Fetch
             |
             v
         Write Brief
             |
             v
           Output
```

### Main components

| Component | Responsibility |
|---|---|
| `src/graph.py` | Defines and compiles the LangGraph workflow |
| `src/state.py` | Defines typed agent state and Pydantic models |
| `src/api.py` | FastAPI application and API endpoints |
| `src/main.py` | Command-line execution and interrupt/resume handling |
| `src/tools/adzuna_tool.py` | Adzuna job-search tool |
| `src/nodes/clarify.py` | Human-in-the-loop clarification |
| `src/nodes/fetch_postings.py` | Retrieves and maps job postings |
| `src/nodes/dedup_postings.py` | Removes duplicate postings |
| `src/nodes/broaden_search.py` | Expands searches when results are insufficient |
| `src/nodes/analyze_market.py` | Computes market statistics and extracts skills |
| `src/nodes/write_brief.py` | Produces the final structured brief |
| `src/render.py` | Renders the brief as Markdown |

## Human-in-the-Loop Workflow

When a request is ambiguous, the graph pauses using LangGraph's `interrupt()` function.

1. The agent identifies missing or ambiguous information.
2. The clarification node calls `interrupt()` and pauses execution.
3. The interface collects the user's answers.
4. The application resumes the same graph execution using `Command(resume=answers)` and the same thread ID.
5. The workflow continues with the clarified role and location.

An `InMemorySaver` checkpointer is used to preserve execution state during the running application session.

**Limitation:** In-memory checkpoints and clarification sessions are not persistent across application restarts or redeployments.

## Technology Stack

- **Language:** Python
- **Agent orchestration:** LangGraph
- **LLM integration:** LangChain
- **LLM:** Google Gemini
- **Job data:** Adzuna API
- **Backend:** FastAPI, Uvicorn
- **Data validation:** Pydantic
- **Frontend:** HTML, CSS, JavaScript
- **Deployment:** Render

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/SHIVANISANKADIYA/talent-market-scout-agent.git
cd talent-market-scout-agent
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and provide the required API credentials:

```env
GOOGLE_API_KEY=your_google_api_key
GEMINI_MODEL=gemini-2.5-flash
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
```

Do not commit your `.env` file or expose API credentials.

## Running the Application

### Web interface

Start the FastAPI application:

```bash
uvicorn src.api:app --reload
```

Open:

- Web application: http://127.0.0.1:8000/
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

### Command-line interface

Run a clear request:

```bash
python -m src.main "Data Analyst, Bangalore, India" samples/data_analyst_bangalore
```

Run an ambiguous request:

```bash
python -m src.main "Engineer, Texas" samples/engineer_texas
```

The second example triggers clarification questions about engineering discipline and location.

The CLI writes the following artifacts into the specified output directory:

- `request.txt`
- `brief.json`
- `brief.md`
- `qa.md` (when clarification is required)

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` | Serves the web interface |
| `GET /health` | Checks application health |
| `POST /api/analyze` | Starts a market analysis |
| `POST /api/clarify` | Submits clarification answers and resumes analysis |
| `GET /docs` | Interactive API documentation |

Completed `/api/analyze` responses include the deduplicated `postings` array and `duplicates_removed` count alongside the market brief. CORS permits the CareerSpace GitHub Pages origin so its browser client can call the hosted agent. Each posting includes its Adzuna redirect URL; application submission remains on the linked employer or listing site.

## Sample Runs

The repository includes two example scenarios:

### 1. Clear request â€” Data Analyst, Bangalore

Demonstrates a straightforward request that proceeds without clarification.

Files: `samples/data_analyst_bangalore/`

### 2. Ambiguous request â€” Civil Engineer, Austin

Demonstrates human-in-the-loop clarification, including discipline and location refinement.

Files: `samples/engineer_texas/`

Each sample includes the generated market brief and run information.

## Data and Compensation Considerations

Job postings are retrieved from the Adzuna API.

Compensation reporting distinguishes between:

- Employer-disclosed salary figures.
- Adzuna-predicted salary figures.

The source data used by this application does not reliably identify the salary pay period. Therefore, figures are reported without assuming they are annual, monthly, or hourly. Salary recommendations are intentionally omitted when the pay period cannot be established reliably.

Market statistics are computed from the retrieved and deduplicated postings. Results depend on the availability, coverage, and quality of the source data.

## Deployment

The application is deployed using Render.

Deployment configuration:

- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn src.api:app --host 0.0.0.0 --port $PORT`
- Required environment variables: Google Gemini and Adzuna API credentials.

**Live application:** https://talent-market-scout-agent-tzay.onrender.com

## Known Limitations and Future Improvements

- Search coverage depends on Adzuna's supported countries and available postings.
- Job-posting relevance and salary data quality depend on the external source.
- Salary pay periods are not reliably identified, so annual or hourly interpretations are avoided.
- The current checkpointer uses in-memory storage; persistent checkpointing would be needed for sessions across restarts.
- Skill extraction uses an LLM, so relevance and canonicalization can still be improved.
- Future improvements include persistent storage, parallel search execution, search-plan approval, and more robust source validation.

## Tests

Run deterministic deduplication and statistics tests:

```bash
python -m tests.test_dedup_and_stats
```

Run graph smoke tests:

```bash
python -m tests.test_graph_smoke
```

The graph smoke tests use mocked LLM responses and a real Adzuna API call, so an Adzuna API key is required.

## Repository

[GitHub â€” Talent Market Scout Agent](https://github.com/SHIVANISANKADIYA/talent-market-scout-agent)

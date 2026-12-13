\# Talent Market Scout Agent — Technical Write-up



\## 1. Project Overview



Talent Market Scout is an AI-powered talent market intelligence agent built using LangGraph, LangChain, Google Gemini, Adzuna API, and FastAPI. It converts natural-language hiring requests into structured market briefs covering job demand, employer activity, compensation data, relevant skills, and hiring outlook.



The goal is to automate market research while retaining human input whenever the initial request is ambiguous.



\## 2. Architecture and Workflow



The application uses a LangGraph `StateGraph` with a typed `AgentState` and Pydantic models for structured data.



The workflow consists of:



1\. \*\*Intake:\*\* Parses the requested job role and location.

2\. \*\*Clarification:\*\* Identifies missing or ambiguous information and pauses for user input when necessary.

3\. \*\*Search Planning:\*\* Creates a job-search plan based on the clarified request.

4\. \*\*Job Retrieval:\*\* Uses a LangChain tool connected to the Adzuna API. Gemini determines relevant search queries and tool usage.

5\. \*\*Deduplication:\*\* Removes duplicate postings to improve the quality of the dataset.

6\. \*\*Adaptive Search:\*\* Broadens the search when the number of collected postings is insufficient.

7\. \*\*Market Analysis:\*\* Computes demand, employer concentration, compensation statistics, and skill frequency.

8\. \*\*Brief Generation:\*\* Produces a structured Pydantic `MarketBrief`, which is rendered into Markdown and JSON.



Demand and compensation statistics are calculated using Python rather than relying on LLM-generated arithmetic.



\## 3. Human-in-the-Loop Implementation



The clarification node uses LangGraph's `interrupt()` function to pause execution when the requested role or location needs clarification.



The application:

\- Detects the graph interruption.

\- Displays clarification questions in the CLI or web interface.

\- Collects the user's answers.

\- Resumes the existing graph execution using `Command(resume=answers)` and the same thread ID.



An `InMemorySaver` checkpointer maintains execution state during the application session. Clarification history is accumulated in the typed state so that the final report records the complete interaction.



\## 4. Failure Handling and Reliability



Several safeguards are implemented:



\- \*\*Ambiguous requests:\*\* Human clarification prevents unsupported assumptions about role and location.

\- \*\*Insufficient search results:\*\* Conditional routing triggers broader searches.

\- \*\*Duplicate postings:\*\* Deduplication reduces inflated demand counts.

\- \*\*Tool-call limits:\*\* A maximum tool-call bound prevents uncontrolled search loops.

\- \*\*Structured output:\*\* Pydantic models enforce a consistent report structure.

\- \*\*Numerical reliability:\*\* Python computes market statistics and confidence classifications.

\- \*\*Compensation uncertainty:\*\* Employer-disclosed and Adzuna-predicted salary figures are distinguished. Pay periods are not assumed when the source does not reliably identify them.

\- \*\*Session persistence:\*\* In-memory checkpointing is suitable for the current demonstration but does not preserve sessions across application restarts.



\## 5. Limitations and Future Improvements



Current limitations include dependence on Adzuna's coverage and data quality, possible noise in skill extraction, and non-persistent in-memory checkpoints.



Future improvements include persistent checkpoint storage, parallel job searches, search-plan approval before execution, stronger job-posting relevance validation, and additional data sources for broader market coverage.



\## 6. Deployment and Demonstration



\- \*\*GitHub:\*\* https://github.com/SHIVANISANKADIYA/talent-market-scout-agent

\- \*\*Live application:\*\* https://talent-market-scout-agent-tzay.onrender.com

\- \*\*API documentation:\*\* https://talent-market-scout-agent-tzay.onrender.com/docs



The application provides a web interface for submitting requests and responding to clarification questions, along with CLI execution and generated Markdown/JSON reports.


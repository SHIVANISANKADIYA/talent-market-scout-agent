"""analyze_market_node: deterministic demand/compensation stats + batched LLM skill
extraction. Counts and percentiles are plain Python over the full posting list so
every number in the brief traces directly back to real postings; only skill-name
extraction/canonicalization (a genuinely text-understanding task) uses the LLM, and
even that is merged deterministically afterwards.
"""

import math
import statistics
from collections import defaultdict

from pydantic import BaseModel

from src.config import BATCH_SIZE
from src.llm import get_model
from src.state import AgentState, CompensationStats, DemandStats, EmployerCount, Posting, SkillCount


class _SkillTally(BaseModel):
    skill: str
    postings_mentioning: int


class _SkillBatchResult(BaseModel):
    skills: list[_SkillTally]


SKILL_SYSTEM_PROMPT = """You extract job-relevant professional skills from job postings.

The requested role will be provided with each batch.

Rules:
1. Extract only concrete skills explicitly mentioned in the posting.
2. Prioritize skills directly relevant to the requested role and its discipline.
3. Do not include skills from unrelated disciplines just because they appear in a posting.
4. For civil engineering, relevant examples include AutoCAD, Civil 3D, Revit,
   MicroStation, GIS, structural analysis, surveying, geotechnical engineering,
   stormwater management, and project management.
5. Do not classify general IT infrastructure, cloud platforms, or unrelated
   electronics technologies as civil engineering skills unless the posting
   explicitly connects them to the role.
6. Count each skill once per posting.
7. Merge obvious spelling and naming variants.
8. Do not invent skills or infer skills that are not explicitly mentioned.

Return concrete skills and the number of postings mentioning each skill."""


def compute_compensation_stats(
    postings: list[Posting], currency: str, requested_currency: str | None
) -> CompensationStats:
    total = len(postings)

    # Keep source-reported salary figures unchanged.
    # Only non-predicted salaries are used for the main salary statistics.
    disclosed_values: list[float] = []
    with_salary = 0
    predicted_count = 0

    for p in postings:
        values = [
            value
            for value in (p.salary_min, p.salary_max)
            if value is not None and value > 0
        ]

        if not values:
            continue

        with_salary += 1

        if p.salary_is_predicted:
            predicted_count += 1
        else:
            disclosed_values.append(sum(values) / len(values))

    without_salary = total - with_salary

    disclosed_count = len(disclosed_values)

    disclosure_rate = (
        round(disclosed_count / total * 100, 1) if total else 0.0
    )

    predicted_share = (
        round(predicted_count / with_salary * 100, 1)
        if with_salary else 0.0
    )

    median = p25 = p75 = mn = mx = None

    if disclosed_values:
        median = round(statistics.median(disclosed_values), 2)
        mn = round(min(disclosed_values), 2)
        mx = round(max(disclosed_values), 2)

        if len(disclosed_values) >= 2:
            quantiles = statistics.quantiles(disclosed_values, n=4)
            p25 = round(quantiles[0], 2)
            p75 = round(quantiles[2], 2)
        else:
            p25 = p75 = median

    return CompensationStats(
        currency=currency,
        requested_currency=requested_currency if requested_currency != currency else None,
        postings_with_salary=with_salary,
        postings_without_salary=without_salary,
        salary_disclosure_rate_pct=disclosure_rate,
        postings_hourly_detected=0,
        postings_annualized_from_hourly=0,
        median_annual_salary=median,
        p25_annual_salary=p25,
        p75_annual_salary=p75,
        min_annual_salary=mn,
        max_annual_salary=mx,
        predicted_salary_share_pct=predicted_share,
    )



def compute_demand_stats(postings: list[Posting], date_range_days: int, duplicates_removed: int) -> DemandStats:
    total = len(postings)
    employer_counts: dict[str, int] = defaultdict(int)
    for p in postings:
        if p.company:
            employer_counts[p.company] += 1

    top_employers = sorted(
        (EmployerCount(name=name, count=count) for name, count in employer_counts.items()),
        key=lambda e: e.count,
        reverse=True,
    )[:10]

    dates = [p.created.date() for p in postings if p.created]
    weeks = max(date_range_days / 7, 1)
    top_count = top_employers[0].count if top_employers else 0

    return DemandStats(
        total_postings_analyzed=total,
        duplicates_removed=duplicates_removed,
        date_range_days=date_range_days,
        newest_posting_date=max(dates) if dates else None,
        oldest_posting_date=min(dates) if dates else None,
        postings_per_week=round(total / weeks, 1),
        distinct_employers=len(employer_counts),
        top_employers=top_employers,
        employer_concentration_pct=round(top_count / total * 100, 1) if total else 0.0,
    )

def extract_skills_batched(
    postings: list[Posting], role: str
) -> list[SkillCount]:
    if not postings:
        return []

    model = get_model().with_structured_output(_SkillBatchResult)
    totals: dict[str, int] = defaultdict(int)
    canonical_names: dict[str, str] = {}

    num_batches = math.ceil(len(postings) / BATCH_SIZE)
    for i in range(num_batches):
        batch = postings[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]
        listing_text = "\n\n".join(
            f"- {p.title} :: {(p.description_snippet or '')[:300]}" for p in batch
        )
        result: _SkillBatchResult = model.invoke(
            [
                ("system", SKILL_SYSTEM_PROMPT),
                (
                    "human",
                    f"Requested role: {role}\n"
                    f"{len(batch)} postings:\n\n{listing_text}",
                ),
            ]
        )
        for tally in result.skills:
            key = tally.skill.strip().lower()
            canonical_names.setdefault(key, tally.skill.strip())
            totals[key] += tally.postings_mentioning

    total_postings = len(postings)
    skills = [
        SkillCount(
            skill=canonical_names[key],
            postings_mentioning=count,
            pct_of_analyzed=round(count / total_postings * 100, 1),
        )
        for key, count in totals.items()
    ]
    skills.sort(key=lambda s: s.postings_mentioning, reverse=True)
    return skills


def analyze_market_node(state: AgentState) -> dict:
    postings = state["postings"]
    plan = state["search_plan"]

    demand = compute_demand_stats(postings, plan.date_range_days, state["duplicates_removed"])

    country_currency = {
        "us": "USD", "gb": "GBP", "in": "INR", "au": "AUD", "ca": "CAD", "de": "EUR",
        "fr": "EUR", "es": "EUR", "it": "EUR", "nl": "EUR", "be": "EUR", "at": "EUR",
        "pl": "PLN", "br": "BRL", "mx": "MXN", "nz": "NZD", "sg": "SGD", "za": "ZAR",
        "ch": "CHF",
    }.get(plan.country_code, plan.country_code.upper())

    compensation = compute_compensation_stats(postings, country_currency, state.get("currency"))
    skills = extract_skills_batched(postings, state["role"] or "unspecified role")

    notes = [f"Analyzed {len(postings)} postings in {math.ceil(len(postings) / BATCH_SIZE)} skill-extraction batch(es)."]
    if compensation.requested_currency:
        notes.append(
            f"User asked for {compensation.requested_currency} but figures are reported in "
            f"{compensation.currency} (the country searched); no currency conversion was performed."
        )

    return {
        "demand_stats": demand,
        "compensation_stats": compensation,
        "skill_counts": skills,
        "run_notes": notes,
    }

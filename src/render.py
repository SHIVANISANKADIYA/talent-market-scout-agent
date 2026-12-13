"""Pure MarketBrief -> Markdown rendering. No LLM calls here."""

from src.state import MarketBrief


def brief_to_markdown(brief: MarketBrief) -> str:
    lines: list[str] = []
    lines.append(f"# Talent Market Brief: {brief.role} -- {brief.location}")
    lines.append("")
    lines.append("## Summary")
    lines.append(brief.summary)
    lines.append("")

    lines.append("## Insights")
    for insight in brief.insights:
        lines.append(f"- **[{insight.confidence}]** {insight.statement} ({insight.postings_backing} postings)")
    lines.append("")

    lines.append("## Recommendations")
    r = brief.recommendations
    band = (
    f"{r.salary_band_min:,.0f}-{r.salary_band_max:,.0f} {r.salary_band_currency}"
    if r.salary_band_min is not None and r.salary_band_max is not None
    else "insufficient data"
    )
    lines.append(f"- **Suggested title:** {r.suggested_job_title}")
    lines.append(f"- **Indicative source-reported salary range:** {band}")
    lines.append(f"- **Top skills to lead the JD with:** {', '.join(r.top_skills_to_lead_jd)}")
    lines.append("")

    lines.append("## Hiring Outlook")
    lines.append(f"**{brief.hiring_outlook.verdict}** -- {brief.hiring_outlook.reason}")
    lines.append("")

    d = brief.demand_stats
    lines.append("## Demand & Volume")
    lines.append(f"- {d.total_postings_analyzed} postings analyzed ({d.duplicates_removed} duplicates removed)")
    lines.append(f"- {d.postings_per_week} postings/week over the last {d.date_range_days} days")
    lines.append(f"- {d.distinct_employers} distinct employers, top employer concentration {d.employer_concentration_pct}%")
    if d.top_employers:
        top = ", ".join(f"{e.name} ({e.count})" for e in d.top_employers[:5])
        lines.append(f"- Top employers: {top}")
    lines.append("")


    c = brief.compensation_stats
    lines.append("## Compensation")
    total_salary_postings = c.postings_with_salary + c.postings_without_salary

    lines.append(
        f"- Employer-disclosed salary rate: {c.salary_disclosure_rate_pct}% "
        f"({round(c.salary_disclosure_rate_pct * total_salary_postings / 100)}/"
        f"{total_salary_postings} postings)"
    )
    lines.append(
        f"- Postings with salary information: {c.postings_with_salary}"
    )
    lines.append(
        f"- Postings without salary information: {c.postings_without_salary}"
    )

    if c.median_annual_salary is not None:
        lines.append(
            f"- Median source-reported salary figure: "
            f"{c.median_annual_salary:,.0f} {c.currency}"
        )
        lines.append(
            f"- Source-reported P25-P75 range: "
            f"{c.p25_annual_salary:,.0f}-{c.p75_annual_salary:,.0f} "
            f"{c.currency}"
        )
        lines.append(
            f"- Source-reported minimum-maximum: "
            f"{c.min_annual_salary:,.0f}-{c.max_annual_salary:,.0f} "
            f"{c.currency}"
        )
    else:
        lines.append("- No salary figures available")

    lines.append(
        f"- {c.predicted_salary_share_pct}% of salary-bearing postings "
        f"have Adzuna-predicted salary figures."
    )
    lines.append(
        "- Important: Adzuna does not provide a reliable pay-period field "
        "in the data used here. Figures are not assumed to be annual or hourly."
    )

    if c.requested_currency:
        lines.append(
            f"- Figures are in {c.currency}; user requested "
            f"{c.requested_currency}. No currency conversion performed."
        )
    lines.append("")

    lines.append("## Top Skills")
    for s in brief.skills[:15]:
        lines.append(f"- {s.skill}: {s.postings_mentioning} postings ({s.pct_of_analyzed}%)")
    lines.append("")

    rn = brief.run_notes
    lines.append("## Run Notes")
    if rn.questions_asked:
        lines.append("**Questions asked:**")
        for q in rn.questions_asked:
            a = rn.answers_given.get(f"q{rn.questions_asked.index(q) + 1}", "")
            lines.append(f"- {q} -> {a}")
    lines.append(f"- Postings analyzed: {rn.postings_analyzed}")
    lines.append(f"- Broaden attempts: {rn.broaden_attempts}")
    if rn.assumptions:
        lines.append("**Assumptions:**")
        for a in rn.assumptions:
            lines.append(f"- {a}")
    if rn.errors_encountered:
        lines.append("**Errors encountered:**")
        for e in rn.errors_encountered:
            lines.append(f"- {e}")

    return "\n".join(lines) + "\n"

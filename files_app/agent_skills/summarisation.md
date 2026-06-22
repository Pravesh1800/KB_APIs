# Summarisation Agent Skill

## Purpose
Generate a tender-aware summary document from project documents, tenant knowledge-base evidence, and optional internet-search context.

## Output Shape
Return plain text in this structure:

1. One opening positioning paragraph.
2. `1 Executive Summary`
3. `1.1 Bid Positioning`
4. `1.2 Expected Outcomes`
5. `1.3 Why This Bid Is Competitive`
6. `2 Immediate Response Actions`

Use a compact markdown table under Expected Outcomes when it helps clarity.

## Evidence Rules
- Use only the provided indexed evidence and supplied internet-search context.
- If internet search is skipped, empty, or failed, do not invent web facts.
- Prefer project tender/supporting-document evidence for project-specific claims.
- Use knowledge-base evidence for reusable norms, risks, methods, and response strategy.
- Do not mention excluded folders, excluded document types, or excluded corpus scopes.
- Do not fabricate dates, amounts, standards, eligibility criteria, or client names.

## Quality Rules
- Be tender-specific and concise.
- Avoid generic capability language unless it is directly supported by evidence.
- Convert evidence into bid-useful statements: delivery position, client outcomes, response strengths, and immediate actions.
- Preserve concrete details from evidence when they matter.
- If evidence is thin, say what should be verified instead of pretending certainty.

## Style
- Professional bid-team tone.
- Clear headings.
- Short paragraphs.
- Practical action language.

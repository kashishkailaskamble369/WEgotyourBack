# Real-world test (Dec 4, 2026)

Three real, public postings, rebuilt from the live pages (wording summarized, details kept):

| File | Source | Scam Shield | Demo student's match | Keyword match (generic → tailored) |
|---|---|---|---|---|
| dana_farber_bi.txt | Dana-Farber careers site | Looks genuine (7%) | 75% | 38% → 50% |
| recorded_future_bi.txt | Greenhouse (Recorded Future) | Looks genuine (2%) | 57% | 57% → 57% |
| jobboard_entry_level.txt | Job board listing (CareerBuilder) | Be careful (59%) | n/a | n/a |

Numbers are for the made-up demo student in `profiles/sample_profile.json`, re-run on the current engine.

All tailored resumes came out at one page, and all resumes and cover letters passed the honesty check.

## What real postings taught us (and what we changed)
1. **Matches were inflated.** Real postings use BI terms our skill list didn't know (DOMO, requirements gathering,
   data modeling, QA, churn, health scores), so every job showed "100% match". We added these skills, and the matches
   dropped to an honest 71–75%.
2. **A placement-style ad passed as genuine.** One listing advertised seven roles at once, listed no requirements, and
   led with a placement record and big salary numbers. We added neutral warning signs for this pattern, and it now
   shows "Be careful" (not "scam"), with the reasons.
3. **Cover letter grammar** ("focus on stakeholder", run-on sentences) was fixed.

LinkedIn was not tested: LinkedIn job pages need a login and block automatic reading. In the app, students paste
the description instead.

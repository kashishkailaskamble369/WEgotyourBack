import json, sys, subprocess, re
from pathlib import Path
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import hire_engine as he
out = ROOT / "examples"
sample = json.loads((ROOT/"profiles/sample_profile.json").read_text())
jobs = [("bi_analyst_sample", sample, (ROOT/"sample_jobs/5_bi_analyst.txt").read_text(), "sample_student"),
        ("dana_farber_bi", sample, (ROOT/"real_tests/dana_farber_bi.txt").read_text(), "sample_student"),
        ("recorded_future_bi", sample, (ROOT/"real_tests/recorded_future_bi.txt").read_text(), "sample_student"),
        ("healthcare_analyst_sample", sample, (ROOT/"sample_jobs/2_healthcare_analyst.txt").read_text(), "sample_student")]
lines = ["# Example outputs\n", "Made by running the current engine on real and sample postings. Re-create them with `python examples/make_examples.py`.\n",
         "| Job | Profile | Scam Shield | Skill match | Keywords before → after | Pages | Honesty | Files |", "|---|---|---|---|---|---|---|---|"]
for name, p, job, who in jobs:
    s = he.scam_check(job); a = he.analyze(p, job)
    hon = he.honesty_check(p, a["resume"]["text"], he.profile_skills(p))["invented"]
    stem = f"{who}__{name}"
    (out/f"{stem}_resume.docx").write_bytes(he.resume_docx(p, a["resume"]))
    letter = he.cover_letter(p, job, a)
    (out/f"{stem}_cover_letter.docx").write_bytes(he.cover_letter_docx(p, letter))
    (out/f"{stem}_cover_letter.txt").write_text(letter)
    (out/f"{stem}_resume.pdf").write_bytes(he.resume_pdf(p, a["resume"])[0])
    (out/f"{stem}_cover_letter.pdf").write_bytes(he.letter_pdf(p["name"], p.get("contact", []), letter))
    kb, ka = a["keyword_before"], a["keyword_after"]
    kb, ka = kb["score"], ka["score"]
    lines.append(f"| {name.replace('_',' ')} | {who.replace('_',' ')} | {s['verdict']} ({s['risk']}%) | {a['match']}% | {kb}% → {ka}% | {a['pages']} | {'Passed' if not hon else 'Flags: '+', '.join(map(str,hon))} | `{stem}_resume.pdf/.docx`, `{stem}_cover_letter.pdf/.docx` |")
s = he.scam_check((ROOT/"sample_jobs/1_opt_scam.txt").read_text())
lines += ["\n## Scam Shield on the fake OPT posting (`sample_jobs/1_opt_scam.txt`)\n", f"**{s['verdict']}**, risk {s['risk']}%. Red flags found:\n"] + [f"- {f}" for f in s["red_flags"]]
(out/"README.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines))

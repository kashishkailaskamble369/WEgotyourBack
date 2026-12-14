import pathlib
"""
Automated checks for the WEgotyourBack engine.
Run:  python -m pytest -q        (or:  python tests/test_engine.py)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import hire_engine as he  # noqa: E402

PROFILE = json.loads((ROOT / "profiles" / "sample_profile.json").read_text())
JOBS = {p.stem: p.read_text() for p in (ROOT / "sample_jobs").glob("*.txt")}
REAL = {p.stem: p.read_text() for p in (ROOT / "real_tests").glob("*.txt")}


def test_scam_shield_blocks_opt_fee_scam():
    s = he.scam_check(JOBS["1_opt_scam"])
    assert s["verdict"] == "Likely scam" and s["risk"] >= 65
    assert any("pay" in f.lower() for f in s["red_flags"])


def test_scam_shield_passes_genuine_postings():
    for name in ["2_healthcare_analyst", "3_marketing_analyst", "4_supply_chain_analyst", "5_bi_analyst"]:
        assert he.scam_check(JOBS[name])["verdict"] == "Looks genuine", name
    for name in ["dana_farber_bi", "recorded_future_bi"]:
        assert he.scam_check(REAL[name])["verdict"] == "Looks genuine", name


def test_placement_style_listing_is_flagged_careful():
    assert he.scam_check(REAL["jobboard_entry_level"])["verdict"] in ("Be careful", "Likely scam")


def test_resume_is_honest_and_one_page():
    for name in ["2_healthcare_analyst", "5_bi_analyst"]:
        a = he.analyze(PROFILE, JOBS[name])
        assert a["resume"]["honesty"]["ok"], name
        assert a["pages"] == 1, name
        assert a["keyword_after"]["score"] >= a["keyword_before"]["score"], name


def test_honesty_check_catches_invented_skill():
    a = he.analyze(PROFILE, JOBS["5_bi_analyst"])
    import copy
    r = copy.deepcopy(a["resume"])
    first = list(r["groups"])[0]
    r["groups"][first] += ", Snowflake"      # a student types a skill they don't have
    assert not he.refresh(PROFILE, r, a["job_skills"])["resume"]["honesty"]["ok"]


def test_cover_letter_is_honest():
    for name in ["2_healthcare_analyst", "3_marketing_analyst", "5_bi_analyst"]:
        a = he.analyze(PROFILE, JOBS[name])
        assert he.letter_honesty(PROFILE, he.cover_letter(PROFILE, JOBS[name], a)) == [], name


def test_resume_import_reads_structure():
    """Round trip: write a real PDF and Word resume for the (made-up) sample student, read them back, compare."""
    sample = json.loads((ROOT / "profiles" / "sample_profile.json").read_text())
    a = he.analyze(sample, JOBS["2_healthcare_analyst"])
    r = a["resume"]
    for name, data in [("r.pdf", he.resume_pdf(sample, r)[0]), ("r.docx", he.resume_docx(sample, r))]:
        p = he.parse_resume(he.resume_text_from_file(name, data))
        assert p["name"] == sample["name"], name
        assert [(e["org"], e["title"], e["dates"]) for e in p["experience"]] == \
            [(i.get("org", ""), i.get("title", ""), i.get("dates", "")) for i, _ in r["sections"]["experience"]], name
        assert [x["title"] for x in p["projects"]] == [i["title"] for i, _ in r["sections"]["projects"]], name
        assert [(e["school"], e["dates"]) for e in p["education"]] == [(e["school"], e.get("dates", "")) for e in r["education"]], name
        assert p["section_order"][:2] == ["experience", "projects"], name


def test_networking_ranks_own_connections():
    df = he.parse_connections((ROOT / "profiles" / "sample_connections.csv").read_bytes())
    ranked = he.rank_connections(df, REAL["dana_farber_bi"], "Dana-Farber Cancer Institute")
    assert ranked and ranked[0]["kind"] == "Possible hiring side"
    assert he.posting_emails("Questions? careers@acme.com or hr.fake@gmail.com") == ["careers@acme.com"]


def _fake_linkedin_zip() -> bytes:
    """A tiny made-up LinkedIn export (no real person's data)."""
    import io, zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Positions.csv", "Company Name,Title,Description,Location,Started On,Finished On\n"
                   "Acme Retail,Data Analyst Intern,Built a Tableau dashboard for weekly sales,Boston MA,Jun 2025,Aug 2025\n"
                   "Sample University,Analytics Club President,Ran weekly workshops,Boston MA,Sep 2024,\n")
        z.writestr("Projects.csv", "Title,Description,Url,Started On,Finished On\n"
                   "Churn Prediction,Logistic regression in Python to predict churn,,Jan 2025,Mar 2025\n")
        z.writestr("Skills.csv", "Name\nSQL\nGoogle Analytics\n")
        z.writestr("Education.csv", "School Name,Start Date,End Date,Notes,Degree Name,Activities\n"
                   "Sample University,2024,2026,,MS Business Analytics,\n")
        z.writestr("Certifications.csv", "Name,Url,Authority,Started On,Finished On,License Number\n"
                   "Google Analytics Individual Qualification,,Google,,,\n")
    return buf.getvalue()


def test_linkedin_import_and_consistency_check():
    li = he.parse_linkedin_export(_fake_linkedin_zip())
    assert li["experience"][0]["org"] == "Acme Retail"
    assert li["leadership"][0]["title"].startswith("Analytics Club")
    assert li["projects"][0]["title"] == "Churn Prediction"
    assert li["_connections_csv"] is None
    base = {"name": "Jane Doe", "experience": [], "projects": [], "leadership": [], "education": [], "skills": []}
    merged, added = he.merge_linkedin(base, li)
    assert len(merged["projects"]) == 1  # new project added
    again, _ = he.merge_linkedin(merged, li)
    assert len(again["projects"]) == 1  # the same project is not added twice
    issues = he.consistency_check(merged, li)
    assert isinstance(issues, list)



def test_role_and_company_detection_never_guesses_wrong():
    assert he.guess_role_company("Data Solutions Analyst\nLiberty Mutual Insurance · Boston, MA (On-site)\nAbout the job") == \
        ("Data Solutions Analyst", "Liberty Mutual Insurance")
    assert he.guess_role_company("Liberty Mutual Insurance\nData Solutions Analyst\nBoston, MA · Reposted 2 days ago") == \
        ("Data Solutions Analyst", "Liberty Mutual Insurance")
    # description only (no title, no company): leave both blank so the app asks
    assert he.guess_role_company("About the job\nDescription\nOperating at the intersection of business strategy and "
                                 "technical development, the Data Solutions team works with leadership.") == ("", "")
    links = [s["url"] for s in he.networking_plan(PROFILE, REAL["dana_farber_bi"], "Dana-Farber Cancer Institute, Inc.",
                                                  "Senior Business Intelligence Analyst")["searches"]]
    assert all(len(u.split("keywords=")[1].split("+")) <= 7 for u in links)  # short searches that return people



def test_resume_has_no_core_for_this_role_line():
    from docx import Document
    import io
    a = he.analyze(PROFILE, REAL["dana_farber_bi"])
    doc = Document(io.BytesIO(he.resume_docx(PROFILE, a["resume"])))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "core for this role" not in text.lower()
    assert "Programming & data" in text and a["keyword_after"]["score"] >= a["keyword_before"]["score"]



def test_resume_keeps_experience_and_offers_pdf():
    a = he.analyze(PROFILE, JOBS["3_marketing_analyst"])
    for it, bl in a["resume"]["sections"]["experience"]:
        src = next(e for e in PROFILE["experience"] if e["title"] == it["title"] and e.get("org") == it.get("org"))
        assert len(bl) == len(src["bullets"])          # experience is never cut, whatever the job
    pdf, pages = he.resume_pdf(PROFILE, a["resume"])
    assert pdf[:4] == b"%PDF" and pages == 1
    assert he.letter_pdf("Jane Doe", ["Boston, MA"], "Dear Hiring Manager,\n\nHello.")[:4] == b"%PDF"


def test_every_template_downloads_one_page_with_same_experience():
    a = he.analyze(PROFILE, REAL["dana_farber_bi"])
    assert a["added_keywords"] is not None and he.fit_reasons(a, a.get("added_keywords", []), "BI Analyst", "Acme")
    for tpl in he.TEMPLATES:
        r, _removed = he.fit_template(PROFILE, a["resume"], tpl)
        pdf, pages = he.resume_pdf(PROFILE, r, template=tpl)
        assert pdf[:4] == b"%PDF" and pages == 1, tpl
        assert he.resume_docx(PROFILE, r, template=tpl)[:2] == b"PK"
        assert r["sections"]["experience"] == a["resume"]["sections"]["experience"], tpl


def test_paste_people_from_linkedin():
    t = "Alex Chen\nAlex Chen\n · 1st\nBI Manager at Acme\nMessage\nPriya Patel\nPriya Patel\n· 2nd\nRecruiter at Acme\nConnect"
    ppl = he.parse_pasted_people(t, "Acme")
    assert [p["name"] for p in ppl] == ["Alex Chen", "Priya Patel"]
    assert ppl[0]["degree"].startswith("1st") and "Recruiter" in ppl[1]["title"]
    assert "linkedin.com" in he.person_link("Alex Chen", "Acme")


def test_made_up_but_normal_job_reads_correctly():
    """A ChatGPT 'fictional' job: no scam signs, so it isn't flagged, but the app must read it right and say it can't verify the company."""
    j = (pathlib.Path(__file__).parent / "gpt_fictional_job.txt").read_text()
    assert he.guess_role_company(j) == ("Junior Healthcare Data Analyst", "Harborline Health Analytics")
    r = he.scam_check(j)
    assert not r["red_flags"] and "Lists a realistic salary range" in r["trust_signals"]
    assert he.company_check(j, "Harborline Health Analytics")["found"] == []


def test_company_line_then_title_line_is_one_job():
    """'Company – Division <tab> City' then 'Title, Team <tab> Dates' is ONE job (made-up data)."""
    t = ("Jamie Rivera\njamie@example.com\nEXPERIENCE\n"
         "Rivera Traders – Wholesale Distribution\tPune, India\n"
         "Assistant Manager, Operations & Supply Chain\tMay 2024 – Present\n"
         "•   Planned inventory for 700+ products.\n"
         "Northwind Labs\tRemote\nData Analytics Intern (Training Program)\tAug 2026 – Nov 2026\n"
         "•   Built a Python and SQL pipeline.\nEDUCATION\nState University\tPune, India\nBBA\tMay 2026\n")
    p = he.parse_resume(t)
    assert len(p["experience"]) == 2
    e = p["experience"][0]
    assert e["org"] == "Rivera Traders – Wholesale Distribution" and e["title"] == "Assistant Manager, Operations & Supply Chain"
    assert e["dates"] == "May 2024 – Present" and e["location"] == "Pune, India"


def test_portfolio_import_reads_project_pages_and_skips_duplicates():
    """A made-up portfolio whose project links are built by JavaScript, plus a GitHub repo list."""
    home = '<html><script>const P=[{case:"projects/churn.html"},{case:"projects/acme-internship.html"},{case:"projects/sales.html"}]</script></html>'
    page = lambda t, d, tags: (f'<html><head><meta name="description" content="{d}"></head><body><div class="eyebrow">{tags}</div>'
                               f'<h1>{t}</h1><h2>What I built</h2><p>Built a model in Python that flagged 1,240 at-risk customers.</p></body></html>')
    site = {"https://jamie.github.io/": home,
            "https://jamie.github.io/projects/churn.html": page("Customer churn model", "Predicting which customers leave.", "Analytics · Python · SQL"),
            "https://jamie.github.io/projects/acme-internship.html": page("Inventory dashboards at Acme", "Work from my Acme Corp internship.", "Power BI"),
            "https://jamie.github.io/projects/sales.html": page("Sales forecasting", "Forecasting weekly sales for 40 stores.", "R · Time series")}
    repos = [{"name": "nlp-reviews", "description": "Sentiment analysis of 20,000 product reviews.", "language": "Python", "topics": ["nlp"], "html_url": "u"},
             {"name": "jamie.github.io", "description": "site", "fork": False}, {"name": "forked", "description": "x", "fork": True}]
    found = he.portfolio_projects("jamie.github.io", fetch=lambda u: site[u], github_api=lambda u: repos)
    assert [f["title"] for f in found] == ["Customer churn model", "Inventory dashboards at Acme", "Sales forecasting", "Nlp reviews"]
    assert found[0]["tools"] == "Python, SQL" and found[0]["bullets"][0] == "Predicting which customers leave."
    prof = {"projects": [{"title": "Sales Forecasting for 40 Stores", "bullets": ["Forecast weekly sales for 40 stores in R."]}],
            "experience": [{"title": "Data Intern", "org": "Acme Corp", "bullets": []}]}
    assert [f["title"] for f in he.new_projects(prof, found)] == ["Customer churn model", "Nlp reviews"]


def test_company_found_in_handshake_indeed_and_careers_pages():
    d = pathlib.Path(__file__).parent / "postings"
    got = {f: he.guess_role_company((d / f"{f}.txt").read_text()) for f in ("handshake", "careers", "indeed", "plain")}
    assert got["handshake"] == ("Analytics & Data Intern, Summer 2027", "Wellington Management")
    assert got["careers"] == ("Business Analyst, Supply Chain Operations", "Bose")
    assert got["indeed"] == ("Data Analyst", "Liberty Mutual Insurance")
    assert got["plain"] == ("Junior Data Analyst", "")        # no company named: the app asks instead of guessing
    assert len(he.sponsorship("", "")["links"]) == 3            # H-1B links show even without a company


def test_sponsorship_reads_the_posting():
    assert he.sponsorship("We are unable to sponsor visas.")["status"] == "No"
    assert he.sponsorship("H-1B sponsorship available.")["status"] == "Yes"
    assert he.sponsorship("We build dashboards.", "Acme")["status"] == "Not mentioned"



def test_reads_other_resume_styles():
    """Numeric dates (01/2026 - 05/2027), 'WORK EXPERIENCE' / 'ACADEMIC PROJECT' / 'ACTIVITIES/SKILLS' headings,
    and a project with its own location + organization line. Made-up person."""
    text = "\n".join(["  Sam Rivera", "Boston, MA | sam@example.edu | github.com/samr", "EDUCATION",
                      "Sample University\tBoston, MA", "Candidate for Master of Science in Business Analytics - GPA: 3.9\t01/2026 - 05/2027",
                      "TECHNICAL SKILLS", "Programming Languages: Python, SQL", "WORK EXPERIENCE",
                      "Acme Analytics\tBoston, MA", "Data Analyst\t04/2026 - Present", "●    Built Tableau dashboards for the sales team",
                      "Beta Corp\tChicago, IL", "Sales Consultant\t07/2023 - 06/2024", "●    Closed 20 deals and managed 15 accounts",
                      "ACADEMIC PROJECT", "Churn Drivers Study\tBoston, MA", "Sample University\t05/2026 - 08/2026",
                      "●    Ran regression analysis in R on customer data", "ACTIVITIES/SKILLS",
                      "Activities: Club President - Analytics Club (2024-2025),", "Hackathon Finalist 2025",
                      "Languages: English, Spanish"])
    p = he.parse_resume(text)
    assert [(e["org"], e["title"], e["dates"]) for e in p["experience"]] == [
        ("Acme Analytics", "Data Analyst", "04/2026 - Present"), ("Beta Corp", "Sales Consultant", "07/2023 - 06/2024")]
    assert len(p["projects"]) == 1 and p["projects"][0]["org"] == "Sample University"
    assert p["education"][0]["dates"] == "01/2026 - 05/2027" and p["degree_short"] == "MS Business Analytics"
    assert p["section_order"] == ["education", "skills", "experience", "projects", "leadership"]
    assert p["section_titles"]["experience"] == "Work Experience"
    assert p["leadership_lines"]["Activities"].endswith("Hackathon Finalist 2025")
    a = he.analyze(p, JOBS["5_bi_analyst"])
    assert a["pages"] == 1 and len(a["resume"]["sections"]["experience"]) == 2



def test_reads_many_experience_layouts():
    """Five common ways people lay out a job: all on one line, title first, dates inside the line,
    every piece on its own line (Word), and 'Title, Company'. Made-up people."""
    V = {
    "one_line_pipes": ("EXPERIENCE\nData Analyst | Acme Corp | Boston, MA\tJun 2023 – Present\n• Built SQL dashboards\nSales Intern | Beta Inc. | Chicago, IL\tMay 2022 – Aug 2022\n• Closed deals",
                       [("Acme Corp","Data Analyst","Boston, MA","Jun 2023 – Present"),("Beta Inc.","Sales Intern","Chicago, IL","May 2022 – Aug 2022")]),
    "title_first_two_lines": ("PROFESSIONAL EXPERIENCE\nData Analyst\tJune 2023 – Present\nAcme Corp, Boston, MA\n• Built SQL dashboards\nMarketing Intern\tSummer 2022\nBeta Inc.\n• Ran campaigns",
                       [("Acme Corp, Boston, MA","Data Analyst","","June 2023 – Present"),("Beta Inc.","Marketing Intern","","Summer 2022")]),
    "embedded_dates": ("WORK EXPERIENCE\nAcme Corp — Data Analyst (Jan 2023 – Present)\n• Built SQL dashboards\nBeta Inc. — Business Analyst Intern (2021 – 2022)\n• Wrote reports",
                       [("Acme Corp","Data Analyst","","Jan 2023 – Present"),("Beta Inc.","Business Analyst Intern","","2021 – 2022")]),
    "no_tabs_word": ("EXPERIENCE\nAcme Corp\nData Analyst\nBoston, MA\nJanuary 2023 - Present\n• Built SQL dashboards\nBeta Inc.\nOperations Associate\nMarch 2021 - December 2022\n• Wrote reports",
                       [("Acme Corp","Data Analyst","Boston, MA","January 2023 - Present"),("Beta Inc.","Operations Associate","","March 2021 - December 2022")]),
    "title_comma_company": ("EMPLOYMENT HISTORY\nSenior Consultant, Deloitte\tNew York, NY | Aug 2020 – Jul 2022\n• Led audits\nAnalyst, KPMG\tNew York, NY | Jul 2018 – Jul 2020\n• Prepared models",
                       [("Deloitte","Senior Consultant","New York, NY","Aug 2020 – Jul 2022"),("KPMG","Analyst","New York, NY","Jul 2018 – Jul 2020")]),
    }
    for name, (text, expected) in V.items():
        p = he.parse_resume("Jane Doe\njane@x.com\n" + text)
        got = [(e["org"], e["title"], e.get("location", ""), e.get("dates", "")) for e in p["experience"]]
        assert got == expected, (name, got)


def test_scam_shield_catches_polished_fakes():
    """10 smooth, AI-style fake postings (fake check, reshipping, money mule, training fee...) must all be
    'Likely scam'; realistic genuine postings must pass."""
    import scam_cases as sc
    for name, text in sc.FAKE.items():
        assert he.scam_check(text)["verdict"] == "Likely scam", name
    for name, text in sc.GENUINE.items():
        assert he.scam_check(text)["verdict"] == "Looks genuine", name


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("passed:", f.__name__)
    print(f"All {len(fns)} checks passed.")

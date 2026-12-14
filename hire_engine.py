"""
WEgotyourBack engine: scam check, job type, skill match, project picker and
honest keyword-tailored resume. Used by app.py (Streamlit).
"""
import io
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import joblib
import numpy as np
from collections import Counter
import warnings
warnings.filterwarnings("ignore", message=".*Trying to unpickle estimator.*")
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).parent
_scam = joblib.load(ROOT / "models" / "scam_model.joblib")
SCAM_PIPE, SCAM_THRESHOLD = _scam["pipeline"], _scam["threshold"]
FUNC_PIPE = joblib.load(ROOT / "models" / "function_model.joblib")


def _make_models_work_on_any_sklearn(*pipes):
    """The models are saved with scikit-learn 1.9. Older versions (e.g. Anaconda's base Python) still look for a
    `multi_class` setting that 1.9 no longer stores. Filling it in with the value 1.9 behaves like keeps every
    prediction the same, so the app runs in either Python."""
    for pipe in pipes:
        for _, step in getattr(pipe, "steps", []):
            if step.__class__.__name__ == "LogisticRegression" and "multi_class" not in step.__dict__:
                step.multi_class = "auto"


_make_models_work_on_any_sklearn(SCAM_PIPE, FUNC_PIPE)


def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text or ""))
    return re.sub(r"\s+", " ", text).strip().lower()


# ---------------------------------------------------------------------------
# 1. Scam Shield = trained model + modern red-flag rules
# ---------------------------------------------------------------------------
# The training data is from 2012-2014. Today's scams (chat apps, crypto, fees for
# visa paperwork) are not in it, so we add explicit, explainable rules on top.
RED_FLAGS = [
    (r"\b(pay|send|deposit|fee|purchase|buy)\b[^.]{0,60}\b(fee|kit|training|equipment|processing|activation|registration|\$\s?\d+)", 0.55,
     "Asks you to pay money before or to start the job"),
    (r"\b(telegram|whatsapp|signal app|google hangouts|wickr|skype interview)\b", 0.40,
     "Moves contact or interviews to a chat app"),
    (r"[\w.+-]+@(gmail|yahoo|outlook|hotmail|aol|proton)\.(com|me)", 0.30,
     "Uses a free personal email address, not a company domain"),
    (r"\b(no interview|without (an )?interview|hired immediately|instant hire|start today)\b", 0.35,
     "Promises a job without a real interview"),
    (r"\b(opt|cpt|e-verify|visa|f-1|h-1b|sponsorship)\b[^.]{0,80}\b(fee|pay|guarantee|guaranteed|letter)\b", 0.55,
     "Ties a payment or guarantee to your visa or work authorization"),
    (r"\b(guaranteed|guarantee)\b[^.]{0,40}\b(job|placement|income|employment|offer)\b", 0.30,
     "Guarantees a job or income"),
    (r"\b(check|cheque)\b[^.]{0,60}\b(deposit|cash|send back|return)\b", 0.45,
     "Mentions depositing a check and sending money back"),
    (r"\b(bitcoin|crypto|usdt|gift cards?|zelle|cash ?app|western union|moneygram|venmo)\b", 0.40,
     "Involves crypto, gift cards or money-transfer apps"),
    (r"\b(training|registration|processing|onboarding|placement|application|activation|enrollment|program)\s+fees?\b", 0.50,
     "Charges a fee (training, registration or placement)"),
    (r"\b(receive|forward|reship|re-ship|repackage)\w*\b[^.]{0,60}\b(packages?|parcels?|shipments?)\b|\breship", 0.60,
     "Asks you to receive and reship packages from home (a common money-laundering scam)"),
    (r"(personal|your (own )?)bank account[^.]{0,80}\b(payments?|transfer|funds|deposit)|\btransfer (the )?funds\b|"
     r"receive (client |customer )?payments|commission (on|per) (every |each )?transaction", 0.60,
     "Wants money to pass through your own bank account (money-mule scam)"),
    (r"\b(check|cheque|funds)\b[^.]{0,80}\b(purchase|buy)\b[^.]{0,60}\b(equipment|laptop|software|supplies|computer)|approved vendor", 0.55,
     "Sends you a check to buy equipment from 'their' vendor (fake-check scam)"),
    (r"\b(initial|small|security|refundable) deposit\b|make (a|an) (initial )?deposit|deposit (it|the check)", 0.45,
     "Asks you to make or handle a deposit"),
    (r"interview[^.]{0,40}\b(via|over|through|on)\b[^.]{0,15}\b(text|chat|teams chat|google chat|hangouts|telegram|whatsapp|signal)\b|"
     r"\b(text|message|whatsapp) (me|us)\b[^.]{0,30}(\(?\d{3}\)?[ -.]?\d{3}[ -.]?\d{4})", 0.40,
     "Interviews by text or chat instead of a real call with the team"),
    (r"date of birth|\b(banking|bank) details\b|your (full )?name,? (age|address)|age and location", 0.40,
     "Asks for personal details (date of birth, address, bank) before any interview"),
    (r"offer (letter )?(within|in) (24|48) hours|receive your offer (letter )?by email|hired (the )?same day|offer today", 0.35,
     "Promises an offer within hours"),
    (r"(prefers? to remain|remain) confidential|confidential (client|company|employer)", 0.20,
     "Hides who the employer is"),
    (r"\b(errands|run errands)\b[^.]{0,80}\b(purchases?|payments?|gift)|on my behalf", 0.40,
     "Personal-assistant job that handles purchases or payments for a stranger"),
    (r"get paid to shop|secret shopper|mystery shopper|evaluate money transfer", 0.50,
     "Mystery-shopper job (a well-known fake-check scam)"),
    (r"\b(ssn|social security number|bank account (number|details)|routing number)\b", 0.40,
     "Asks for your SSN or bank details up front"),
    (r"\b(urgent|urgently|immediate(ly)? hiring|act fast|limited (slots|spots))\b", 0.15,
     "Pressure or urgency language"),
    (r"(helped|placed) (thousands|hundreds) of (candidates|students|people)|land (full-time )?jobs at (tech leaders|top companies)", 0.25,
     "Advertises a placement record instead of describing a job (common in training or placement programs that may charge fees)"),
]

ROLE_WORDS = r"(software (programmer|engineer)s?|java( full stack)? developers?|python(/java)? developers?|data analysts?|data engineers?|data scientists?|machine learning engineers?|devops|qa testers?|business analysts?)"


# Plain-language "why this matters" for each red flag (matched on the start of the flag text).
FLAG_HELP = [
    ("Asks you to pay", "Real employers pay you. They never charge you to apply, train, or start."),
    ("Charges a fee", "Training, registration or placement fees are how fake 'programs' make money. Real jobs train you for free."),
    ("Moves contact or interviews to a chat app", "Real recruiters use company email and video calls. Telegram, WhatsApp or Signal is a way to hide who they are."),
    ("Interviews by text or chat", "Real hiring includes talking to the team. A text-only 'interview' means nobody real is checking you."),
    ("Uses a free personal email", "Companies email from their own domain (name@company.com), not Gmail, Outlook or Yahoo."),
    ("Promises a job without a real interview", "Nobody hires a stranger without an interview. 'No interview needed' is a hook."),
    ("Promises an offer within hours", "Real hiring takes days or weeks. Speed is used to stop you from checking."),
    ("Ties a payment or guarantee to your visa", "Employers never charge for OPT, E-Verify or visa paperwork. This targets international students."),
    ("Guarantees a job or income", "No real employer can guarantee a job or income before hiring you."),
    ("Mentions depositing a check", "Fake checks bounce days later, after you've sent real money back. You lose that money."),
    ("Sends you a check to buy equipment", "The check is fake. You pay the 'vendor' with real money, then the check bounces."),
    ("Asks you to make or handle a deposit", "Any job that needs your money first is a scam."),
    ("Involves crypto, gift cards", "Gift cards, crypto and payment apps can't be traced or refunded. Scammers love them."),
    ("Asks you to receive and reship packages", "These packages are usually bought with stolen cards. You become part of the crime."),
    ("Wants money to pass through your own bank account", "This is money laundering. Your account can be frozen and you can be held responsible."),
    ("Asks for personal details", "Your date of birth, address and bank details are enough to steal your identity."),
    ("Asks for your SSN or bank details up front", "Employers only need your SSN and bank details after a real offer, through official HR forms."),
    ("Hides who the employer is", "If you can't tell who you'd work for, you can't check they exist."),
    ("Personal-assistant job", "Strangers who need you to buy things or move money 'for them' are running a scam."),
    ("Mystery-shopper job", "Real mystery shopping never asks you to deposit checks or send money."),
    ("Pay of", "When pay is far above normal for easy work, it's bait."),
    ("$", "When pay is far above normal for easy work, it's bait."),
    ("Pressure or urgency language", "Rushing you ('apply in 24 hours', 'limited spots') stops you from checking."),
    ("Advertises a placement record", "Placement programs often charge students fees and aren't the employer."),
    ("Advertises many different roles", "Real postings describe one specific job."),
    ("No specific requirements", "Real jobs say what skills they need. Vague postings are cheap to mass-produce."),
]

REPORT_LINKS = {"Report to the FTC": "https://reportfraud.ftc.gov/",
                "Report to the FBI (IC3)": "https://www.ic3.gov/"}


def explain_flag(flag: str) -> str:
    return next((h for k, h in FLAG_HELP if flag.startswith(k)), "")


def _pay_flags(t: str) -> list:
    """Pay that is too good to be true for the effort asked (a classic scam hook)."""
    flags = []
    hourly = [float(x.replace(",", "")) for x in re.findall(r"\$\s?(\d{2,3}(?:\.\d{2})?)\s*(?:-|to|–)?\s*(?:\$\s?\d{2,3})?\s*(?:/|per|an|a)\s*(?:hour|hr)\b", t)]
    weekly = [float(x.replace(",", "")) for x in re.findall(r"\$\s?(\d{3,5}(?:,\d{3})?)\s*(?:/|per|a)?\s*(?:week|weekly)\b", t)]
    easy = re.search(r"no (prior )?(experience|degree)( or experience)? (is )?(required|needed|necessary)|no experience|"
                     r"entry[- ]level|we will train you|full training|earn while you learn|part[- ]time|flexible hours", t)
    if hourly and easy and max(hourly) >= 35:
        flags.append((f"Pay of ${max(hourly):.0f}/hour for easy or entry-level work is too good to be true", 0.40))
    elif hourly and max(hourly) >= 70 and re.search(r"entry[- ]level|junior|trainee|assistant", t):
        flags.append((f"Pay of ${max(hourly):.0f}/hour is far above market for this level", 0.35))
    if weekly and easy and max(weekly) >= 500:
        flags.append((f"${max(weekly):.0f} a week for easy part-time work is too good to be true", 0.35))
    return flags


def _vague_posting_flags(t: str) -> list:
    flags = _pay_flags(t)
    roles = {m.group(0).rstrip("s") for m in re.finditer(ROLE_WORDS, t)}
    if len(roles) >= 4:
        flags.append(("Advertises many different roles in one posting instead of one specific job", 0.25))
    if not re.search(r"(requirements?|qualifications?|what you('ll| will) (bring|need)|you have|must have|experience (with|in)|"
                     r"looking for|degree in|knowledge of|bachelor|master['’]?s|proficien|familiar(ity)? with|skills)", t):
        flags.append(("No specific requirements or qualifications listed", 0.20))
    return flags


TRUST_SIGNALS = [
    (r"(apply|applications?)[^.]{0,40}\b(careers? (page|site)|our website|company website|workday|greenhouse|lever)", 0.30,
     "Applies through the company's own careers site"),
    (r"(salary|pay|compensation)( range)?\s*[:·\-–]?\s*\$\s?\d{2,3},?\d{3}\s*(-|to|–|—)\s*\$\s?\d{2,3},?\d{3}", 0.20,
     "Lists a realistic salary range"),
    (r"\b(about us|we are a|is a (fast-growing|regional|leading|university-affiliated))", 0.15,
     "Describes the company"),
]


def scam_check(text: str) -> dict:
    t = clean(text)
    p_model = float(SCAM_PIPE.predict_proba([t])[0, 1])
    # convert model probability to a 0-1 risk anchored at the tuned threshold
    model_risk = min(1.0, p_model / SCAM_THRESHOLD * 0.5) if p_model < SCAM_THRESHOLD else 0.5 + 0.5 * (p_model - SCAM_THRESHOLD) / (1 - SCAM_THRESHOLD)
    trust = []
    for pattern, weight, reason in TRUST_SIGNALS:
        if re.search(pattern, t):
            trust.append(reason)
            model_risk *= (1.0 - weight)
    flags, keep = [], 1.0 - model_risk
    for pattern, weight, reason in RED_FLAGS:
        if re.search(pattern, t):
            flags.append(reason)
            keep *= (1.0 - weight)
    for reason, weight in _vague_posting_flags(t):
        flags.append(reason)
        keep *= (1.0 - weight)
    risk = 1.0 - keep
    # words in THIS posting that pushed the model towards "fake"
    tfidf, clf = SCAM_PIPE.named_steps["tfidf"], SCAM_PIPE.named_steps["clf"]
    vec = tfidf.transform([t])
    contrib = vec.toarray()[0] * clf.coef_[0]
    vocab = tfidf.get_feature_names_out()
    top = [vocab[i] for i in np.argsort(contrib)[::-1][:6] if contrib[i] > 0.05]
    if risk >= 0.65:
        verdict = "Likely scam"
    elif risk >= 0.3:
        verdict = "Be careful"
    else:
        verdict = "Looks genuine"
    return {"risk": round(risk * 100), "model_probability": round(p_model * 100), "verdict": verdict,
            "red_flags": flags, "trust_signals": trust, "model_words": top}


# ---------------------------------------------------------------------------
# 2. Job type
# ---------------------------------------------------------------------------
def job_type(text: str) -> list:
    proba = FUNC_PIPE.predict_proba([clean(text)])[0]
    order = np.argsort(proba)[::-1][:3]
    return [(FUNC_PIPE.classes_[i], round(float(proba[i]) * 100)) for i in order]


# ---------------------------------------------------------------------------
# 3. Skills: canonical name -> ways people write it
# ---------------------------------------------------------------------------
SKILLS = {
    "SQL": [r"sql", r"t-sql", r"postgres(ql)?", r"mysql"],
    "Python": [r"python"],
    "R": [r"\br\b(?! &)", r"rstudio"],
    "Excel": [r"excel", r"spreadsheets?"],
    "Advanced Excel": [r"advanced excel", r"pivot tables?", r"vlookup", r"xlookup"],
    "Tableau": [r"tableau"],
    "Power BI": [r"power ?bi"],
    "Looker": [r"looker"],
    "Data visualization": [r"data visuali[sz]ation", r"dashboards?", r"visuali[sz]e data"],
    "Dashboards": [r"dashboards?"],
    "Statistics": [r"statistic(s|al)", r"hypothesis test(ing)?", r"regression", r"econometrics"],
    "A/B testing": [r"a/b test(ing|s)?", r"experimentation", r"split test(ing)?"],
    "Machine learning": [r"machine learning", r"\bml\b", r"predictive model(ing|s)?", r"scikit-learn", r"sklearn", r"fine-tun(ed|e|ing)", r"classifiers?\b"],
    "Forecasting": [r"forecast(ing|s)?", r"time[- ]series"],
    "Data cleaning": [r"data cleaning", r"clean(ed|ing)? data", r"data wrangling", r"data quality"],
    "ETL": [r"\betl\b", r"data pipelines?"],
    "pandas": [r"pandas"],
    "Customer segmentation": [r"segmentation", r"clustering", r"k-means"],
    "Google Analytics": [r"google analytics", r"\bga4\b"],
    "Marketing analytics": [r"marketing analytics", r"campaign (performance|analysis|analytics)"],
    "SEO": [r"\bseo\b"],
    "CRM": [r"\bcrm\b", r"salesforce", r"hubspot"],
    "Supply chain": [r"supply chain"],
    "Inventory management": [r"inventory", r"replenishment", r"stockouts?"],
    "Logistics": [r"logistics", r"shipping", r"transportation", r"\btransport\b", r"dispatch"],
    "Procurement": [r"procurement", r"sourcing", r"purchasing", r"suppliers?"],
    "Demand planning": [r"demand planning", r"demand forecast(ing)?"],
    "SAP": [r"\bsap\b"],
    "ERP": [r"\berp\b"],
    "Lean / Six Sigma": [r"lean", r"six sigma"],
    "Process improvement": [r"process improvement", r"process optimi[sz]ation", r"streamline", r"value stream", r"process mapping", r"bottlenecks?"],
    "Automation": [r"automat(e|ed|ion|ing)", r"uipath", r"\brpa\b"],
    "Healthcare data": [r"healthcare data", r"clinical data", r"patient data", r"claims data", r"\behr\b", r"\bemr\b", r"\bepic\b",
                        r"\bcms\b", r"nursing[- ]home", r"patient (drug )?reviews", r"medical insurance"],
    "HIPAA": [r"hipaa"],
    "Financial analysis": [r"financial analysis", r"financial model(ing|s)?", r"valuation", r"\bdcf\b"],
    "Budgeting": [r"budget(ing|s)?"],
    "Project management": [r"project management", r"managed (the )?project", r"agile", r"scrum"],
    "Stakeholder communication": [r"stakeholders?", r"present(ed|ing|ations?) (findings|insights|results)", r"communicat(e|ion) (insights|findings)"],
    "Data storytelling": [r"storytelling", r"tell(ing)? (a |the )?story"],
    "Leadership": [r"\bled\b", r"leadership (role|experience|skills)", r"president", r"treasurer", r"captain", r"mentor(ed|ing)?"],
    "Cloud (AWS/Azure/GCP)": [r"\baws\b", r"azure", r"\bgcp\b", r"google cloud", r"bigquery", r"snowflake"],
    "Git": [r"\bgit\b", r"github"],
    "Java": [r"\bjava\b(?!script)"],
    "Generative AI / LLMs": [r"generative ai", r"\bgen ?ai\b", r"\bllms?\b", r"large language models?", r"\bgpt", r"openai", r"\bbert\b"],
    "Market research": [r"market (research|sizing)", r"sized the market", r"competitor(s)? (benchmark|analysis)", r"benchmarked competitors", r"competitive analysis"],
    "Optimization": [r"linear programming", r"optimi[sz]ation model", r"operations research"],
    "Geospatial analysis": [r"geospatial", r"\bgis\b", r"mapped [\d,]+ ", r"spatial analysis"],
    "Web apps (Flask)": [r"\bflask\b", r"web app"],
    "Jira": [r"jira"],
    "DOMO": [r"\bdomo\b"],
    "Requirements gathering": [r"(gather(ing)?|collect(ing)?|defin(e|ing)) (business )?requirements", r"requirements gathering", r"project charters?"],
    "Data modeling": [r"data model(s|ing)?\b", r"data design", r"clarity data models?", r"star schema", r"\bdbt\b"],
    "Data QA / testing": [r"\bqa\b", r"quality assurance", r"data validation", r"re-?check(ed)? every answer", r"\btests?\b of"],
    "Churn / customer analytics": [r"churn", r"customer health", r"retention analysis", r"customer analytics", r"customer lifetime"],
    "KPI & metrics design": [r"\bkpis?\b", r"scor(e|ing) (model|framework)s?", r"scoring model", r"metrics? (design|framework)", r"health score"],
}
_SKILL_RX = {k: re.compile("|".join(rf"(?<![a-z]){v}" for v in vs), re.I) for k, vs in SKILLS.items()}


def find_skills(text: str) -> dict:
    """Return {canonical skill: exact wording used in this text}."""
    hits = []
    for skill, rx in _SKILL_RX.items():
        m = rx.search(text or "")
        if m:
            hits.append((m.start(), skill, m.group(0).strip()))
    found = {skill: word for _, skill, word in sorted(hits)}   # ordered by first appearance
    if "Dashboards" in found and "Data visualization" in found:
        found.pop("Dashboards")
    return found


# ---------------------------------------------------------------------------
# 4. Profile helpers
# ---------------------------------------------------------------------------
def item_text(item: dict) -> str:
    return " ".join([item.get("title", ""), item.get("org", ""), item.get("tools", ""), " ".join(item.get("bullets", []))])


def profile_skills(profile: dict) -> set:
    edu = " ".join(e.get("details", "") for e in profile.get("education", []))
    text = " ".join([", ".join(profile.get("skills", [])), edu] + [item_text(i) for i in all_items(profile)])
    return set(find_skills(text))


def all_items(profile: dict) -> list:
    out = []
    for section in ("experience", "projects", "leadership"):
        for it in profile.get(section, []):
            out.append({**it, "section": section})
    return out


DOMAIN = {"Healthcare data", "HIPAA", "Supply chain", "Inventory management", "Logistics", "Procurement", "Demand planning",
          "Marketing analytics", "Customer segmentation", "Google Analytics", "SEO", "CRM", "Financial analysis"}
METHODS = {"Machine learning", "Statistics", "Forecasting", "A/B testing", "Optimization", "Generative AI / LLMs",
           "Market research", "Geospatial analysis", "Process improvement", "Data visualization"}


def weight(skill: str) -> int:
    return 3 if skill in DOMAIN else 2 if skill in METHODS else 1


def relevance(job: str, items: list, job_skills: set) -> list:
    tf = FUNC_PIPE.named_steps["tfidf"]
    jv = tf.transform([clean(job)])
    iv = tf.transform([clean(item_text(i)) for i in items])
    sims = cosine_similarity(iv, jv).ravel()
    sims = sims / (sims.max() or 1)
    scored = []
    for it, s in zip(items, sims):
        sk = set(find_skills(item_text(it)))
        overlap = sum(weight(k) for k in sk & job_skills) / (sum(weight(k) for k in job_skills) or 1)
        score = 0.45 * float(s) + 0.55 * min(1.0, overlap * 2.5)
        shared = sorted(sk & job_skills, key=lambda k: -weight(k))
        scored.append({**it, "score": round(score, 2), "shared_skills": shared})
    return scored


# ---------------------------------------------------------------------------
# 5. Match + tailored ONE-PAGE resume
# ---------------------------------------------------------------------------
NO_ECHO = {"stakeholders", "dashboards", "inventory", "logistics", "lean", "storytelling", "leadership", "spreadsheets", "shipping"}
NOT_SUMMARY = {"Stakeholder communication", "Leadership", "Excel", "Data cleaning"}
PROPER = {"SQL", "Python", "R", "Excel", "Tableau", "Power BI", "Looker", "SAP", "ERP", "HIPAA", "ETL", "CRM", "SEO", "Git", "Jira",
          "Google Analytics", "A/B testing", "Advanced Excel", "Lean / Six Sigma", "Cloud (AWS/Azure/GCP)", "Java"}

# From the richest resume to the leanest. The first layout that fits on ONE page wins.
def layouts(n_proj: int, has_summary: bool = True, own_count: int = 0) -> list:
    """Experience, leadership, education and the summary are never cut or changed. Projects swap for the job: we keep
    the same number of projects the student's own resume has, and only show fewer if the page would overflow."""
    top = min(n_proj, own_count or 6)
    out = []
    for n in range(top, 0, -1):
        out += [dict(n_projects=n, proj_bullets=99, summary=has_summary, extra_kw=True),
                dict(n_projects=n, proj_bullets=99, summary=has_summary, extra_kw=False),   # template first, keywords second
                dict(n_projects=n, proj_bullets=1, summary=has_summary, extra_kw=False)]
    return out or [dict(n_projects=0, proj_bullets=1, summary=has_summary)]


def analyze(profile: dict, job: str) -> dict:
    job_found = find_skills(job)              # skill -> the job's own wording, in order of appearance
    job_sk = set(job_found)
    mine = profile_skills(profile)
    have, missing = sorted(job_sk & mine), sorted(job_sk - mine)
    match = round(100 * len(have) / (len(job_sk) or 1))

    scored = relevance(job, all_items(profile), job_sk)
    exp = [s for s in scored if s["section"] == "experience"]            # keep newest-first order
    proj = sorted([s for s in scored if s["section"] == "projects"], key=lambda x: -x["score"])
    lead = [s for s in scored if s["section"] == "leadership"]           # short one-liners, keep all

    for it in exp + proj:
        it["why"] = ("Shows " + ", ".join(it["shared_skills"][:3]) + " that this job asks for") if it["shared_skills"] \
            else "Closest match in wording to this job"

    # ---- fit to one page --------------------------------------------------------------
    chosen = None
    has_summary = bool(profile.get("summary")) or profile.get("source") == "linkedin"
    for lay in layouts(len(proj), has_summary, profile.get("resume_project_count", 0)):
        r = build_resume(profile, job_found, exp, proj[:lay["n_projects"]], lead, mine, lay)
        pages = page_count(profile, r)
        chosen = (lay, r, pages)
        if pages == 1:
            break
    lay, tailored, pages = chosen
    kept, dropped = proj[:lay["n_projects"]], proj[lay["n_projects"]:]
    for it in dropped:
        it["why"] = "Left out to keep the resume to one page" if it["shared_skills"] and it["score"] > 0.3 else \
            "Low overlap with this job" + (f" (only {', '.join(it['shared_skills'])})" if it["shared_skills"] else "")

    # generic resume = same layout, no tailoring (projects in the student's own order)
    generic = build_resume(profile, {}, exp, [s for s in scored if s["section"] == "projects"][:lay["n_projects"]],
                           lead, mine, lay)
    own_first = [i["title"] for i in [s for s in scored if s["section"] == "projects"][:lay["n_projects"]]]
    kept_titles = [i["title"] for i in kept]
    before, after = keyword_score(generic["text"], job_found), keyword_score(tailored["text"], job_found)
    return {"job_skills": job_found, "have": have, "missing": missing, "match": match,
            "kept": kept, "dropped": dropped, "experience": exp, "leadership": lead, "layout": lay, "pages": pages,
            "resume": tailored, "keyword_before": before, "keyword_after": after,
            "swapped_in": [t for t in kept_titles if t not in own_first],
            "swapped_out": [t for t in own_first if t not in kept_titles],
            "added_keywords": [w for w in after["matched"] if w not in before["matched"]]}


def fit_reasons(a: dict, kw: dict, role: str = "", company: str = "") -> list:
    """Plain-language reasons this version of the resume fits the job (shown above the preview)."""
    job = f"{role or 'this role'}" + (f" at {company}" if company else "")
    out = []
    top = a["kept"][:3]
    if top:
        bits = [f"<b>{i['title']}</b>" + (f" ({', '.join(i['shared_skills'][:3])})" if i.get("shared_skills") else "") for i in top]
        out.append(f"Leads with the projects closest to {job}: " + "; ".join(bits) + ".")
    if a.get("swapped_in"):
        out.append("Swapped in for this job: " + ", ".join(f"<b>{t}</b>" for t in a["swapped_in"]) +
                   (". Swapped out: " + ", ".join(a["swapped_out"]) + " (less related)." if a.get("swapped_out") else "."))
    n_have, n_all = len(a["have"]), len(a["have"]) + len(a["missing"])
    out.append(f"Shows <b>{n_have} of {n_all}</b> skills the job asks for, using the job’s own words where you really have them.")
    if a.get("added_keywords"):
        out.append("Job keywords now on your resume that weren’t before: " + ", ".join(f"<mark class='add'>{w}</mark>" for w in a["added_keywords"]) + ".")
    out.append("Your experience, education and leadership are exactly as you wrote them. One page. Nothing invented.")
    return out


def reword(bullet: str, job_found: dict) -> tuple:
    """Use the JOB's spelling for skills the student really has (e.g. 'PowerBI' -> 'Power BI').
    Only spacing/case variants are changed, so the meaning and grammar never change."""
    changed = []
    for skill, job_word in job_found.items():
        m = _SKILL_RX[skill].search(bullet)
        same = re.sub(r"[\s-]", "", m.group(0)).lower() == re.sub(r"[\s-]", "", job_word).lower() if m else False
        if m and same and m.group(0) != job_word:
            bullet = bullet[:m.start()] + job_word + bullet[m.end():]
            changed.append((m.group(0), job_word))
    return bullet, changed


def _summary_text(profile: dict, job_found: dict, mine: set, exp: list, n_proj: int) -> str:
    """The student's own summary if they have one; otherwise two plain sentences built from their profile."""
    if profile.get("summary"):
        return profile["summary"]
    top = [k for k in job_found if k in mine and k not in NOT_SUMMARY][:4] if job_found else list(profile.get("headline_skills", []))[:4]
    tops = [display(t) for t in top] or ["data analysis"]
    school = profile.get("education", [{}])[0].get("school", "").split(",")[0] if profile.get("education") else ""
    deg = profile.get("degree_short") or "Graduate"
    s1 = f"{deg} student" + (f" at {school}" if school else "") + f" with hands-on experience in {_join(tops)}."
    roles = [f"{_article(i.get('title', ''))} {i.get('title', '')} at {i.get('org', '').split(' (')[0]}" for i in exp[:2] if i.get("title")]
    s2 = ""
    if roles:
        s2 = f" Worked as {_join(roles)}" + (f", and built {n_proj} data projects with measurable results." if n_proj else ".")
    return s1 + s2


def build_resume(profile, job_found, exp, projects, leadership, mine, lay) -> dict:
    """The student's own resume, kept as they wrote it: header, experience, leadership and education never change.
    For each job we only (1) choose and order the projects, (2) order skills inside each group, and (3) add
    skills they really have in the job's words. Bullets get spelling fixes only ("PowerBI" -> "Power BI")."""
    changes = []

    def pick(it, n=None):
        out = []
        for b in it.get("bullets", []):
            nb, ch = reword(b, job_found) if job_found else (b, [])
            changes.extend(ch)
            out.append(nb)
        return out if n is None else out[:n]

    def fix_tools(i):
        return {**i, "tools": reword(i.get("tools", ""), job_found)[0]} if job_found else dict(i)

    raw = profile.get("skill_groups") or ({"Skills": ", ".join(profile.get("skills", []))} if profile.get("skills") else {})
    groups = {}
    for name, line in raw.items():
        if re.search(r"core (skills )?for this role", name, re.I):
            continue
        items = split_skills(line)
        if job_found:
            items = sorted(items, key=lambda x: 0 if set(find_skills(x)) & set(job_found) else 1)
        groups[name] = ", ".join(items)
    if job_found and groups and lay.get("extra_kw", True):
        listed = " ".join(groups.values())
        extra = []
        for sk, word in job_found.items():
            if sk not in mine or sk in NOT_SUMMARY or sk in set(find_skills(listed)):
                continue
            same = re.sub(r"[^a-z]", "", word.lower()) == re.sub(r"[^a-z]", "", sk.lower())
            extra.append(word if same else display(sk))
        if extra:
            target = next((g for g in groups if re.search(r"analytic|business|method|tool|technical|skill", g, re.I)
                           and not re.search(r"language|certif", g, re.I)), None) or \
                     next((g for g in groups if not re.search(r"language|certif", g, re.I)), list(groups)[0])
            groups[target] = groups[target] + ", " + ", ".join(extra[:4])

    sections = {"experience": [(fix_tools(i), pick(i)) for i in exp],
                "projects": [(fix_tools(i), pick(i, lay["proj_bullets"])) for i in projects],
                "leadership": [(dict(i), list(i.get("bullets", []))) for i in leadership]}
    summary = _summary_text(profile, job_found, mine, exp, len(projects)) if lay["summary"] else ""
    header = {"name": profile.get("name", ""), "contact": list(profile.get("contact", [])),
              "headline": profile.get("headline_note", "")}
    education = [dict(e) for e in profile.get("education", [])]
    r = {"header": header, "summary": summary, "core": [], "groups": groups, "sections": sections, "education": education,
         "leadership_title": profile.get("leadership_title", "Leadership"), "changes": changes,
         "order": [k for k in profile.get("section_order", []) if k in SECTION_KEYS] or list(SECTION_KEYS),
         "titles": dict(profile.get("section_titles", {})), "leadership_lines": dict(profile.get("leadership_lines", {}))}
    return finish_resume(profile, r, mine)


SECTION_KEYS = ("summary", "experience", "projects", "skills", "education", "leadership")


def _title(r: dict, key: str, default: str) -> str:
    return (r.get("titles") or {}).get(key) or default


def section_order(r: dict) -> list:
    order = [k for k in r.get("order", []) if k in SECTION_KEYS]
    return order + [k for k in SECTION_KEYS if k not in order]


def resume_text(r: dict) -> str:
    edu = " ".join(f"{x.get('degree', '')} {x.get('details', '')}" for x in r.get("education", []))
    return " ".join([r.get("summary", ""), " ".join(r["groups"].values()), edu, " ".join(r.get("leadership_lines", {}).values())] +
                    [f"{i.get('title', '')} {i.get('tools', '')} " + " ".join(b) for sec in r["sections"].values() for i, b in sec])


def finish_resume(profile, r, mine=None):
    mine = mine if mine is not None else profile_skills(profile)
    r["text"] = resume_text(r)
    r["skills"] = list(r["groups"].values())
    r["honesty"] = honesty_check(profile, r["text"], mine)
    return r


def split_skills(line: str) -> list:
    """Split 'Tableau (dashboards, maps), SQL, Python' on commas that are not inside brackets."""
    out, depth, cur = [], 0, ""
    for ch in line:
        depth += ch in "(["
        depth -= ch in ")]"
        if ch in ",;" and depth == 0:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return [x for x in out if x]


def display(skill: str) -> str:
    """How a skill name reads inside a sentence: 'data visualization', 'Power BI', 'KPI & metrics design'."""
    if skill in PROPER:
        return skill
    if skill == "Data QA / testing":
        return "data validation"   # not "data quality", which would also read as Data cleaning
    if "/" in skill:
        skill = skill.replace(" / ", " and ")
    return " ".join(w if (w.isupper() and len(w) > 1) or w in PROPER else w.lower() for w in skill.split())


def keyword_score(resume_text: str, job_found: dict) -> dict:
    if not job_found:
        return {"score": 0, "matched": [], "missing": []}
    matched = [s for s, w in job_found.items() if re.search(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", resume_text, re.I)]
    missing = [w for s, w in job_found.items() if s not in matched]
    return {"score": round(100 * len(matched) / len(job_found)), "matched": [job_found[s] for s in matched], "missing": missing}


def honesty_check(profile, resume_text, mine) -> dict:
    invented = sorted(set(find_skills(resume_text)) - mine)
    return {"ok": not invented, "invented": invented}


# ---------------------------------------------------------------------------
# 6. Resume files: Word (.docx) and PDF, same standard US one-page layout
# ---------------------------------------------------------------------------
NAVY = (0x1F, 0x3A, 0x68)

# Four standard US resume looks. "word"/"pdf" are the font in Word and the same-width font we bundle for the PDF.
TEMPLATES = {
    "Original": {"about": "Your resume's own look: Calibri, navy headings with a line, centered name.",
                 "word": "Calibri", "pdf": "Carlito", "size": 10.5, "lead": 12.6, "name": 17, "name_align": "center",
                 "head_color": (0x1F, 0x3A, 0x68), "head_size": 11, "rule": (0x1F, 0x3A, 0x68), "name_color": (0x1F, 0x3A, 0x68)},
    "Harvard Classic": {"about": "The career-office classic: Times New Roman, all black, centered. Safest for finance and consulting.",
                        "word": "Times New Roman", "pdf": "LiberationSerif", "size": 10.5, "lead": 12.4, "name": 16,
                        "name_align": "center", "head_color": (0, 0, 0), "head_size": 10.5, "rule": (0, 0, 0), "name_color": (0, 0, 0)},
    "Modern": {"about": "Clean and current: Arial, name on the left, indigo headings, light lines. Good for tech and startups.",
               "word": "Arial", "pdf": "LiberationSans", "size": 9.8, "lead": 12.2, "name": 20, "name_align": "left",
               "head_color": (0x2F, 0x2A, 0x9E), "head_size": 10.5, "rule": (0xC9, 0xC5, 0xEA), "name_color": (0x2F, 0x2A, 0x9E)},
    "Compact": {"about": "Fits the most on one page: smaller Calibri, tight spacing, black headings.",
                "word": "Calibri", "pdf": "Carlito", "size": 10, "lead": 11.8, "name": 15, "name_align": "center",
                "head_color": (0, 0, 0), "head_size": 10.5, "rule": (0x55, 0x55, 0x55), "name_color": (0, 0, 0)},
}


def _hex(c):
    return "%02X%02X%02X" % c
TEXT_WIDTH_IN = 8.5 - 2 * 0.55


def _link_for(text: str) -> str:
    t = text.strip()
    if "@" in t and " " not in t:
        return "mailto:" + t
    if re.search(r"(linkedin\.com|github\.(io|com)|behance|\.dev\b|\.me\b|vercel|netlify|https?://|www\.)", t, re.I):
        return t if t.startswith("http") else "https://" + t
    return ""


def _hdr(profile, resume):
    h = resume.get("header") or {}
    return (h.get("name") or profile.get("name", ""), h.get("contact") or profile.get("contact", []),
            h.get("headline") if "headline" in h else profile.get("headline_note", ""))


def resume_docx(profile: dict, resume: dict, template: str = "Original") -> bytes:
    T = TEMPLATES.get(template, TEMPLATES["Original"])
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin, sec.bottom_margin = Inches(0.35), Inches(0.4)
    sec.left_margin = sec.right_margin = Inches(0.55)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = T["word"], Pt(T["size"])
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), T["word"])
    from docx.enum.text import WD_LINE_SPACING
    pf = normal.paragraph_format
    pf.space_before, pf.space_after = Pt(0), Pt(0)
    pf.line_spacing_rule, pf.line_spacing = WD_LINE_SPACING.EXACTLY, Pt(T["lead"])   # same as the PDF, so both fit one page
    lb = doc.styles["List Bullet"].paragraph_format
    lb.space_before, lb.space_after = Pt(0), Pt(0)
    lb.line_spacing_rule, lb.line_spacing = WD_LINE_SPACING.EXACTLY, Pt(T["lead"])
    lb.left_indent, lb.first_line_indent = Inches(0.22), Inches(-0.16)

    def hyperlink(p, text, url, bold=False, italic=False, size=None):
        part = p.part
        r_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
        h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), r_id)
        r = OxmlElement("w:r"); rPr = OxmlElement("w:rPr")
        for tag, on in (("w:b", bold), ("w:i", italic)):
            if on:
                rPr.append(OxmlElement(tag))
        c = OxmlElement("w:color"); c.set(qn("w:val"), "1F3A68"); rPr.append(c)
        u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rPr.append(u)
        if size:
            sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(int(size * 2))); rPr.append(sz)
        r.append(rPr)
        t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve"); r.append(t)
        h.append(r); p._p.append(h)

    def para(text="", bold=False, italic=False, size=None, align=None, color=None):
        p = doc.add_paragraph()
        if align is not None:
            p.alignment = align
        if size and size > T["size"]:
            p.paragraph_format.line_spacing = Pt(round(size * 1.24, 1))   # bigger text needs taller lines
        if text:
            r = p.add_run(text); r.bold, r.italic = bold, italic
            if size: r.font.size = Pt(size)
            if color: r.font.color.rgb = RGBColor(*color)
        return p

    def left_right(left_parts, right, space_before=0):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_WIDTH_IN), WD_TAB_ALIGNMENT.RIGHT)
        for part in left_parts:
            txt, b, i = part[:3]
            url = part[3] if len(part) > 3 else ""
            if url:
                hyperlink(p, txt, url, bold=b, italic=i)
            else:
                r = p.add_run(txt); r.bold, r.italic = b, i
        if right:
            p.add_run("\t" + right)
        return p

    def heading(title):
        p = para(title.upper(), bold=True, size=T["head_size"], color=T["head_color"])
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(1)
        pPr = p._p.get_or_add_pPr()
        bdr = OxmlElement("w:pBdr"); bot = OxmlElement("w:bottom")
        for k, v in {"w:val": "single", "w:sz": "6", "w:space": "1", "w:color": _hex(T["rule"])}.items():
            bot.set(qn(k), v)
        bdr.append(bot); pPr.append(bdr)

    name, contact, headline = _hdr(profile, resume)
    al = WD_ALIGN_PARAGRAPH.CENTER if T["name_align"] == "center" else WD_ALIGN_PARAGRAPH.LEFT
    para(name, bold=True, size=T["name"], align=al, color=T["name_color"])
    p = para(align=al)
    for n, c in enumerate(contact):
        if n:
            r = p.add_run("  |  "); r.font.size = Pt(10)
        url = _link_for(c)
        if url:
            hyperlink(p, c, url, size=10)
        else:
            r = p.add_run(c); r.font.size = Pt(10)
    if headline:
        para(headline, bold=True, size=10, align=al)
    def s_summary():
        if resume.get("summary"):
            heading(_title(resume, "summary", "Summary")); para(resume["summary"])

    def s_experience():
        if resume["sections"]["experience"]:
            heading(_title(resume, "experience", "Experience"))
            for n, (it, bl) in enumerate(resume["sections"]["experience"]):
                left_right([(it.get("org", ""), True, False)], it.get("location", ""), space_before=3 if n else 0)
                left_right([(it.get("title", ""), False, True)], it.get("dates", ""))
                for b in bl:
                    doc.add_paragraph(b, style="List Bullet")

    def s_projects():
        if resume["sections"]["projects"]:
            heading(_title(resume, "projects", "Projects"))
            for n, (it, bl) in enumerate(resume["sections"]["projects"]):
                parts = [(it.get("title", ""), True, False, it.get("url", ""))]
                if it.get("tools"):
                    parts += [("  |  ", False, False), (it["tools"], False, True)]
                if it.get("org") or it.get("location"):
                    left_right(parts, it.get("location", ""), space_before=2 if n else 0)
                    left_right([(it.get("org", ""), False, False)], it.get("dates", ""))
                else:
                    left_right(parts, it.get("dates", ""), space_before=2 if n else 0)
                for b in bl:
                    doc.add_paragraph(b, style="List Bullet")

    def s_skills():
        if resume["groups"]:
            heading(_title(resume, "skills", "Skills"))
            for k, v in resume["groups"].items():
                p = doc.add_paragraph(); r = p.add_run(f"{k}: "); r.bold = True
                p.add_run(v)

    def s_education():
        edu = resume.get("education", profile.get("education", []))
        if edu:
            heading(_title(resume, "education", "Education"))
            for n, ed in enumerate(edu):
                left_right([(ed.get("school", ""), True, False)], ed.get("location", ""), space_before=2 if n else 0)
                left_right([(ed.get("degree", ""), False, True)], ed.get("dates", ""))
                if ed.get("details"):
                    para(ed["details"])

    def s_leadership():
        if resume["sections"]["leadership"] or resume.get("leadership_lines"):
            heading(_title(resume, "leadership", resume.get("leadership_title") or profile.get("leadership_title", "Leadership")))
            for it, bl in resume["sections"]["leadership"]:
                left_right([(it.get("title", ""), True, False), (f", {it['org']}" if it.get("org") else "", False, False)],
                           it.get("dates", ""))
                for b in bl:
                    doc.add_paragraph(b, style="List Bullet")
            for k, v in resume.get("leadership_lines", {}).items():
                p = doc.add_paragraph(); r = p.add_run(f"{k}: "); r.bold = True
                p.add_run(v)

    draw = {"summary": s_summary, "experience": s_experience, "projects": s_projects, "skills": s_skills,
            "education": s_education, "leadership": s_leadership}
    for key in section_order(resume):
        draw[key]()
    buf = io.BytesIO(); doc.save(buf)
    return buf.getvalue()


_PDF_FONTS = False


def _pdf_fonts():
    """Carlito has exactly Calibri's letter widths, so the PDF breaks lines like the Word file does."""
    global _PDF_FONTS
    if _PDF_FONTS:
        return
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    d = Path(__file__).parent / "assets" / "fonts"
    for fam in ("Carlito", "LiberationSerif", "LiberationSans"):
        for style, f in [("", "Regular"), ("-Bold", "Bold"), ("-Italic", "Italic"), ("-BoldItalic", "BoldItalic")]:
            pdfmetrics.registerFont(TTFont(f"{fam}{style}", str(d / f"{fam}-{f}.ttf")))
        addMapping(fam, 0, 0, fam); addMapping(fam, 1, 0, f"{fam}-Bold")
        addMapping(fam, 0, 1, f"{fam}-Italic"); addMapping(fam, 1, 1, f"{fam}-BoldItalic")
    _PDF_FONTS = True


def _esc(t: str) -> str:
    return (t or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def resume_pdf(profile: dict, resume: dict, extra_bottom: float = 0.0, template: str = "Original") -> tuple:
    """Returns (pdf bytes, number of pages). extra_bottom adds a safety margin for the one-page check."""
    from reportlab.lib.colors import Color
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    _pdf_fonts()
    T = TEMPLATES.get(template, TEMPLATES["Original"])
    col = lambda c: Color(c[0] / 255, c[1] / 255, c[2] / 255)
    navy = col(T["rule"])
    F = T["pdf"]
    base = ParagraphStyle("b", fontName=F, fontSize=T["size"], leading=T["lead"])
    center = ParagraphStyle("c", parent=base, alignment=TA_CENTER if T["name_align"] == "center" else 0)
    bullet = ParagraphStyle("u", parent=base, leftIndent=0.22 * inch, bulletIndent=0.06 * inch)
    head = ParagraphStyle("h", parent=base, fontName=f"{F}-Bold", fontSize=T["head_size"], leading=T["head_size"] + 2,
                          textColor=col(T["head_color"]), spaceBefore=5)
    width = TEXT_WIDTH_IN * inch
    story = []

    def link(text, url, bold=False, italic=False):
        t = _esc(text)
        t = f"<b>{t}</b>" if bold else t
        t = f"<i>{t}</i>" if italic else t
        return f'<a href="{_esc(url)}" color="#1F3A68"><u>{t}</u></a>' if url else t

    def lr(left_html, right):
        t = Table([[Paragraph(left_html, base), Paragraph(_esc(right), ParagraphStyle("r", parent=base, alignment=2))]],
                  colWidths=[width * 0.74, width * 0.26])
        t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                               ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    def heading(title):
        story.append(Paragraph(_esc(title.upper()), head))
        story.append(HRFlowable(width="100%", thickness=0.75, color=navy, spaceBefore=1, spaceAfter=2))

    name, contact, headline = _hdr(profile, resume)
    story.append(Paragraph(f"<b>{_esc(name)}</b>", ParagraphStyle("n", parent=center, fontName=f"{F}-Bold", fontSize=T["name"],
                                                                  leading=round(T["name"] * 1.24, 1), textColor=col(T["name_color"]))))
    story.append(Paragraph("  |  ".join(link(c, _link_for(c)) for c in contact), ParagraphStyle("ct", parent=center, fontSize=10, leading=12.5)))
    if headline:
        story.append(Paragraph(f"<b>{_esc(headline)}</b>", ParagraphStyle("hl", parent=center, fontSize=10, leading=12.5)))
    def s_summary():
        if resume.get("summary"):
            heading(_title(resume, "summary", "Summary")); story.append(Paragraph(_esc(resume["summary"]), base))

    def s_experience():
        if resume["sections"]["experience"]:
            heading(_title(resume, "experience", "Experience"))
            for n, (it, bl) in enumerate(resume["sections"]["experience"]):
                if n:
                    story.append(Spacer(1, 3))
                story.append(lr(f"<b>{_esc(it.get('org', ''))}</b>", it.get("location", "")))
                story.append(lr(f"<i>{_esc(it.get('title', ''))}</i>", it.get("dates", "")))
                story.extend(Paragraph(_esc(b), bullet, bulletText="•") for b in bl)

    def s_projects():
        if resume["sections"]["projects"]:
            heading(_title(resume, "projects", "Projects"))
            for n, (it, bl) in enumerate(resume["sections"]["projects"]):
                if n:
                    story.append(Spacer(1, 2))
                left = link(it.get("title", ""), it.get("url", ""), bold=True) + (f"  |  <i>{_esc(it['tools'])}</i>" if it.get("tools") else "")
                if it.get("org") or it.get("location"):
                    story.append(lr(left, it.get("location", "")))
                    story.append(lr(_esc(it.get("org", "")), it.get("dates", "")))
                else:
                    story.append(lr(left, it.get("dates", "")))
                story.extend(Paragraph(_esc(b), bullet, bulletText="•") for b in bl)

    def s_skills():
        if resume["groups"]:
            heading(_title(resume, "skills", "Skills"))
            story.extend(Paragraph(f"<b>{_esc(k)}:</b> {_esc(v)}", base) for k, v in resume["groups"].items())

    def s_education():
        edu = resume.get("education", profile.get("education", []))
        if edu:
            heading(_title(resume, "education", "Education"))
            for n, ed in enumerate(edu):
                if n:
                    story.append(Spacer(1, 2))
                story.append(lr(f"<b>{_esc(ed.get('school', ''))}</b>", ed.get("location", "")))
                story.append(lr(f"<i>{_esc(ed.get('degree', ''))}</i>", ed.get("dates", "")))
                if ed.get("details"):
                    story.append(Paragraph(_esc(ed["details"]), base))

    def s_leadership():
        if resume["sections"]["leadership"] or resume.get("leadership_lines"):
            heading(_title(resume, "leadership", resume.get("leadership_title") or profile.get("leadership_title", "Leadership")))
            for it, bl in resume["sections"]["leadership"]:
                story.append(lr(f"<b>{_esc(it.get('title', ''))}</b>" + (f", {_esc(it['org'])}" if it.get("org") else ""), it.get("dates", "")))
                story.extend(Paragraph(_esc(b), bullet, bulletText="•") for b in bl)
            story.extend(Paragraph(f"<b>{_esc(k)}:</b> {_esc(v)}", base) for k, v in resume.get("leadership_lines", {}).items())

    draw = {"summary": s_summary, "experience": s_experience, "projects": s_projects, "skills": s_skills,
            "education": s_education, "leadership": s_leadership}
    for key in section_order(resume):
        draw[key]()
    buf = io.BytesIO()
    pages = []
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=0.55 * inch, rightMargin=0.55 * inch,
                            topMargin=0.35 * inch, bottomMargin=(0.4 + extra_bottom) * inch,
                            title=f"{name} Resume", author=name)
    doc.build(story, onFirstPage=lambda c, d: pages.append(1), onLaterPages=lambda c, d: pages.append(1))
    return buf.getvalue(), len(pages)


def letter_pdf(name: str, contact: list, letter: str) -> bytes:
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import letter as LETTER
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    _pdf_fonts()
    base = ParagraphStyle("b", fontName="Carlito", fontSize=11, leading=14.5, spaceAfter=9)
    story = [Paragraph(f"<b>{_esc(name)}</b>", ParagraphStyle("n", parent=base, fontName="Carlito-Bold", fontSize=16, leading=19,
                                                              alignment=TA_CENTER, spaceAfter=2)),
             Paragraph("  |  ".join(_esc(c) for c in contact), ParagraphStyle("c", parent=base, fontSize=10, alignment=TA_CENTER)),
             Spacer(1, 8), Paragraph(__import__("datetime").date.today().strftime("%B %d, %Y").replace(" 0", " "), base)]
    for para in letter.split("\n\n"):
        story.append(Paragraph(_esc(para).replace("\n", "<br/>"), base))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=LETTER, leftMargin=1 * inch, rightMargin=1 * inch, topMargin=0.8 * inch,
                      bottomMargin=0.8 * inch, title=f"{name} Cover Letter", author=name).build(story)
    return buf.getvalue()


def fit_template(profile: dict, resume: dict, template: str) -> tuple:
    """Same resume, other template: if it runs past one page, drop the last (least relevant) project until it fits.
    Experience, education and leadership are never touched. Returns (resume, projects removed)."""
    import copy
    r = copy.deepcopy(resume)
    removed = []
    while resume_pdf(profile, r, extra_bottom=0.04, template=template)[1] > 1 and r["sections"]["projects"]:
        removed.append(r["sections"]["projects"].pop()[0].get("title", ""))
    return finish_resume(profile, r), removed


# ---------------------------------------------------------------------------
# 7. Page counting: build the PDF (same font widths as Word's Calibri) with a small safety margin
# ---------------------------------------------------------------------------
_page_cache = {}


def page_count(profile: dict, resume: dict) -> int:
    key = hash(json.dumps([resume.get("header"), resume.get("summary"), resume["groups"], resume.get("education"),
                           [[i.get("title"), b] for s in resume["sections"].values() for i, b in s]], sort_keys=True, default=str))
    if key not in _page_cache:
        _page_cache[key] = resume_pdf(profile, resume, extra_bottom=0.04)[1]
    return _page_cache[key]


CHARS_PER_LINE, BULLET_CHARS, LINE_BUDGET = 112, 104, 60   # calibrated: 61 lines = 1 full page in LibreOffice


def estimate_lines(profile, resume) -> float:
    """Rough line count for a Letter page at 10.5pt Calibri (used only when LibreOffice is missing)."""
    wrap = lambda t, w: max(1, -(-len(t) // w))
    n = 3 + bool(profile.get("headline_note")) + 1.2 * (6 + bool(resume["summary"]))   # header + section headings
    n += wrap(resume["summary"], CHARS_PER_LINE) if resume["summary"] else 0
    for it, bl in resume["sections"]["experience"]:
        n += 2.2 + sum(wrap(b, BULLET_CHARS) for b in bl)
    for it, bl in resume["sections"]["projects"]:
        n += 1.15 + sum(wrap(b, BULLET_CHARS) for b in bl)
    n += wrap("Core for this role: " + ", ".join(resume["core"]), CHARS_PER_LINE) if resume["core"] else 0
    n += sum(wrap(f"{k}: {v}", CHARS_PER_LINE) for k, v in resume["groups"].items())
    n += sum(2.2 + (wrap(e["details"], CHARS_PER_LINE) if e.get("details") else 0) for e in profile.get("education", []))
    n += len(resume["sections"]["leadership"])
    return n


# ---------------------------------------------------------------------------
# 8. Import a profile from an existing resume (PDF or Word)
#    For students without a portfolio: their resume becomes the starting profile.
# ---------------------------------------------------------------------------
_MONTH = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?,?"
_D1 = rf"(({_MONTH}\.?\s+)?\d{{4}}|\d{{1,2}}/\d{{2,4}}|(Fall|Spring|Summer|Winter)\s+\d{{4}})"
DATE_RX = re.compile(rf"^({_D1}\s*([–—-]+|to)\s*({_D1}|Present|Current|Now|Ongoing)|{_D1}|Incoming|Expected\s+.*)$", re.I)
LOC_RX = re.compile(r"^[A-Z][A-Za-z .'-]+,\s*[A-Z][A-Za-z .]+$")
HEADINGS = {"experience": "experience", "work experience": "experience", "professional experience": "experience",
            "projects": "projects", "academic projects": "projects", "skills": "skills", "technical skills": "skills",
            "education": "education", "leadership": "leadership", "leadership & campus involvement": "leadership",
            "activities": "leadership", "leadership & activities": "leadership", "involvement": "leadership",
            "summary": "summary", "certifications": "skills"}


_DATE_TAIL = re.compile(rf"[\s,(|–—-]*\(?(?P<d>{_D1}\s*([–—-]+|to)\s*({_D1}|Present|Current|Now|Ongoing)|{_D1})\)?\s*$", re.I)
_ROLE_RX = re.compile(r"\b(analyst|associate|engineer|scientist|manager|consultant|specialist|intern|coordinator|developer|"
                      r"designer|lead|director|assistant|representative|strategist|administrator|officer|architect|researcher|"
                      r"accountant|planner|advisor|technician|fellow|president|founder|co-?founder|head|executive|"
                      r"trainee|apprentice|teaching assistant|ta|tutor|volunteer|captain|member|owner|partner|cashier)\b", re.I)


_ORG_WORDS = re.compile(r"\b(university|college|school|office|inc|llc|ltd|corp|corporation|company|group|bank|institute|"
                        r"partners|solutions|technologies|services|consulting|labs?|foundation|center|centre|department|team)\b", re.I)


def is_place(t: str) -> bool:
    """'Boston, MA', 'Lahore, Pakistan', 'Remote' -- but not 'Institutional Advancement Office, Brandeis University'."""
    t = t.strip()
    if re.match(r"^(remote|hybrid|on-?site)(\s*\(.*\))?$", t, re.I):
        return True
    if not LOC_RX.match(t) or _ORG_WORDS.search(t) or _ROLE_RX.search(t):
        return False
    a, _, b = t.partition(",")
    return len(a.split()) <= 3 and len(b.split()) <= 3


def _role_line(l: str) -> dict:
    """Split 'Data Analyst | Acme Corp | Boston, MA' or 'Acme Corp - Data Analyst' into its parts."""
    raw = [p.strip() for p in re.split(r"\s+[|—–]\s+|\s+-\s+|\s+@\s+|\s+at\s+", l) if p.strip()]
    out = {"org": "", "title": "", "location": ""}
    parts = []
    for p in raw:   # "Senior Consultant, Deloitte" -> title + company
        if "," in p and _ROLE_RX.search(p.split(",")[0]) and not _ROLE_RX.search(p.split(",", 1)[1]) and not is_place(p):
            parts += [x.strip() for x in p.split(",", 1)]
        else:
            parts.append(p)
    for p in parts:
        if not out["location"] and is_place(p):
            out["location"] = p
        elif not out["title"] and _ROLE_RX.search(p) and len(parts) > 1:
            out["title"] = p
        elif not out["org"]:
            out["org"] = p
        else:
            out["title"] = out["title"] or p
    return out


def heading_key(line: str) -> str:
    """Section headings vary a lot between resumes ("WORK EXPERIENCE", "ACADEMIC PROJECT", "ACTIVITIES/SKILLS").
    Match by keyword when the line looks like a heading: short, no right-hand text, ALL CAPS or Title Case."""
    t = line.strip(" :").lower()
    if t in HEADINGS:
        return HEADINGS[t]
    if len(t.split()) > 5 or not (line.strip(" :").isupper() or line.strip(" :").istitle()):
        return ""
    for key, words in (("experience", r"experience|employment|work history|internships?"), ("projects", r"projects?"),
                       ("education", r"education|academics?"),
                       ("leadership", r"leadership|activit|involvement|extracurricular|volunteer|campus"),
                       ("summary", r"summary|profile|objective|about me"), ("skills", r"skills?|certifications?|tools|awards|honou?rs")):
        if re.search(words, t):
            return key
    return ""


def resume_text_from_file(name: str, data: bytes) -> str:
    """Resume text, one visual line per line. Text that sits on the right edge (dates, locations) is kept apart from
    the left text with a TAB, so a date is never glued onto the wrong line."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        out = []
        for p in PdfReader(io.BytesIO(data)).pages:
            try:
                txt = p.extract_text(extraction_mode="layout") or ""
            except TypeError:                       # very old pypdf
                txt = p.extract_text() or ""
            for line in txt.splitlines():
                if not line.strip():
                    continue
                indent = len(line) - len(line.lstrip(" "))
                parts = re.split(r"\s{3,}", line.strip())
                left = parts[0] if len(parts) == 1 else "  ".join(parts[:-1])
                right = parts[-1] if len(parts) > 1 else ""
                if right and not (DATE_RX.match(right) or LOC_RX.match(right) or len(right) < 40):
                    left, right = line.strip(), ""
                out.append(("  " if indent > 1 else "") + left + (("\t" + right) if right else ""))
        return "\n".join(out)
    from docx import Document
    lines = []
    for par in Document(io.BytesIO(data)).paragraphs:
        txt = par.text.rstrip()
        if not txt.strip():
            continue
        bullet = "List" in par.style.name
        parts = [t.strip() for t in txt.split("\t") if t.strip()]
        left, right = (" ".join(parts[:-1]), parts[-1]) if len(parts) > 1 else (parts[0], "")
        lines.append(("• " if bullet else "") + left + (("\t" + right) if right else ""))
    return "\n".join(lines)


_BULLET = re.compile(r"^\s*([•●▪◦‣■□◆◇➢➤✓✔⁃∙·\-–*\x7f\uf0b7\uf0a7\uf076\uf0d8\uf0fc\ufffd]|o(?=\s{2,}))\s+")
_NOTE = re.compile(r"(more projects|see more|case studies|portfolio|github\.io|https?://)", re.I)


def parse_resume(text: str) -> dict:
    """Read a resume into a profile while remembering its template: section order, headings, project count."""
    rows = []
    for raw in text.splitlines():
        if not raw.strip() or raw.strip() == "|":
            continue
        cont = raw.startswith("  ")
        left, _, right = raw.strip().partition("\t")
        rows.append({"left": left.strip(), "right": right.strip(), "indent": cont})
    profile = {"name": rows[0]["left"] if rows else "", "contact": [], "education": [], "experience": [], "projects": [],
               "leadership": [], "skill_groups": {}, "skills": [], "section_order": []}
    section, cur = "header", None
    last_bullet = None
    for r in rows[1:]:
        l, right = r["left"], r["right"]
        key = heading_key(l) if not right else None
        if key:
            section, cur, last_bullet = key, None, None
            if key not in profile["section_order"]:
                profile["section_order"].append(key)
                profile.setdefault("section_titles", {})[key] = l.strip(" :").title().replace(" And ", " and ")
            if key == "leadership":
                profile["leadership_title"] = l.strip(": ").title().replace(" And ", " and ")
            continue
        is_bullet = bool(_BULLET.match(l))
        # a wrapped bullet: indented, no bullet mark, no right-hand text
        if not is_bullet and not right and last_bullet is not None and (r["indent"] or l[:1].islower() or l[:1] in "(&%–-0123456789"):
            last_bullet[0][last_bullet[1]] += " " + l
            continue
        if section == "header":
            profile["contact"] += [c.strip() for c in re.split(r"\s*\|\s*", l + (" | " + right if right else "")) if c.strip()]
            continue
        if is_bullet:
            text_ = _BULLET.sub("", l)
            if cur is None:
                if section in ("experience", "projects", "leadership"):
                    cur = {"title": "", "org": "", "bullets": []}; profile[section].append(cur)
                elif section == "summary":
                    profile["summary"] = (profile.get("summary", "") + " " + text_).strip()
                    continue
                else:
                    continue
            cur.setdefault("bullets", []).append(text_)
            last_bullet = (cur["bullets"], len(cur["bullets"]) - 1)
            continue
        last_bullet = None
        # a date written inside the line ("Acme — Analyst (Jan 2023 – Present)") moves to the right-hand side,
        # only on the header lines of jobs, projects, schools and roles (never inside "Label: ..." lines)
        if section in ("experience", "projects", "education", "leadership") and not re.match(r"^[A-Za-z /&]{3,30}:\s", l) \
                and not (cur and cur.get("_label")):
            m = _DATE_TAIL.search(l)
            if m and m.start() > 0 and (not right or not DATE_RX.match(right)):
                d = m.group("d").strip()
                l = l[:m.start()].rstrip(" ,|–—-(").strip()
                right = (right + " | " + d) if right else d
            elif m and m.start() == 0 and not right:          # a line that is only a date
                l, right = "", m.group("d").strip()
        is_date, is_loc = bool(right and DATE_RX.match(right)), bool(right and not DATE_RX.match(right))
        if right and " | " in right and not is_date:          # "Boston, MA | Jun 2023 – Present"
            loc_, _, d_ = right.rpartition(" | ")
            right, is_date, is_loc = d_, True, False
            l = (l + " | " + loc_) if loc_ else l
        if section == "experience":
            if not l:                                          # a line that was only a date
                if cur is not None:
                    cur["dates"] = right
                continue
            f = _role_line(l)
            if is_loc and not f["location"]:
                f["location"] = right
            starts_new = cur is None or cur.get("bullets") or (cur.get("org") and cur.get("title"))
            if cur is not None and not cur.get("bullets") and is_place(l) and not cur.get("location"):
                cur["location"] = l                            # a place on its own line
                if is_date:
                    cur["dates"] = right
                continue
            if cur is not None and cur.get("_raw") and not cur.get("bullets") and not cur.get("dates") \
                    and cur.get("location") and is_date:
                # "Company – Division <tab> City" then "Job Title, Team <tab> Dates": one job, two header lines.
                # Keep both lines exactly as the student wrote them.
                cur["org"], cur["title"], cur["dates"] = cur.pop("_raw"), l, right
                if f["location"] and not cur.get("location"):
                    cur["location"] = f["location"]
                continue
            if f["org"] and f["title"]:                        # both on one line
                cur = {"org": f["org"], "title": f["title"], "location": f["location"], "dates": right if is_date else "",
                       "bullets": [], "_raw": l.split(" | ")[0] if f["location"] else l}
                profile["experience"].append(cur)
            elif starts_new:
                cur = {"org": f["org"], "title": "", "location": f["location"], "dates": right if is_date else "", "bullets": [],
                       "_raw": l.split(" | ")[0] if f["location"] else l}
                profile["experience"].append(cur)
            elif is_place(l) and not cur.get("location") and not is_date:
                cur["location"] = l
            else:                                              # the second line of a two-line header
                if cur.get("org") and not cur.get("title"):
                    # whichever of the two lines reads like a job title is the title
                    if _ROLE_RX.search(cur["org"]) and not _ROLE_RX.search(f["org"]):
                        cur["title"], cur["org"] = cur["org"], f["org"]
                    else:
                        cur["title"] = f["org"]
                else:
                    cur["org"] = f["org"]
                if f["location"] and not cur.get("location"):
                    cur["location"] = f["location"]
                if is_date:
                    cur["dates"] = right
                elif is_loc and not cur.get("location"):
                    cur["location"] = right
        elif section == "projects":
            if _NOTE.search(l) and not is_date:
                m = re.search(r"([\w.-]+\.(github\.io|com|dev|me|io)[\w/.-]*)", l)
                if m and not profile.get("portfolio"):
                    profile["portfolio"] = m.group(1)
                continue                               # a note like "More projects at ...", not a project
            if cur is None or cur.get("bullets") or is_date and cur.get("dates"):
                title, _, tools = l.partition("|")
                cur = {"title": title.strip(), "tools": tools.strip(), "dates": right if is_date else "",
                       "location": right if is_loc else "", "bullets": []}
                profile["projects"].append(cur)
            elif cur.get("location") or (cur.get("dates") and not is_date):   # second line = organization / class
                cur["org"] = l
                if is_date:
                    cur["dates"] = right
            else:                                      # a long title that wrapped onto a second line
                cur["title"] = (cur["title"] + " " + l.partition("|")[0]).strip()
                if "|" in l:
                    cur["tools"] = l.partition("|")[2].strip()
                if is_date:
                    cur["dates"] = right
        elif section == "summary":
            profile["summary"] = (profile.get("summary", "") + " " + l).strip()
        elif section == "skills":
            if ":" in l and len(l.split(":")[0]) < 40:
                k, v = l.split(":", 1)
                if re.search(r"core (skills )?for this role", k, re.I):
                    cur = None
                    continue
                cur = {"_group": k.strip()}
                profile["skill_groups"][k.strip()] = v.strip()
            elif cur and cur.get("_group"):
                profile["skill_groups"][cur["_group"]] = (profile["skill_groups"][cur["_group"]] + " " + l).strip()
        elif section == "education":
            eds = profile["education"]
            if is_loc or not eds or (eds[-1].get("degree") and not is_date and not re.match(r"(relevant )?coursework|honors|gpa|thesis|activities", l, re.I)):
                eds.append({"school": l, "degree": "", "dates": right if is_date else "", "location": right if is_loc else "", "details": ""})
            elif re.match(r"(relevant )?coursework|honors|gpa|thesis|activities", l, re.I):
                eds[-1]["details"] = (eds[-1].get("details", "") + " " + l).strip()
            elif not eds[-1].get("degree"):
                eds[-1]["degree"] = l
                if is_date:
                    eds[-1]["dates"] = right
            else:
                eds[-1]["details"] = (eds[-1].get("details", "") + " " + l).strip()
        elif section == "leadership" and (re.match(r"^[A-Za-z /&]{3,30}:\s", l) or (cur and cur.get("_label"))):
            m = re.match(r"^([A-Za-z /&]{3,30}):\s*(.*)$", l)
            if m:
                label, rest = m.group(1).strip(), m.group(2).strip()
                cur = {"_label": label, "_text": rest}
            else:                                       # wrapped continuation of the previous "Label:" line
                cur["_text"] = (cur["_text"] + " " + l).strip()
            profile.setdefault("leadership_lines", {})[cur["_label"]] = cur["_text"]   # kept exactly as written
        elif section == "leadership":
            title, _, org = (l.rpartition(",") if l.count(",") > 1 else l.partition(","))
            cur = {"title": title.strip(), "org": org.strip(), "dates": right, "bullets": []}
            profile["leadership"].append(cur)
    for e in profile["experience"]:
        e.pop("_raw", None)
    profile["skills"] = [s for v in profile["skill_groups"].values() for s in split_skills(v)]
    profile["resume_project_count"] = len(profile["projects"])
    deg = profile["education"][0].get("degree", "") if profile["education"] else ""
    deg_clean = re.sub(r"^(candidate for( the)?|pursuing( a| an)?|expected:?)\s+", "", deg, flags=re.I)
    deg_clean = re.split(r"\s+[-–|]\s+|,|;", deg_clean)[0]
    short = re.sub(r"^master of science in ", "MS ", deg_clean, flags=re.I)
    short = re.sub(r"^bachelor of (science|arts) in ", lambda m: "BS " if m.group(1).lower() == "science" else "BA ", short, flags=re.I)
    profile["degree_short"] = re.sub(r"\s*\(.*?\)", "", short).strip() or "Graduate"
    return profile


def guided_bullet(action: str, tools: str, result: str) -> str:
    """Turn three plain answers into one resume bullet: Action + how + result."""
    action = action.strip().rstrip(".")
    if action:
        action = action[0].upper() + action[1:]
    out = action
    if tools.strip():
        out += f" using {tools.strip().rstrip('.')}"
    if result.strip():
        out += f", {result.strip().rstrip('.')}"
    return out


# ---------------------------------------------------------------------------
# 9. Cover letter: honest, built from the same picks as the resume
# ---------------------------------------------------------------------------
_NOT_TITLE = re.compile(r"^(about( the)? (job|role|us|company)|description|job description|overview|summary|responsibilities|"
                        r"what you('ll| will) do|requirements|qualifications|apply|save|easy apply|show more|see more|"
                        r"promoted|reposted|actively recruiting|full-time|part-time|on-site|hybrid|remote)\b", re.I)
_ROLE_WORDS = re.compile(r"\b(analyst|associate|engineer|scientist|manager|consultant|specialist|intern|coordinator|developer|"
                         r"designer|lead|director|assistant|representative|strategist|administrator|officer|architect|"
                         r"researcher|accountant|planner|advisor|technician|fellow)\b", re.I)


def _looks_like_company(t: str) -> bool:
    t = t.strip()
    return bool(t) and len(t) <= 60 and len(t.split()) <= 7 and not t.endswith(".") and not _NOT_TITLE.match(t) \
        and not _ROLE_WORDS.search(t) and not re.search(r"\b(we|our|you|your|is|are|will)\b", t, re.I) \
        and not re.search(r",\s*[A-Z]{2}\b|\b(remote|hybrid|on-site|onsite|united states|ago)\b|\d", t, re.I)


_NAME = r"((?:[A-Z][A-Za-z0-9&.'’\-]*)(?:\s(?:[A-Z][A-Za-z0-9&.'’\-]*|of|&|and)){0,3})"
_NOT_COMPANY = re.compile(
    r"^(we|you|our|this|the|that|these|in|at|as|if|for|with|equal|united states|job|role|team|company|applicants?|"
    r"benefits?|responsibilities|qualifications|requirements|about|join|why|life|location|salary|pay|overview|summary|"
    r"description|apply|employer|internship|intern|monday|tuesday|wednesday|thursday|friday|january|february|march|april|"
    r"may|june|july|august|september|october|november|december|linkedin|handshake|indeed|glassdoor|workday|greenhouse|"
    r"lever|eoe|usa|us|u\.s\.|america|boston|new york|massachusetts|california|remote|hybrid|python|sql|excel|tableau|"
    r"power bi|r|ai|ml|bachelor|master|phd|gpa|h-1b|opt|cpt|stem)$", re.I)


def _company_by_evidence(job: str) -> tuple:
    """Find the employer by how postings talk about themselves ("At Acme,", "Join Acme", "Acme is an equal
    opportunity employer", "Acme's mission") and how often the name repeats. Returns (name, score)."""
    from collections import Counter
    hits = Counter()
    pats = [r"\b(?:At|Join|Why|Life at|About|Working at|work at|careers at)\s+" + _NAME + r"(?=[,.!?:\s])",
            _NAME + r"\s+(?:is|are)\s+(?:a|an|the|one of|proud|committed|an equal|seeking|hiring|looking|dedicated|headquartered)\b",
            _NAME + r"['’]s\s+(?:mission|culture|team|clients|people|values|benefits|approach|commitment|total)\b",
            _NAME + r"\s+(?:offers|provides|values|believes|helps|serves|delivers|partners)\b"]
    for pat in pats:
        for m in re.finditer(pat, job):
            name = re.sub(r"\s+(of|&|and)$", "", m.group(1).strip(" .,'’")).strip()
            if name and not _NOT_COMPANY.match(name) and not _ROLE_WORDS.search(name) and len(name) > 1 \
                    and not re.match(r"^(The|Our|We|You|This|In|At|As|If)\b", name):
                hits[name] += 3
    best, score = "", 0
    for name, h in hits.items():
        sc = h + len(re.findall(r"\b" + re.escape(name) + r"\b", job))
        if sc > score:
            best, score = name, sc
    # prefer the shortest form that is used most ("Wellington" over "Wellington Management" if both appear a lot)
    return best, score


def guess_role_company(job: str) -> tuple:
    """Best guess of (job title, company) from a pasted posting. Returns "" for anything we're not sure about,
    so the app asks the student instead of guessing wrong."""
    lines = [l.strip(" \t•-") for l in job.splitlines() if l.strip(" \t•-")]
    role, company = "", ""
    m = re.search(r"^\s*(?:job title|position|title|role)\s*[:\-·•|]\s*(.+)$", job, re.I | re.M)
    if m:
        role = m.group(1).strip()
    m = re.search(r"^\s*(?:company|employer|organization|company name)\s*[:\-·•|]\s*(.+)$", job, re.I | re.M)
    if m and _looks_like_company(m.group(1).split(" · ")[0]):
        company = m.group(1).split(" · ")[0].strip()
    head = lines[:6]
    if not role:
        for i, l in enumerate(head):
            pieces = [x.strip() for x in re.split(r"\s+[-–|@]\s+|\s+at\s+", l)]
            pieces = [x for x in pieces if not re.search(r"\b(job (listing|posting|ad)|fictional|sample|now hiring)\b", x, re.I)] or pieces
            cand = next((x for x in pieces if _ROLE_WORDS.search(x)), pieces[0])
            if len(cand.split()) <= 9 and not _NOT_TITLE.match(cand) and _ROLE_WORDS.search(cand) and not cand.endswith(".") \
                    and not re.search(r"\b(we|we're|you|our|hiring)\b", cand, re.I):
                role = cand
                if not company and i > 0 and _looks_like_company(lines[i - 1]):
                    company = lines[i - 1]
                if not company and i + 1 < len(lines):
                    nxt = re.split(r"\s+\(|\s+[-–·|•]\s+|\s+·\s*", lines[i + 1])[0].strip()
                    if _looks_like_company(nxt):
                        company = nxt
                if not company:
                    parts = re.split(r"\s+[-–|@]\s+|\s+at\s+", l)
                    if len(parts) > 1 and _looks_like_company(parts[1]):
                        company = parts[1].strip()
                break
    if not company:   # LinkedIn pastes: "About the company" followed by the name on the next line
        m = re.search(r"about the company\s*\n+\s*([^\n]{2,60})", job, re.I)
        if m and _looks_like_company(m.group(1)):
            company = m.group(1).strip()
    if not company:   # "Green Group Consulting · Boston, MA (Hybrid)" anywhere near the top
        for l in lines[:15]:
            parts = re.split(r"\s+[·•|]\s+", l)
            if len(parts) > 1 and re.search(r",\s*[A-Z]{2}\b|remote|hybrid|on-site|united states", parts[1], re.I) \
                    and _looks_like_company(parts[0]) and not re.fullmatch(
                        r"(location|locations?|work location|employment|job type|type|schedule|start date|salary|pay|"
                        r"company|workplace|office|where)", parts[0].strip(), re.I):
                company = parts[0].strip()
                break
    if not company:   # "Green Group Consulting is hiring" / "At Acme, we"
        m = re.search(r"((?:[A-Z][A-Za-z0-9&.'\-]+\s){1,4})is (?:hiring|looking|seeking)", job)
        if m and _looks_like_company(m.group(1)):
            company = m.group(1).strip()
    if not company:   # a company email in the posting: careers@greengroup.com -> Greengroup
        m = re.search(r"[\w.+-]+@([a-z0-9-]+)\.(?:com|co|io|org|net|ai)\b", job, re.I)
        if m and m.group(1).lower() not in {"gmail", "yahoo", "outlook", "hotmail", "icloud", "proton", "aol", "example"}:
            company = m.group(1).replace("-", " ").title()
    if not company:
        m = re.search(r"\babout\s+([A-Z][A-Za-z0-9&.'\- ]{1,40}?)\s*(?:\n|:)", job)
        if m and _looks_like_company(m.group(1)) and m.group(1).lower() not in {"the job", "the role", "us", "you", "the team"}:
            company = m.group(1).strip()
    if not company:
        m = re.search(r"\b(?:at|join)\s+((?:[A-Z][A-Za-z0-9&.'\-]+\s?){1,4})(?:,|\.|\s+(?:is|we|as|in|and|our)\b)", job)
        if m and _looks_like_company(m.group(1)) and not _ROLE_WORDS.search(m.group(1)):
            company = m.group(1).strip()
    if not role:      # "We are hiring a Junior Data Analyst to ..." / "looking for a Business Analyst who ..."
        m = re.search(r"\b(?:hiring|looking for|seeking|searching for)\s+(?:an?|our next|a talented|a motivated)\s+"
                      r"((?:[A-Z][\w&/.\-]*\s?){1,6})(?=\s+(?:to|who|with|that|for|in|on|at|,)\b|[,.])", job)
        if m and _ROLE_WORDS.search(m.group(1)):
            role = m.group(1).strip()
    ev, score = _company_by_evidence(job)
    if ev and score >= 5:
        forms = {x.strip() for x in re.findall(r"\b" + re.escape(ev) + r"(?:[ ](?:[A-Z][a-z]+|&)){1,2}\b", job)}
        forms |= {" ".join(f.split()[:-1]) for f in forms if len(f.split()) > len(ev.split()) + 1}
        longer = [k for k in forms if len(re.findall(r"\b" + re.escape(k) + r"\b", job)) >= 2
                  and not _ROLE_WORDS.search(k) and not _NOT_COMPANY.match(k.split()[-1])]
        if longer:
            ev = max(longer, key=len)
        if not company:
            company = ev
        elif len(re.findall(r"\b" + re.escape(company) + r"\b", job)) <= 1 and ev.lower() not in company.lower():
            company = ev            # e.g. Handshake's industry line ("Investment Management") read as the company
    return role, company


def _as_clause(bullet: str) -> str:
    b = bullet.strip().rstrip(".")
    def _semi(m):
        nxt = m.group(1)
        verb = nxt.endswith("ed") or nxt in {"built", "ran", "led", "made", "wrote", "drew", "set", "won", "taught", "met"}
        return f", and {nxt}" if verb else f". {nxt[0].upper() + nxt[1:]}"
    b = re.sub(r";\s+([a-z][a-z-]*)", _semi, b)
    return b[0].lower() + b[1:] if b and not b[:2].isupper() else b


def _article(word: str) -> str:
    w = word.strip()
    if not w:
        return "a"
    if w[:2].isupper():                                    # acronyms: an MS, an MBA, a BBA
        return "an" if w[0] in "AEFHILMNORSX" else "a"
    return "an" if w[0].lower() in "aeiou" else "a"


def _join(items):
    items = list(items)
    return ", ".join(items[:-1]) + (" and " + items[-1] if len(items) > 1 else (items[0] if items else ""))


def _posting_hook(job: str) -> str:
    """A short phrase from the posting about the team or mission, quoted in the letter to show it was read."""
    for sent in re.split(r"(?<=[.!?])\s+|\n+", job):
        t = sent.strip(" -•\t")
        words = t.split()
        if 8 <= len(words) <= 40 and re.search(r"\b(team|we|our|mission|help|build)\b", t, re.I) \
                and not re.search(r"\b(you will|you'll|must|required|requirements?|qualifications?|years|degree|apply|salary|"
                                  r"benefits|equal opportunity|e-verify|visa|sponsor)\b", t, re.I):
            t = re.sub(r"^((about )?(us|the (job|role|team|opportunity))\s*[:\-]\s*|join (the|our)\s+)", "", t, flags=re.I).rstrip(".")
            if len(t.split()) > 22:
                t = " ".join(t.split()[:22]).rsplit(",", 1)[0]
            return t[0].lower() + t[1:] if t[:2] != t[:2].upper() else t
    return ""


def _portfolio(profile: dict) -> str:
    if profile.get("portfolio"):
        return profile["portfolio"]
    return next((c for c in profile.get("contact", []) if re.search(r"github\.io|portfolio|\.dev\b|\.me\b|vercel|netlify", c, re.I)), "")


def cover_letter(profile: dict, job: str, a: dict, role: str = "", company: str = "") -> str:
    """A full, specific, honest letter (about 300-380 words) built only from the student's own profile."""
    g_role, g_company = guess_role_company(job)
    role, company = role or g_role, company or g_company or "your team"
    have = [display(s) for s in a["job_skills"] if s in a["have"] and s not in NOT_SUMMARY]
    school = profile.get("education", [{}])[0].get("school", "").split(",")[0] if profile.get("education") else ""
    deg = profile.get("degree_short", "graduate")
    paras = []

    # 1. why this role
    p1 = (f"I'm excited to apply for {'the ' + role if role else 'this'} position at {company}. I'm {_article(deg)} {deg} student"
          + (f" at {school}" if school else "") + ", and the role's focus on "
          + (_join(have[:3]) if have else "turning data into decisions") + " is exactly the kind of work I want to do next.")
    hook = _posting_hook(job)
    if hook:
        p1 += f" What drew me in was this line from your posting: “{hook}.” That is the kind of problem I enjoy working on."
    paras.append(p1)

    # 2. experience: the most relevant role in depth, the next one briefly
    exp = sorted(a["resume"]["sections"]["experience"], key=lambda e: -e[0].get("score", 0))
    exp = [(it, bl) for it, bl in exp if bl]
    if exp:
        it, bl = exp[0]
        p2 = (f"As {_article(it.get('title', ''))} {it.get('title', '')} at {it.get('org', '').split(' (')[0]}, "
              f"I {_as_clause(bl[0])}." + (f" I also {_as_clause(bl[1])}." if len(bl) > 1 else ""))
        if len(exp) > 1:
            it2, bl2 = exp[1]
            p2 += f" And as {_article(it2.get('title', ''))} {it2.get('title', '')} at {it2.get('org', '').split(' (')[0]}, I {_as_clause(bl2[0])}."
        paras.append(p2)

    # 3. projects that mirror the job
    projs = [(it, bl) for it, bl in a["resume"]["sections"]["projects"][:2] if bl]
    if projs:
        sents = []
        for i, (it, bl) in enumerate(projs):
            tools = f", using {_join(split_skills(it['tools']))}," if it.get("tools") else ""
            lead = "I've also taken on projects that look a lot like this role. In my" if i == 0 else "In my"
            sents.append(f"{lead} {it['title']} project{tools} I {_as_clause(bl[0])}.")
        paras.append(" ".join(sents))

    # 4. what I bring, and what I'm still building (honestly)
    p4 = ""
    if have:
        p4 = f"For {company}, that means I can contribute from day one in {_join(have[:5])}."
    gap = [display(g) for g in a["missing"][:2]]
    if gap:
        p4 += (f" I'm also building my skills in {_join(gap)}, which I know {'matters' if len(gap) == 1 else 'matter'} for this role, "
               "and I'm working on them actively.")
    pf = _portfolio(profile)
    if pf:
        p4 += f" You can see more of my work at {pf}."
    if p4:
        paras.append(p4.strip())

    # 5. close
    note = profile.get("headline_note", "")
    close = f"I'd welcome the chance to talk about how I can support your team at {company}."
    if note and "opt" in note.lower():
        close += " I'm eligible to work on OPT and STEM OPT."
    paras.append(close + " Thank you for your time and consideration.")
    return "Dear Hiring Manager,\n\n" + "\n\n".join(paras) + f"\n\nSincerely,\n{profile.get('name', '')}"


def cover_letter_docx(profile: dict, letter: str) -> bytes:
    from datetime import date
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    doc = Document()
    s = doc.sections[0]
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.top_margin = s.bottom_margin = Inches(0.9)
    s.left_margin = s.right_margin = Inches(1.0)
    st = doc.styles["Normal"]; st.font.name, st.font.size = "Calibri", Pt(11)
    st.paragraph_format.space_after = Pt(8)
    p = doc.add_paragraph(); r = p.add_run(profile["name"]); r.bold = True; r.font.size = Pt(15); r.font.color.rgb = RGBColor(*NAVY)
    p.paragraph_format.space_after = Pt(0)
    doc.add_paragraph("  |  ".join(profile.get("contact", [])))
    doc.add_paragraph(date.today().strftime("%B %d, %Y").replace(" 0", " "))
    for block in letter.split("\n\n"):
        para = doc.add_paragraph()
        lines = block.split("\n")
        for i, line in enumerate(lines):
            para.add_run(line)
            if i < len(lines) - 1:
                para.add_run().add_break()
    buf = io.BytesIO(); doc.save(buf)
    return buf.getvalue()


def refresh(profile: dict, resume: dict, job_found: dict) -> dict:
    """Re-check a resume after the student edits it: text, honesty, keywords, pages."""
    resume = finish_resume(profile, resume)
    return {"resume": resume, "keywords": keyword_score(resume["text"], job_found), "pages": page_count(profile, resume)}


def letter_honesty(profile: dict, letter: str) -> list:
    """Skills the letter CLAIMS that aren't in the profile. Sentences that name skills you're
    still building ("I'm also building my skills in X") are honest, so they are skipped."""
    letter = re.sub(r"\S+\.(io|com|dev|me|app|org|net)\S*", " ", letter)        # links aren't skill claims
    claims = " ".join(s for s in re.split(r"(?<=[.!?])\s+", letter) if "building my skills" not in s.lower() and "apply for the" not in s.lower()
                      and "applying for the" not in s.lower() and "your posting" not in s.lower())
    return sorted(set(find_skills(claims)) - profile_skills(profile))


# ---------------------------------------------------------------------------
# 10. Read a job posting from a link
#     Works for most company career pages and job boards that show the job without logging in
#     (Greenhouse, Lever, Workday, company sites). LinkedIn and Indeed often block automatic reading.
# ---------------------------------------------------------------------------
# ---- portfolio import: read the student's OWN site (and public GitHub repos) for projects -------------------
_UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}


def _get_html(url: str) -> str:
    import requests
    r = requests.get(url, timeout=(5, 12), headers=_UA)
    if r.status_code != 200:
        raise ValueError(f"{url} answered with error {r.status_code}")
    if "charset" not in r.headers.get("content-type", "").lower():
        return r.content.decode("utf-8", errors="replace")    # most sites are UTF-8 even when the server doesn't say so
    return r.text


def _github_user(url: str) -> str:
    m = re.search(r"(?:https?://)?([\w-]+)\.github\.io", url, re.I) or re.search(r"github\.com/([\w-]+)/?$", url.strip(), re.I)
    return m.group(1) if m else ""


def _sentences(text: str) -> list:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", re.sub(r"\s+", " ", text or "")) if len(x.strip()) > 25]


def _project_from_page(html: str, url: str) -> dict:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    og = soup.find("meta", property="og:title")
    title = (soup.h1.get_text(" ", strip=True) if soup.h1 else "") or (og.get("content", "") if og else "") or \
            (soup.title.get_text(strip=True) if soup.title else "")
    title = re.split(r"\s+[|–—]\s+", title)[0].strip()
    desc = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", property="og:description")
    lead = desc.get("content", "").strip() if desc else ""
    if not lead:
        p = soup.select_one("p.lead") or soup.find("p")
        lead = p.get_text(" ", strip=True) if p else ""
    tag = soup.select_one(".eyebrow, .tags, .tech, .stack, .meta, .kicker")
    parts = [x.strip() for x in re.split(r"\s*[·•|,/]\s*", tag.get_text(" ", strip=True))] if tag else []
    tools = [x for x in parts if find_skills(x) or re.search(r"\b(SQL|SQLite|Python|R|Java|Flask|Tableau|Power BI|Excel|"
                                                              r"pandas|Spark|AWS|GCP|Azure|dbt|Looker|OpenAI|PyTorch)\b", x)]
    if not tools:
        page_text = soup.get_text(" ", strip=True)
        tools = [display(k) for k in find_skills(page_text)][:4]
    bullets = [lead] if lead else []
    for h in soup.find_all(["h2", "h3"]):
        if len(bullets) >= 3:
            break
        if re.search(r"built|did|result|impact|finding|outcome|what i|approach|solution", h.get_text(" ", strip=True), re.I):
            nxt = h.find_next(["p", "li"])
            sent = _sentences(nxt.get_text(" ", strip=True) if nxt else "")
            if sent and sent[0] not in bullets and len(sent[0]) <= 260:
                bullets.append(sent[0])
    return {"title": title, "tools": ", ".join(dict.fromkeys(tools)), "dates": "", "bullets": bullets, "url": url,
            "source": "portfolio"}


def portfolio_projects(url: str, fetch=None, github_api=None) -> list:
    """Projects from the student's own portfolio: every project page the site links to (including links built by
    JavaScript), plus public GitHub repos with a description. Only the student's own words are used."""
    from urllib.parse import urljoin, urlparse
    fetch = fetch or _get_html
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if not url.endswith("/") and not re.search(r"\.\w{2,5}$", urlparse(url).path):
        url += "/"
    host = urlparse(url).netloc.lower()
    out, seen = [], set()
    if "github.com" not in host:
        try:
            html = fetch(url)
        except Exception:
            if not url.startswith("https://"):
                raise
            url = "http://" + url[len("https://"):]          # a few personal sites only answer on plain http
            html = fetch(url)
        found = []
        for m in re.finditer(r"""(?:href=|["'`(])\s*["']?((?:https?://[^"'`\s)<>]+)|(?:\.{0,2}/)?[\w./-]*(?:project|case|work|portfolio)s?[\w./-]*\.html?)""",
                             html, re.I):
            link = urljoin(url, m.group(1))
            pu = urlparse(link)
            if pu.netloc.lower() != host or not re.search(r"project|case|work|portfolio", pu.path, re.I) \
                    or not re.search(r"\.html?$|/$", pu.path) or link.rstrip("/") == url.rstrip("/"):
                continue
            if link not in found:
                found.append(link)
        for link in found[:15]:
            try:
                pr = _project_from_page(fetch(link), link)
            except Exception:
                continue
            if pr["title"] and pr["title"].lower() not in seen:
                seen.add(pr["title"].lower()); out.append(pr)
    user = _github_user(url)
    if user:
        try:
            if github_api is None:
                import requests
                r = requests.get(f"https://api.github.com/users/{user}/repos?per_page=100&sort=updated", timeout=(5, 12), headers=_UA)
                repos = r.json() if r.status_code == 200 else []
            else:
                repos = github_api(user)
        except Exception:
            repos = []
        for rp in repos if isinstance(repos, list) else []:
            name = rp.get("name", "")
            if rp.get("fork") or not rp.get("description") or name.lower().endswith(".github.io") or name.lower() == user.lower():
                continue
            title = re.sub(r"[-_]+", " ", name).strip()
            title = title[:1].upper() + title[1:]
            if title.lower() in seen:
                continue
            seen.add(title.lower())
            tools = [rp["language"]] if rp.get("language") else []
            tools += [t.replace("-", " ").title() for t in rp.get("topics", [])[:3]]
            out.append({"title": title, "tools": ", ".join(tools), "dates": "", "bullets": [rp["description"].strip()],
                        "url": rp.get("html_url", ""), "source": "github"})
    return out


def new_projects(profile: dict, found: list) -> list:
    """Drop projects the profile already has (same link, a similar title, or the same story in different words)."""
    import difflib
    def words(t):
        return {w for w in re.findall(r"[a-z0-9]{4,}", t.lower())} - {"with", "using", "from", "data", "analysis", "project"}
    def nums(t):
        return {n.replace(",", "") for n in re.findall(r"\b\d{1,3}(?:,\d{3})+\b|\b\d{4,}\b", t)} - {str(y) for y in range(1990, 2040)}
    have = profile.get("projects", [])
    orgs = [w for e in profile.get("experience", []) for w in re.findall(r"[A-Z][A-Za-z]{3,}", e.get("org", ""))[:1]
            if w.lower() not in {"family", "business", "brandeis", "university", "school", "college"}]
    keep = []
    for f in found:
        ftxt = f["title"] + " " + " ".join(f["bullets"])
        fw = words(ftxt)
        lead = f["title"] + " " + (f["bullets"][0] if f["bullets"] else "")
        dup = any(re.search(rf"\b{re.escape(o)}\b", lead) for o in orgs)   # a write-up of a job already in Experience
        for h in ([] if dup else have):
            if f.get("url") and f["url"] == h.get("url"):
                dup = True
            elif difflib.SequenceMatcher(None, f["title"].lower(), h.get("title", "").lower()).ratio() >= 0.7:
                dup = True
            else:
                htxt = h.get("title", "") + " " + " ".join(h.get("bullets", []))
                hw = words(htxt)
                common = fw & hw
                if fw and hw and (len(common) / min(len(fw), len(hw)) >= 0.35 or (len(common) >= 4 and len(common) / min(len(fw), len(hw)) >= 0.28)):
                    dup = True
                elif nums(ftxt) & nums(htxt):          # the same distinctive figures (1,590 tests; 418,947 records)
                    dup = True
            if dup:
                break
        if not dup:
            keep.append(f)
    return keep


def fetch_job_text(url: str) -> str:
    import json as _json
    import requests
    from bs4 import BeautifulSoup

    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    resp = requests.get(url, timeout=(5, 12), headers={
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9"})
    if resp.status_code != 200:
        raise ValueError(f"The site answered with error {resp.status_code}.")
    soup = BeautifulSoup(resp.text, "html.parser")

    # 1) Most job sites include a structured "JobPosting" block for Google. Use it when it's there.
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = _json.loads(tag.string or "")
        except Exception:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for it in items:
            if isinstance(it, dict) and it.get("@type") == "JobPosting":
                org = it.get("hiringOrganization") or {}
                org = org.get("name", "") if isinstance(org, dict) else str(org)
                loc = it.get("jobLocation") or {}
                if isinstance(loc, list):
                    loc = loc[0] if loc else {}
                addr = loc.get("address", {}) if isinstance(loc, dict) else {}
                place = ", ".join(x for x in [addr.get("addressLocality", ""), addr.get("addressRegion", "")] if x) if isinstance(addr, dict) else ""
                dsoup = BeautifulSoup(it.get("description", ""), "html.parser")
                for li in dsoup.find_all("li"):
                    li.insert_before("\n- ")
                for br in dsoup.find_all(["br", "p", "div", "h1", "h2", "h3", "h4", "ul", "ol"]):
                    br.insert_after("\n")
                desc = re.sub(r"[ \t]+", " ", dsoup.get_text(" "))
                desc = "\n".join(l.strip() for l in desc.splitlines())
                text = f"{it.get('title', '')}\n{org}{' - ' + place if place else ''}\n\n{desc}"
                return re.sub(r"\n{3,}", "\n\n", text).strip()

    # 2) Otherwise take the readable text of the page.
    for t in soup(["script", "style", "noscript", "nav", "footer", "header", "svg", "form"]):
        t.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    lines = [l.strip() for l in main.get_text("\n").splitlines() if l.strip()]
    text = "\n".join(lines)
    if len(text) < 300:
        raise ValueError("The page didn't show the job text (it may need a login or load the job with JavaScript).")
    return text[:12000]


# ---------------------------------------------------------------------------
# 11. Networking: who to reach out to for this job
#     No scraping and no personal data lookups. We suggest WHO to look for, give LinkedIn search
#     links the student opens in their own account, and rank the student's OWN exported connections.
# ---------------------------------------------------------------------------
from urllib.parse import quote_plus

TEAM_TITLES = {
    "bi": ["Business Intelligence Manager", "Analytics Manager", "Senior Business Intelligence Analyst", "Director of Data & Analytics"],
    "data": ["Data Analytics Manager", "Senior Data Analyst", "Analytics Lead", "Director of Analytics"],
    "health": ["Healthcare Analytics Manager", "Senior Data Analyst, Clinical Analytics", "Director of Enterprise Data & Analytics"],
    "marketing": ["Marketing Analytics Manager", "Growth Analytics Lead", "Senior Marketing Analyst", "Director of Growth"],
    "supply": ["Supply Chain Analytics Manager", "Senior Supply Chain Analyst", "Operations Manager", "Director of Supply Chain"],
    "finance": ["FP&A Manager", "Senior Financial Analyst", "Finance Director"],
    "customer": ["Customer Success Operations Manager", "Customer Insights Manager", "Senior BI Analyst, Customer Success"],
}
RECRUITER_TITLES = ["University Recruiter", "Technical Recruiter", "Talent Acquisition Partner"]


TEAM_RX = [("health", r"health ?care|clinical|patient|hospital|pharma|nursing|medical"),
           ("marketing", r"marketing|campaign|growth|brand"),
           ("supply", r"supply chain|inventory|logistics|procurement|warehouse"),
           ("finance", r"\bfp&a\b|financial (analyst|planning)|accounting"),
           ("customer", r"customer success|churn|customer health|retention"),
           ("bi", r"business intelligence|\bbi\b|dashboards?|tableau|power bi|domo|looker")]


def team_key(job: str) -> list:
    """Which team the job sits in. The job title counts most; then how often each area comes up."""
    lines = [l for l in job.splitlines() if l.strip()]
    title = clean(lines[0]) if lines else ""
    body = re.sub(r"customer health( score)?|health score", "customer metrics", clean(job))   # 'health score' is not healthcare
    keys = [k for k, rx in TEAM_RX if re.search(rx, title)]
    counts = sorted(((len(re.findall(rx, body)), k) for k, rx in TEAM_RX), reverse=True)
    keys += [k for n, k in counts if n >= 2 and k not in keys]
    return keys or ["data"]


def people_to_look_for(job: str) -> list:
    titles = []
    for k in team_key(job)[:2]:
        titles += TEAM_TITLES[k][:3]
    seen, out = set(), []
    for x in titles:
        if x not in seen:
            seen.add(x); out.append(x)
    return out[:5]


US_GEO = "103644278"      # LinkedIn's location id for "United States"
_US_RX = re.compile(r"\b(united states|usa|u\.s\.|remote[- ]us|AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|"
                    r"MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY)\b")


def job_in_us(job: str) -> bool:
    head = "\n".join(job.splitlines()[:8])
    return bool(_US_RX.search(head)) or bool(re.search(r"\b(united states|usa)\b", job, re.I))


def linkedin_search(keywords: str, network: str = "", us: bool = False) -> str:
    url = "https://www.linkedin.com/search/results/people/?keywords=" + quote_plus(keywords)
    if network:
        url += "&network=" + quote_plus(f'["{network}"]')
    if us:
        url += "&geoUrn=" + quote_plus(f'["{US_GEO}"]')
    return url + "&origin=FACETED_SEARCH"


def exact(company: str) -> str:
    """Quotes make LinkedIn match the whole name ("Green Group Consulting"), not green OR group OR consulting."""
    return f'"{search_company(company)}"'


def my_network_search(company: str, degree: str = "F", us: bool = True) -> str:
    """People search limited to the student's own network (F = 1st-degree, S = 2nd-degree), exact company name,
    and (for US jobs) people located in the US. Opens in the student's own LinkedIn; nothing is scraped."""
    return linkedin_search(exact(company), degree, us)


def person_link(name: str, company: str = "", url: str = "") -> str:
    """Their profile if we have it; otherwise a LinkedIn search for the exact name at that company (first result)."""
    if url:
        return url
    return linkedin_search(f'"{name}"' + (f" {exact(company)}" if company else ""))


def company_people_link(company: str) -> str:
    """LinkedIn company search; the first result is the company page, whose People tab lists your connections and
    your school's alumni there first. One click, nothing scraped."""
    return "https://www.linkedin.com/search/results/companies/?keywords=" + quote_plus(search_company(company))


def company_check(job: str, company: str = "") -> dict:
    """Is the employer real? A model can only judge the wording, so we say what the posting gives us to verify it
    (a company website, a careers link, a company email) and hand the student one-click checks."""
    t = job or ""
    site = re.search(r"https?://(?!(?:www\.)?(?:linkedin|indeed|glassdoor|handshake|ziprecruiter)\.)[\w.-]+\.[a-z]{2,}", t, re.I)
    mail = re.search(r"[\w.+-]+@(?!gmail|yahoo|outlook|hotmail|icloud|proton|aol)[\w-]+\.[a-z]{2,}", t, re.I)
    ats = re.search(r"\b(workday|greenhouse|lever|icims|taleo|smartrecruiters|ashby|successfactors|careers? (page|site))\b", t, re.I)
    found = [x for x, ok in (("a company website", site), ("a company email", mail), ("an application on a hiring system or careers site", ats)) if ok]
    name = search_company(company) if company else ""
    q = quote_plus(f'"{name}"') if name else ""
    links = {}
    if name:
        links = {"Find it on LinkedIn": company_people_link(company),
                 "Search the web": f"https://www.google.com/search?q={q}",
                 "Search “scam” reviews": f"https://www.google.com/search?q={q}+scam+OR+fraud",
                 "Glassdoor reviews": f"https://www.google.com/search?q={q}+site%3Aglassdoor.com"}
    return {"found": found, "links": links, "name": name}


def school_slug(profile: dict) -> str:
    sch = profile.get("education", [{}])[0].get("school", "") if profile.get("education") else ""
    full = sch.split(",")[0].strip()
    return re.sub(r"[^a-z0-9]+", "-", full.lower()).strip("-")


def company_slug(url: str) -> str:
    m = re.search(r"linkedin\.com/company/([^/?#]+)", url or "")
    return m.group(1) if m else ""


_PEOPLE_NOISE = re.compile(r"^(message|connect|follow|following|pending|view( full)? profile|show (all|more)|see all|"
                           r"people you can reach out to|people you may know|\d+ (mutual|other)|status is|"
                           r"\d+(st|nd|rd|th)( degree)?( connection)?|·?\s*(1st|2nd|3rd\+?)|"
                           r"(provides services|open to work|hiring|premium|verified|•|·)$|.*mutual connections?$|"
                           r".*followers$|.*\bconnections? work here$|and \d+ others?)", re.I)
_DEGREE = re.compile(r"(?:^|·\s*)(1st|2nd|3rd\+?)\b", re.I)


def _looks_like_name(t: str) -> bool:
    w = t.replace(",", " ").split()
    return 2 <= len(w) <= 4 and len(t) <= 40 and not any(c.isdigit() for c in t) and not _ROLE_RX.search(t) \
        and not is_place(t) and not LOC_RX.match(t) \
        and not re.search(r"\b(at|of|and|for|the|in)\b|[|@:/]", t) \
        and all(x[:1].isupper() or x[:1] in "('" for x in w)


def parse_pasted_people(text: str, company: str = "") -> list:
    """People copied from LinkedIn ('People you can reach out to' on a job, or a company's People tab).
    LinkedIn's copy repeats each name and puts '· 1st / 2nd' then the headline under it. We read names, connection
    degree and headline; nothing is fetched or scraped."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    out, i = [], 0
    while i < len(lines):
        l = re.sub(r"\s*·\s*(1st|2nd|3rd\+?).*$", "", lines[i]).strip()
        if _looks_like_name(l):
            d0 = _DEGREE.search(lines[i][len(l):])
            name, degree, title, j = l, (d0.group(1) if d0 else ""), "", i + 1
            while j < len(lines) and j <= i + 5:
                nxt = lines[j]
                d = _DEGREE.search(nxt)
                if d and len(nxt) < 30 and not _looks_like_name(re.sub(r"\s*·.*$", "", nxt).strip()):
                    degree = d.group(1)
                elif d and re.sub(r"\s*·.*$", "", nxt).strip() == name:
                    degree = d.group(1)
                elif re.sub(r"\s*·.*$", "", nxt).strip() == name or nxt.lower().startswith(name.lower() + "'s"):
                    pass                                     # LinkedIn repeats the name (and its photo caption)
                elif _PEOPLE_NOISE.match(nxt):
                    pass
                elif _looks_like_name(re.sub(r"\s*·.*$", "", nxt).strip()) and title:
                    break
                elif not title:
                    title = nxt
                else:
                    break
                j += 1
            if title and name not in {p["name"] for p in out}:
                deg_txt = {"1st": "1st-degree connection", "2nd": "2nd-degree connection"}.get(degree, "On LinkedIn")
                out.append({"name": name, "title": title, "email": "", "url": "", "company": company, "degree": deg_txt})
            i = j
        else:
            i += 1
    return out


def connections_have_details(df) -> bool:
    """LinkedIn exports made since Dec 2026 carry only name, profile link and date (no company/title/email)."""
    return df is not None and len(df) > 0 and (df["Company"].astype(str).str.strip() != "").any()


def school_name(profile: dict) -> str:
    sch = profile.get("education", [{}])[0].get("school", "") if profile.get("education") else ""
    return sch.split(",")[0].replace(" University", "").strip() or "your school"


def search_company(company: str) -> str:
    """Company name as people write it on LinkedIn profiles: drop legal endings that make searches miss."""
    c = re.sub(r",?\s+(inc|llc|ltd|corp|corporation|co|plc|l\.?p\.?)\.?$", "", company.strip(), flags=re.I)
    return c.strip()


def plain_role(role: str) -> str:
    r = re.sub(r"\b(senior|sr\.?|junior|jr\.?|entry[- ]level|associate|lead|principal|staff|i{1,3}|iv|[1-4])\b", " ", role, flags=re.I)
    r = re.sub(r"\(.*?\)|[,/].*$", " ", r)
    return re.sub(r"\s+", " ", r).strip() or role


def networking_plan(profile: dict, job: str, company: str, role: str = "", company_page: str = "") -> dict:
    """Short, exact LinkedIn searches: the company name in quotes, US-only for US jobs, and the school's own
    alumni page (LinkedIn's alumni tool), which lists only people who studied there."""
    us = job_in_us(job)
    q = exact(company)
    titles = people_to_look_for(job)
    boss = next((t for t in titles if re.search(r"manager|director|head|lead", t, re.I)), titles[0] if titles else "Manager")
    school = school_name(profile)
    team = plain_role(role) if role else (titles[-1] if titles else "Analyst")
    slug, cslug = school_slug(profile), company_slug(company_page)
    # A people search for the school name AND the exact company name: LinkedIn returns a list of people whose
    # profile has both (studied there, work or worked there). The school's Alumni page ignores a company filter
    # in the link and only shows its overview, so we don't use it.
    sch_word = next((w for w in re.findall(r"[A-Za-z][A-Za-z&.'-]+", school)
                     if w.lower() not in {"the", "of", "university", "college", "school", "institute", "state", "your"}), school)
    alumni = linkedin_search(f"{sch_word} {q}", us=us)
    searches = [
        {"who": f"{boss}s", "icon": "🧭", "why": "Likely the hiring manager, or close to them", "url": linkedin_search(f"{boss} {q}", us=us)},
        {"who": f"{team}s on the team", "icon": "👥", "why": "Future teammates can tell you what the job is really like",
         "url": linkedin_search(f"{team} {q}", us=us)},
        {"who": f"{school} alumni there", "icon": "🎓", "why": "People who studied at your school and work at this company",
         "url": alumni},
        {"who": "Recruiters", "icon": "📨", "why": "Can tell you if the role is still open and who's hiring",
         "url": linkedin_search(f"recruiter {q}", us=us)},
    ]
    if cslug:
        searches.insert(0, {"who": "Everyone at the company", "icon": "🏢", "why": "The company's own People page: exact, "
                            "with your connections shown first", "url": f"https://www.linkedin.com/company/{cslug}/people/"})
    return {"titles": titles, "searches": searches[:5], "us": us}


# ---- the student's own LinkedIn connections export (Settings > Data privacy > Get a copy of your data > Connections)
def parse_connections(data: bytes):
    import pandas as pd
    text = data.decode("utf-8-sig", errors="ignore")
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.lower().startswith("first name")), 0)   # skip LinkedIn's "Notes:" lines
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = [c.strip() for c in df.columns]
    for c in ["First Name", "Last Name", "URL", "Email Address", "Company", "Position", "Connected On"]:
        if c not in df.columns:
            df[c] = ""
    return df.fillna("")


def _norm_company(name: str) -> str:
    n = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    n = re.sub(r"\b(inc|llc|ltd|corp|corporation|co|company|group|the|institute|of)\b", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def same_company(a: str, b: str) -> bool:
    import difflib
    x, y = _norm_company(a), _norm_company(b)
    if not x or not y:
        return False
    return x == y or x in y or y in x or difflib.SequenceMatcher(None, x, y).ratio() >= 0.85


def rank_connections(df, job: str, company: str, top: int = 10) -> list:
    tf = FUNC_PIPE.named_steps["tfidf"]
    jv = tf.transform([clean(job)])
    rows = []
    for _, r in df.iterrows():
        if not same_company(r["Company"], company):
            continue
        pos = str(r["Position"])
        sim = float(cosine_similarity(tf.transform([clean(pos)]), jv)[0, 0])
        p = pos.lower()
        if re.search(r"recruit|talent|people partner|hr\b", p):
            kind, base, ask = "Recruiter", 0.55, "Ask if the role is still open and who the hiring manager is"
        elif re.search(r"manager|director|head|lead|vp|principal", p):
            kind, base, ask = "Possible hiring side", 0.6, "Ask for 15 minutes about the team, then a referral if it goes well"
        elif sim >= 0.05:
            kind, base, ask = "Peer on a related team", 0.4, "Ask what the work is really like and whether they'd refer you"
        else:
            kind, base, ask = "Same company, different team", 0.25, "Ask for an introduction to someone on the analytics team"
        score = min(1.0, base + 0.8 * sim)
        rows.append({"name": f"{r['First Name']} {r['Last Name']}".strip(), "position": pos, "company": r["Company"],
                     "url": r["URL"], "email": str(r.get("Email Address", "")).strip(), "source": r.get("Source", "Your connection"),
                     "kind": kind, "score": round(score, 2), "ask": ask})
    return sorted(rows, key=lambda x: -x["score"])[:top]


# ---- outreach messages (editable in the app)
def outreach_messages(profile: dict, a: dict, role: str, company: str, contact: str = "[Name]") -> dict:
    first = profile["name"].split()[0]
    rp = f"the {role} role" if role and role.lower() not in ("this role", "the role") else "this role"
    company = company or "your company"
    school = school_name(profile)
    deg = profile.get("degree_short", "graduate")
    proj = a["resume"]["sections"]["projects"][0][0]["title"] if a["resume"]["sections"]["projects"] else "a recent analytics project"
    skills = _join([display(s) for s in a["job_skills"] if s in a["have"] and s not in NOT_SUMMARY][:2]) or "analytics"
    note = (f"Hi {contact}, I'm {first}, an {deg} student at {school}. I'm applying for {rp} at {company} "
            f"and would love to learn about your team. Open to a quick chat?")
    if len(note) > 300:
        note = f"Hi {contact}, I'm {first}, a {school} {deg} student applying for {rp} at {company}. Could I ask you a few questions about the team?"
    return {
        "Connection note (under 300 characters)": note,
        "Referral request (someone you already know)":
            f"Hi {contact},\n\nI hope you're doing well! I'm applying for {rp} at {company}, and it lines up closely with my "
            f"work in {skills}, most recently my {proj} project.\n\nWould you be open to referring me, or pointing me to the right person on "
            f"the team? I've attached my resume, and I'm happy to send a short summary you can forward.\n\nThank you so much,\n{first}",
        f"{school} alumni message":
            f"Hi {contact},\n\nI'm {first}, an {deg} student at {school}. I saw you're at {company} and I'm applying for {rp}. "
            f"Would you have 15 minutes in the next two weeks to share what the team is like and what helped you get started there?\n\n"
            f"Thank you,\n{first}",
        "Recruiter message":
            f"Hi {contact},\n\nI recently applied for {rp} at {company}. My background is in {skills}, including my {proj} project. "
            f"Is the role still open, and is there anything else I can share to support my application?\n\nBest regards,\n{first}",
    }



EMAIL_RX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


_PERSON = r"((?:Mr\.|Ms\.|Mrs\.|Dr\.)\s)?([A-Z][a-z]+(?:\s[A-Z]\.)?\s[A-Z][a-zA-Z'\-]+)"
_NOT_NAMES = {"Hiring Manager", "Talent Acquisition", "Human Resources", "Equal Opportunity", "United States", "Job Description"}


def posting_people(job: str) -> list:
    """People the employer names in the posting (recruiter, hiring manager, 'reports to'), so the student can message
    the right person directly. Only names printed in the ad itself; nothing is looked up."""
    out, seen = [], set()
    pats = [(r"(?:recruiter|talent (?:acquisition )?(?:partner|specialist|lead)|hr contact)\s*(?:is|:|,|-)?\s*", "Recruiter"),
            (r"(?:hiring manager|reports? (?:directly )?to|manager)\s*(?:is|:|,|-)?\s*", "Hiring manager"),
            (r"(?:contact|reach out to|questions\?? (?:email|contact)|send (?:your )?(?:resume|cv|application)[^.\n]{0,30}? to)\s*(?:is|:|,|-)?\s*", "Contact")]
    for pat, kind in pats:      # case-insensitive pass for the lead-in words ("Recruiter: Jane Doe", "contact Jane Doe")
        for m in re.finditer(r"(?i:" + pat + ")" + _PERSON, job):
            name = m.group(2)
            if name in _NOT_NAMES or name in seen or _ROLE_WORDS.search(name):
                continue
            seen.add(name)
            em = EMAIL_RX.search(job[m.end():m.end() + 80])
            out.append({"name": name, "kind": kind, "email": em.group(0) if em else ""})
    return out[:4]


def posting_emails(job: str) -> list:
    """Contact emails the employer published in the posting itself (e.g. careers@company.com).
    Free personal addresses (gmail, yahoo...) are skipped here; Scam Shield already flags those."""
    out = []
    for e in EMAIL_RX.findall(job):
        if not re.search(r"@(gmail|yahoo|outlook|hotmail|aol|proton)\.", e, re.I) and e.lower() not in out:
            out.append(e.lower())
    return out


def add_people(df, people: list):
    """Add people the student found themselves (name, title, optional email/URL) to their connections table."""
    import pandas as pd
    if not people:
        return df
    extra = pd.DataFrame([{"First Name": p["name"].split()[0] if p["name"].split() else p["name"],
                           "Last Name": " ".join(p["name"].split()[1:]), "URL": p.get("url", ""),
                           "Email Address": p.get("email", ""), "Company": p["company"], "Position": p["title"],
                           "Connected On": "", "Source": p.get("degree") or "Added by you"} for p in people])
    if df is None:
        return extra
    df = df.copy()
    if "Source" not in df.columns:
        df["Source"] = "Your connection"
    return pd.concat([df, extra], ignore_index=True).fillna("")


def mailto(email: str, subject: str, body: str) -> str:
    from urllib.parse import quote
    return f"mailto:{email}?subject={quote(subject)}&body={quote(body)}"


# ---------------------------------------------------------------------------
# 12. Import from a LinkedIn data export (.zip): the student's own data
#     LinkedIn → Settings & Privacy → Data privacy → Get a copy of your data.
#     Uses Positions, Projects, Skills, Education, Certifications and (if included) Connections.
#     Messages and other private files in the archive are never opened.
# ---------------------------------------------------------------------------
LI_FILES = {"Positions.csv", "Projects.csv", "Skills.csv", "Education.csv", "Certifications.csv", "Connections.csv", "Profile.csv"}
_EMOJI_RX = re.compile("[\U0001F300-\U0001FAFF☀-➿️]")


def _li_rows(z, name):
    import csv
    match = [n for n in z.namelist() if n.split("/")[-1] == name]
    if not match:
        return []
    text = z.read(match[0]).decode("utf-8-sig", errors="ignore")
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if "," in l and not l.lower().startswith("notes")), 0)
    return list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))


def _li_bullets(desc: str, n: int = 3) -> list:
    """Turn a LinkedIn description into up to n clean resume-style bullets."""
    d = _EMOJI_RX.sub(" ", desc or "")
    parts = re.split(r"\s*[•\n]\s*|(?<=[.!?])\s+(?=[A-Z])", d)
    out = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip(" -–:;")
        if len(p) < 25 or p.endswith(":") or re.match(r"^(the problem|our solution|what i|skills|tools)\b", p, re.I):
            continue
        out.append((p[:217] + "...") if len(p) > 220 else p.rstrip("."))
        if len(out) == n:
            break
    return out


def _li_dates(r) -> str:
    a, b = (r.get("Started On") or r.get("Start Date") or "").strip(), (r.get("Finished On") or r.get("End Date") or "").strip()
    return f"{a} - {b or 'Present'}" if a else b


def parse_linkedin_export(data: bytes) -> dict:
    import zipfile
    z = zipfile.ZipFile(io.BytesIO(data))
    prof = {"experience": [], "projects": [], "leadership": [], "education": [], "skills": [], "certifications": []}
    for r in _li_rows(z, "Positions.csv"):
        item = {"title": r.get("Title", "").strip(), "org": r.get("Company Name", "").strip(),
                "location": r.get("Location", "").strip(), "dates": _li_dates(r), "tools": "",
                "bullets": _li_bullets(r.get("Description", ""))}
        lead = re.search(r"captain|president|treasurer|ambassador|caller|volunteer|club|council|mentor", item["title"], re.I)
        prof["leadership" if lead else "experience"].append(item)
    for r in _li_rows(z, "Projects.csv"):
        title = re.split(r"\s+-\s+https?://", r.get("Title", ""))[0].strip(" “”\"'.")
        prof["projects"].append({"title": title, "tools": "", "dates": _li_dates(r), "url": r.get("Url", ""),
                                 "bullets": _li_bullets(r.get("Description", ""), 2)})
    prof["skills"] = [r.get("Name", "").strip() for r in _li_rows(z, "Skills.csv") if r.get("Name")]
    for r in _li_rows(z, "Education.csv"):
        prof["education"].append({"school": r.get("School Name", "").strip(), "degree": r.get("Degree Name", "").strip(),
                                  "dates": _li_dates(r), "details": (r.get("Notes") or "").strip()})
    prof["certifications"] = [f"{r.get('Name','').strip()} ({r.get('Authority','').strip()})".replace(" ()", "")
                              for r in _li_rows(z, "Certifications.csv") if r.get("Name")]
    me = (_li_rows(z, "Profile.csv") or [{}])[0]          # only name, headline and location; nothing private
    prof["name"] = f"{me.get('First Name', '').strip()} {me.get('Last Name', '').strip()}".strip()
    prof["headline"] = (me.get("Headline") or "").strip()
    prof["location"] = (me.get("Geo Location") or "").strip()
    conn = [n for n in z.namelist() if n.split("/")[-1] == "Connections.csv"]
    prof["_connections_csv"] = z.read(conn[0]) if conn else None
    return prof


EMPTY_PROFILE = {"name": "", "contact": [], "degree_short": "", "education": [], "experience": [], "projects": [],
                 "leadership": [], "skill_groups": {}, "skills": []}


def profile_is_empty(p: dict) -> bool:
    return not (p.get("experience") or p.get("projects") or p.get("leadership"))


def li_to_profile(li: dict) -> dict:
    """A full starting profile from a LinkedIn export, for students who have no resume file handy."""
    edu = [{"school": e["school"], "degree": e["degree"], "dates": e["dates"], "details": e.get("details", "")} for e in li["education"]]
    deg = edu[0]["degree"] if edu else ""
    short = re.sub(r"^(master of science|master's degree|ms|m\.s\.)\s*(in)?\s*", "MS ", deg, flags=re.I) if deg else ""
    short = re.sub(r"^(bachelor of science|bachelor's degree|bs|b\.s\.)\s*(in)?\s*", "BS ", short, flags=re.I).strip()
    return {"source": "linkedin", "name": li.get("name", ""), "contact": [c for c in [li.get("location", "")] if c], "degree_short": short,
            "summary_template": "{degree} student with hands-on work in {skills}.", "education": edu,
            "experience": li["experience"], "projects": li["projects"], "leadership": li["leadership"],
            "skill_groups": ({"Skills": ", ".join(li["skills"][:18])} if li["skills"] else {}) |
                            ({"Certifications": "; ".join(li["certifications"])} if li["certifications"] else {}),
            "skills": li["skills"], "certifications": li["certifications"]}


_NO_SPONSOR = re.compile(r"(not|unable to|will not|won't|cannot|can't|does not|do not|no)\s+(be\s+)?(able to\s+)?(provide|offer|"
                         r"consider|support)?\s*(visa\s+|immigration\s+|employment\s+|h-?1b\s+)?sponsor|without (the need for )?"
                         r"(current or future |future )?(visa |employment |immigration )?sponsorship|"
                         r"(u\.?s\.? citizens?|green card holders?) only|security clearance|must be a u\.?s\.? citizen", re.I)
_YES_SPONSOR = re.compile(r"((visa|h-?1b|immigration)\s+sponsorship\s+(is\s+)?(available|provided|offered|possible))|"
                          r"(will|can|may|able to|happy to|open to)\s+sponsor|sponsorship (is )?available|"
                          r"(opt|cpt|stem opt)[^.\n]{0,40}(welcome|eligible|encouraged|considered)", re.I)


def sponsorship(job: str, company: str = "") -> dict:
    """What the posting says about visa sponsorship, plus links to public H-1B filing history for the company."""
    no, yes = _NO_SPONSOR.search(job), _YES_SPONSOR.search(job)
    everify = bool(re.search(r"e-?verify", job, re.I))
    if no:
        status, line = "No", "The posting says it won't sponsor a visa."
        quote = no.group(0)
    elif yes:
        status, line = "Yes", "The posting says sponsorship or OPT/CPT is possible."
        quote = yes.group(0)
    else:
        status, line, quote = "Not mentioned", "The posting doesn't say. Check the company's past H-1B filings below.", ""
    q = quote_plus(search_company(company)) if company else ""
    if company:
        links = {f"{search_company(company)} H-1B filings (h1bdata.info)": f"https://h1bdata.info/index.php?em={q}&job=&city=&year=All+Years",
                 f"{search_company(company)} sponsor history (MyVisaJobs)": f"https://www.myvisajobs.com/Search_Visa_Sponsor.aspx?N={q}",
                 "Official USCIS H-1B employer data": "https://www.uscis.gov/tools/reports-and-studies/h-1b-employer-data-hub"}
    else:      # still useful without a company name: the student types it on the site
        links = {"Search H-1B filings (h1bdata.info)": "https://h1bdata.info/",
                 "Search sponsors (MyVisaJobs)": "https://www.myvisajobs.com/",
                 "Official USCIS H-1B employer data": "https://www.uscis.gov/tools/reports-and-studies/h-1b-employer-data-hub"}
    return {"status": status, "line": line, "quote": quote.strip(), "everify": everify, "links": links}


def _same_item(a: str, b: str) -> bool:
    import difflib
    x, y = _norm_company(a), _norm_company(b)
    return bool(x and y) and (x in y or y in x or difflib.SequenceMatcher(None, x, y).ratio() >= 0.6)


_STOP = {"the", "and", "for", "with", "from", "analysis", "project", "using", "data", "model", "plan", "new", "field",
         "study", "under", "framework", "impact", "what", "did", "does", "into", "on", "of", "in", "a", "an", "to"}


def _tokens(t: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", t.lower()) if len(w) > 2 and w not in _STOP}


def _stems(t: str) -> set:
    return {w[:5] for w in _tokens(t) if len(w) >= 4}


def _dup_score(new: dict, old: dict) -> float:
    """How likely a LinkedIn item is the same as one already in the profile (titles, word stems, descriptions)."""
    tf = FUNC_PIPE.named_steps["tfidf"]
    a, b = clean(item_text(new)), clean(item_text(old))
    content = float(cosine_similarity(tf.transform([a]), tf.transform([b]))[0, 0])
    st4 = lambda t: {w[:4] for w in _tokens(t) if len(w) >= 4}
    title_hit = st4(new.get("title", "")) & st4(old.get("title", ""))
    body_hits = len(_stems(item_text(new)) & _stems(item_text(old)))
    return max(content, 0.5 if title_hit else 0.0, 0.4 if body_hits >= 3 else 0.0)


def merge_linkedin(profile: dict, li: dict) -> tuple:
    """Add LinkedIn projects, skills and certifications the profile doesn't have yet. Never overwrites."""
    import copy
    p = copy.deepcopy(profile)
    added = {"projects": [], "skills": [], "certifications": []}
    for proj in li["projects"]:
        existing = p.get("projects", []) + p.get("experience", [])
        if proj["bullets"] and not any(_dup_score(proj, q) >= 0.3 for q in existing):
            p.setdefault("projects", []).append({k: v for k, v in proj.items() if k != "url"})
            added["projects"].append(proj["title"])
    have = {s.lower() for s in p.get("skills", [])} | {s.lower() for g in p.get("skill_groups", {}).values() for s in re.split(r",\s*", g)}
    mine = profile_skills(p)
    blob = " ".join(have)
    for s in li["skills"]:
        base = re.sub(r"\s*\(.*?\)", "", s).strip()
        canon = set(find_skills(base))
        if canon and canon <= mine:
            continue
        if base.lower() in blob or re.sub(r"^microsoft ", "", base.lower()) in blob:
            continue
        if base.lower() not in have and s.lower() not in have:
            p.setdefault("skills", []).append(base)
            have.add(base.lower())
            added["skills"].append(base)
    for c in li["certifications"]:
        if c not in p.get("certifications", []):
            p.setdefault("certifications", []).append(c)
            added["certifications"].append(c)
    if p.get("certifications"):
        p.setdefault("skill_groups", {})
        p["skill_groups"]["Certifications"] = "; ".join(p["certifications"])
    return p, added


COMMON_WORDS = {"field", "project", "analyst", "intern", "manager", "consultant", "engineer", "assistant", "associate",
                "data", "business", "operations", "student", "research", "developer", "scientist", "coordinator", "specialist"}


def _typos(title: str) -> list:
    import difflib
    out = []
    for w in re.findall(r"[A-Za-z]+", title):
        lw = w.lower()
        if lw not in COMMON_WORDS:
            close = difflib.get_close_matches(lw, COMMON_WORDS, n=1, cutoff=0.8)
            if close:
                out.append((w, close[0]))
    return out


def consistency_check(profile: dict, li: dict) -> list:
    """Where the resume profile and LinkedIn disagree. Recruiters compare the two."""
    import difflib
    issues = []
    li_items = li["experience"] + li["leadership"]
    sim = lambda a, b: difflib.SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()
    for x in li_items:
        for bad, good in _typos(x["title"]):
            issues.append(("Possible typo", f"LinkedIn title at {x['org']}: “{bad}” looks like a typo for “{good}”."))
    for e in profile.get("experience", []) + profile.get("leadership", []):
        cands = [x for x in li_items if _same_item(e.get("org", ""), x["org"])]
        if not cands:   # same role listed under a different organization name
            t0 = e.get("title", "").lower().strip()
            cands = [x for x in li_items if sim(t0, x["title"]) > 0.75 or (len(t0) > 6 and t0 in x["title"].lower())]
        if not cands:
            if e.get("org"):
                issues.append(("Missing on LinkedIn", f"“{e.get('title','')}” at {e['org']} is on your resume but not on LinkedIn."))
            continue
        match = max(cands, key=lambda x: sim(e.get("title", ""), x["title"]) + (0.5 if _tokens(e.get("title", "")) & _tokens(x["title"]) else 0))
        if not (_tokens(e.get("title", "")) & _tokens(match["title"])) and len([x for x in li_items if _same_item(e.get("org", ""), x["org"])]) > 1:
            issues.append(("Missing on LinkedIn", f"“{e.get('title','')}” at {e.get('org','')} is on your resume but not on LinkedIn."))
            continue
        t_res, t_li = e.get("title", "").strip().lower(), match["title"].strip().lower()
        if t_li and t_li in t_res and t_li != t_res:
            issues.append(("Less specific on LinkedIn", f"{match['org']}: LinkedIn just says “{match['title'].strip()}”; your resume says “{e.get('title','')}”."))
        elif t_res and t_res in t_li:
            pass   # LinkedIn only adds detail
        elif sim(t_res, t_li) < 0.9:
            issues.append(("Different job title", f"{match['org']}: resume says “{e.get('title','')}”, LinkedIn says “{match['title'].strip()}”."))
        y1 = re.findall(r"\b(?:19|20)\d\d\b", e.get("dates", ""))
        y2 = re.findall(r"\b(?:19|20)\d\d\b", match["dates"])
        if y1 and y2 and y1 != y2:
            issues.append(("Different dates", f"{match['org']}: resume {e.get('dates','')}, LinkedIn {match['dates']}."))
    for ed in profile.get("education", []):
        match = next((x for x in li["education"] if _same_item(ed.get("school", ""), x["school"])
                      or _tokens(ed.get("school", "")) & _tokens(x["school"])), None)
        if not match:
            continue
        y1 = re.findall(r"\b(?:19|20)\d\d\b", ed.get("dates", ""))
        y2 = re.findall(r"\b(?:19|20)\d\d\b", match["dates"])
        if y1 and y2 and y1 != y2:
            issues.append(("Different dates", f"{match['school']}: resume {ed.get('dates','')}, LinkedIn {match['dates']}."))
        if match["degree"] and ed.get("degree") and sim(match["degree"], ed["degree"]) < 0.5:
            issues.append(("Different degree name", f"{match['school']}: resume “{ed['degree']}”, LinkedIn “{match['degree']}”."))
    seen, out = set(), []
    for i in issues:
        if i not in seen:
            seen.add(i); out.append(i)
    return out

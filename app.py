"""
WEgotyourBack: the job-search copilot for students.
Paste a job -> Is it real? -> Do I fit? -> A one-page resume and a cover letter tailored to it, honestly.

Run:  streamlit run app.py
"""
import copy
import io
import json
import re
from pathlib import Path

import streamlit as st

import hire_engine as he

ROOT = Path(__file__).parent
st.set_page_config(page_title="WEgotyourBack", page_icon=str(ROOT / "assets" / "logo.png"), layout="wide")
LOGO = (ROOT / "assets" / "logo.svg").read_text()

@st.cache_data
def theme_css() -> str:
    """Our theme plus fonts packed into the page, so it looks right even with no internet (handy for live demos)."""
    import base64
    faces = []
    for f in sorted((ROOT / "assets" / "fonts").glob("*.woff2")):
        fam = {"sora": "Sora", "ibm": "IBM Plex Sans", "jetbrains": "JetBrains Mono"}[f.name.split("-")[0]]
        weight = re.search(r"-(\d00)-", f.name).group(1)
        data = base64.b64encode(f.read_bytes()).decode()
        faces.append(f"@font-face{{font-family:'{fam}';font-weight:{weight};font-style:normal;font-display:swap;"
                     f"src:url(data:font/woff2;base64,{data}) format('woff2');}}")
    return "<style>" + "".join(faces) + (ROOT / "assets" / "theme.css").read_text() + "</style>"


st.markdown(theme_css(), unsafe_allow_html=True)

ICON = {
    "check": '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
    "warn": '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l9.5 17h-19z"/><path d="M12 10v4.5"/><path d="M12 17.6v.4"/></svg>',
    "stop": '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2.6" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>',
}


def html(s: str):
    """Render HTML without Markdown turning indented lines into code blocks."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def ring(pct: int, color: str) -> str:
    r, c = 42, 2 * 3.14159 * 42
    return (f'<svg width="110" height="110" viewBox="0 0 110 110" role="img" aria-label="{pct}%">'
            f'<circle cx="55" cy="55" r="{r}" fill="none" stroke="#EEEDF7" stroke-width="12"/>'
            f'<circle cx="55" cy="55" r="{r}" fill="none" stroke="{color}" stroke-width="12" stroke-linecap="round" '
            f'stroke-dasharray="{c * pct / 100:.1f} {c:.1f}" transform="rotate(-90 55 55)"/>'
            f'<text x="55" y="{62 if pct >= 100 else 63}" text-anchor="middle" font-family="Space Grotesk, Inter, sans-serif" font-size="{22 if pct >= 100 else 26}" '
            f'font-weight="700" fill="#17162F">{pct}%</text></svg>')


def empty(title: str, text: str):
    html(f'<div class="empty"><div class="et">{title}</div>{text}</div>')


def how_we_decided(scam: dict) -> str:
    """The Scam Shield verdict explained so any student can follow it (no ML words)."""
    p = scam["model_probability"]
    feel = "That's low." if p < 20 else ("That's in the middle." if p < 50 else "That's high.")
    out = [f"**In short: {scam['verdict'].lower()}, with a {scam['risk']}% chance this is a scam.** We checked it three ways.",
           "",
           f"**1. We compared it with about 18,000 real and fake job ads.** Our model learned how fake ads are usually "
           f"written. This ad's wording looks **{p}%** like a fake one. {feel}",
           "",
           "**2. We looked for scam warning signs,** like asking you to pay a fee, interviews only by text chat, "
           "pay that's too good to be true, or asking for your bank details before you're hired."]
    if scam["red_flags"]:
        out.append("")
        for f in scam["red_flags"]:
            why = he.explain_flag(f)
            out.append(f"- 🚩 **{f}**" + (f": {why}" if why else ""))
        out.append("")
        out.append("Each warning sign pushes the score up.")
    else:
        out.append(" We found **none**.")
    out += ["", "**3. We looked for signs of a real employer,** like applying on the company's own careers site, a "
            "realistic salary range, or a real description of the company."]
    if scam["trust_signals"]:
        out.append("")
        out += [f"- ✅ {t}" for t in scam["trust_signals"]]
        out.append("")
        out.append("Each of these brings the score down.")
    else:
        out.append(" We didn't find any, which doesn't make it fake, just less certain.")
    out += ["", "**How to read the score:** under 30% means *looks genuine*, 30 to 64% means *be careful*, and 65% or "
            "more means *likely scam*. No checker is perfect, so if something feels off, trust your gut and never pay "
            "to apply."]
    return "\n".join(out)


REPLIES = ["Not yet", "Interview", "Offer", "Rejected", "No reply", "—"]
TRACK_COLS = ["Date checked", "Company", "Role", "Scam Shield", "Risk %", "Fit %", "Sponsorship",
              "Applied", "Date applied", "Heard back", "Next step", "Link"]


def set_company(key: str):
    """One answer fills every tab: the job tab's Company box, the results, and Who to contact."""
    v = st.session_state.get(key, "").strip()
    if v:
        st.session_state.job_company = v
        st.session_state.company_box = v


def today() -> str:
    import datetime
    return datetime.date.today().isoformat()


def new_row(key, company="", role="", scam="Not checked", risk=None, fit=None, sponsor="", link="",
            applied=False, date_applied="") -> dict:
    return {"id": key, "Date checked": today() if scam != "Not checked" else "", "Company": company, "Role": role,
            "Scam Shield": scam, "Risk %": risk, "Fit %": fit, "Sponsorship": sponsor,
            "Applied": applied, "Date applied": date_applied,
            "Heard back": "—" if scam == "Likely scam" else "Not yet",
            "Next step": "Skip it (scam)" if scam == "Likely scam" else "", "Link": link}


def tidy_row(r: dict) -> dict:
    """Make any row (old file, older app version, spreadsheet edits) fit today's columns."""
    r = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.items()}   # NaN -> None
    if "Status" in r:                                   # older tracker files used one Status column
        stt = r.pop("Status") or ""
        r.setdefault("Applied", stt in ("Applied", "Reached out", "Interview", "Offer", "Rejected"))
        r.setdefault("Heard back", stt if stt in ("Interview", "Offer", "Rejected") else
                     ("—" if "scam" in stt.lower() else "Not yet"))
        if r["Applied"] and not r.get("Date applied"):
            r["Date applied"] = r.get("Date checked") or r.get("Date") or ""
    if "Date" in r and "Date checked" not in r:
        r["Date checked"] = r.pop("Date")
    a = r.get("Applied")
    r["Applied"] = a if isinstance(a, bool) else str(a).strip().lower() in ("true", "yes", "1", "y", "✓")
    if r.get("Heard back") not in REPLIES:
        r["Heard back"] = "Not yet"
    for c in TRACK_COLS:
        r.setdefault(c, "" if c not in ("Risk %", "Fit %", "Applied") else (False if c == "Applied" else None))
    for c in ("Company", "Role", "Date checked", "Date applied", "Next step", "Link", "Sponsorship", "Scam Shield"):
        r[c] = "" if r[c] is None else str(r[c])
    if r["Applied"] and not r["Date applied"]:
        r["Date applied"] = today()
    return {"id": str(r.get("id") or ""), **{c: r[c] for c in TRACK_COLS}}


def mark_applied(key):
    on = st.session_state.get(f"applied_{key}", False)
    for r in st.session_state.tracker:
        if r["id"] == key:
            r["Applied"] = on
            r["Date applied"] = (r.get("Date applied") or today()) if on else ""
    st.session_state.pop("tracker_editor", None)       # show the change in the table right away


def days_since(d: str):
    import datetime
    try:
        return (datetime.date.today() - datetime.date.fromisoformat(str(d)[:10])).days
    except ValueError:
        return None


COLORS = {"Likely scam": "#B42318", "Be careful": "#9A5B00", "Looks genuine": "#117A47"}
VERDICT_STYLE = {"Likely scam": ("#FFE4E9", "#C21E45", "stop", "Don't apply. We won't build anything for this one."),
                 "Be careful": ("#FFF2DB", "#9A4A00", "warn", "Some warning signs. Research the company, and never pay to apply."),
                 "Looks genuine": ("#DDF8F1", "#0B6E5A", "check", "Looks like a real job. Worth your time.")}


def chips(items, kind):
    return " ".join(f'<span class="chip {kind}">{i}</span>' for i in items) or '<span class="muted">none</span>'


@st.cache_data(show_spinner=False, max_entries=50)
def template_files(prof_json: str, resume_json: str, template: str):
    """The resume in the chosen template, trimmed to one page if that template needs it (cached per template)."""
    prof, r = json.loads(prof_json), json.loads(resume_json)
    for sec in r["sections"]:                       # JSON turned (item, bullets) pairs into lists
        r["sections"][sec] = [tuple(x) for x in r["sections"][sec]]
    r2, removed = he.fit_template(prof, r, template)
    return he.resume_docx(prof, r2, template), he.resume_pdf(prof, r2, template=template)[0], removed


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_cached(url: str) -> str:
    return he.fetch_job_text(url)


@st.cache_data
def load_metrics():
    return json.loads((ROOT / "reports" / "metrics.json").read_text())


def sample_jobs():
    return {p.stem.split("_", 1)[1].replace("_", " ").title(): p.read_text() for p in sorted((ROOT / "sample_jobs").glob("*.txt"))}


# ---------------------------------------------------------------- state
if "profile" not in st.session_state:
    st.session_state.profile = copy.deepcopy(he.EMPTY_PROFILE)
st.session_state.setdefault("job", "")
st.session_state.setdefault("checked", False)
st.session_state.setdefault("edited", None)

hero_slot = st.empty()


tab_profile, tab_job, tab_resume, tab_letter, tab_net, tab_track = st.tabs(
    ["1 · You", "2 · The job", "3 · Your resume", "4 · Cover letter", "5 · Who to contact", "6 · My applications"])

# ---------------------------------------------------------------- 1. check a job
with tab_job:
    html('<div class="steph"><div class="kicker">Step 2</div><h3>Found a job? Let’s check it first.</h3>'
         '<p>Paste a link or the job text. In 10 seconds you’ll know if it’s real, '
         'how well you fit, and you’ll have a resume, cover letter and people to contact.</p></div>')

    def _detect():
        r_, c_ = he.guess_role_company(st.session_state.get("job_box", ""))
        st.session_state.role_box = r_
        st.session_state.company_box = c_
        st.session_state.checked = False

    def read_link():
        url = st.session_state.get("job_url", "").strip()
        if url and url != st.session_state.get("fetched_url"):
            st.session_state.fetch_url = url          # fetched below, with a spinner, as soon as it's pasted

    def do_check():
        st.session_state.job = st.session_state.get("job_box", "")
        g_r, g_c = he.guess_role_company(st.session_state.job)
        if not st.session_state.get("role_box", "").strip() and g_r:
            st.session_state.role_box = g_r
        if not st.session_state.get("company_box", "").strip() and g_c:
            st.session_state.company_box = g_c
        st.session_state.job_role = st.session_state.get("role_box", "").strip()
        st.session_state.job_company = st.session_state.get("company_box", "").strip()
        st.session_state.checked = bool(st.session_state.job.strip())
        st.session_state.edited = None
        st.session_state.pop("letter", None)

    def load_sample():
        pick = st.session_state.get("sample_pill")
        if pick:
            st.session_state.job_box = sample_jobs()[pick]
            st.session_state.link_msg = None
            _detect()

    def reset_job():
        for k in ("job_box", "job_url", "role_box", "company_box", "job_role", "job_company", "net_company_fix", "company_fix_results", "fetched_url"):
            st.session_state[k] = ""
        for k in ("link_msg", "analysis", "scam", "letter", "net_who"):
            st.session_state.pop(k, None)
        st.session_state.sample_pill = None
        st.session_state.job = ""
        st.session_state.checked = False
        st.session_state.edited = None

    with st.container(border=True):
        c1, c2 = st.columns([4, 1.2])
        c1.text_input("Job link", key="job_url", label_visibility="collapsed", on_change=read_link,
                      placeholder="🔗  Paste a job link and press Enter (company careers page, Greenhouse, Lever, Workday…)")
        c2.button("Read the link", use_container_width=True, on_click=read_link)
        if st.session_state.get("fetch_url"):
            url = st.session_state.pop("fetch_url")
            with st.spinner("Reading the job page…"):
                try:
                    st.session_state.job_box = fetch_cached(url)
                    st.session_state.fetched_url = url
                    _detect()
                    do_check()                         # one step: read the link and check the job right away
                    st.session_state.link_msg = ("ok", "Read the job and checked it. Results are below.")
                except Exception as e:
                    st.session_state.link_msg = ("warn", f"We couldn't read that link. {e} LinkedIn and Indeed block "
                                                         "automatic reading: open the job, copy everything from the job title "
                                                         "down, and paste it below.")
        msg = st.session_state.get("link_msg")
        if msg:
            (st.success if msg[0] == "ok" else st.warning)(msg[1])
        st.text_area("Job text", key="job_box", height=200, on_change=_detect, label_visibility="collapsed",
                     placeholder="…or paste the whole job description here. Tip: from LinkedIn, copy from the job title "
                                 "all the way down, so we can see the company name too.")
        r1, r2 = st.columns(2)
        r1.text_input("Job title", key="role_box", placeholder="e.g. Data Solutions Analyst")
        r2.text_input("Company", key="company_box", placeholder="e.g. Liberty Mutual Insurance")
        if st.session_state.get("job_box", "").strip() and not st.session_state.get("company_box", "").strip() \
                and not st.session_state.get("checked"):
            st.caption("👆 We couldn’t spot the company in the text. Type it so we can find the right people for you.")
        b1, b2, b3 = st.columns([1.2, 1.2, 2.6])
        b1.button("Check this job  →", type="primary", on_click=do_check, use_container_width=True)
        b2.button("↺  Check another job", on_click=reset_job, use_container_width=True)
        b3.caption("Pasted the description? Click **Check this job**. To start over with a new posting, click **Check another job**.")
        st.pills("No job handy? Try a sample:", list(sample_jobs()), key="sample_pill", on_change=load_sample)

    if st.session_state.checked and not st.session_state.get("job_company") \
            and he.scam_check(st.session_state.job)["verdict"] != "Likely scam":
        with st.container(border=True):
            html('<div class="askco"><b>🏢 Which company is this job at?</b> The posting doesn’t say clearly. Type it once and '
                 'we’ll fill in the H-1B history, the company checks, your resume file name and the people to contact.</div>')
            st.text_input("Company", key="company_fix_results", placeholder="e.g. Wellington Management, then press Enter",
                          label_visibility="collapsed", on_change=set_company, args=("company_fix_results",))

    if st.session_state.checked:
        job = st.session_state.job
        scam = he.scam_check(job)
        jt = he.job_type(job)
        st.session_state.scam = scam
        bg, fg, ic, line = VERDICT_STYLE[scam["verdict"]]
        col_a, col_b = st.columns([1, 1])
        with col_a:
            flags = chips(scam["red_flags"], "bad") if scam["red_flags"] else '<span class="chip ok">No red flags found</span>'
            trust = chips(scam["trust_signals"], "ok") if scam["trust_signals"] else ""
            html(f"""<div class="verdict" style="background:{bg};flex-direction:column;align-items:flex-start;gap:10px">
            <div style="display:flex;gap:16px;align-items:center"><div class="icon">{ICON[ic].format(c=fg)}</div>
            <div><div class="kicker" style="color:{fg}">Scam Shield · risk {scam['risk']}%</div>
            <div class="big" style="color:{fg};margin:2px 0">{scam['verdict']}</div></div></div>
            <div style="color:#1B2236;font-size:16px">{line}</div>
            <div>{flags} {trust}</div></div>""")
            with st.expander("How did we decide this?"):
                st.markdown(how_we_decided(scam))
        with col_b:
            if scam["verdict"] == "Likely scam":
                rep = " ".join(f'<a class="chip bad" href="{u}" target="_blank">{k} →</a>' for k, u in he.REPORT_LINKS.items())
                html(f"""<div class="card"><div class="kicker">Stay safe</div>
                <div class="big">Skip this one.</div>
                <div class="todo"><span>1</span>Don’t reply, pay, or send any personal or bank details.</div>
                <div class="todo"><span>2</span>Already sent money or details? Call your bank today and change your passwords.</div>
                <div class="todo"><span>3</span>Report the posting on the job site where you found it, and tell your career center.</div>
                <div class="todo"><span>4</span>Report it, so it can’t catch the next student:</div>
                <div style="margin:6px 0 0 34px">{rep}</div></div>""")
            elif he.profile_is_empty(st.session_state.profile):
                html("""<div class="card"><div class="kicker">Your fit</div><div class="big">Who’s applying? 🙂</div>
                Add your resume or LinkedIn in <b>1 · You</b>, then check this job again to see your fit, your tailored
                resume, a cover letter and people to contact.</div>""")
            else:
                with st.spinner("Picking your best projects and fitting your resume to one page..."):
                    a = he.analyze(st.session_state.profile, job)
                st.session_state.analysis = a
                color = "#14B89A" if a["match"] >= 70 else ("#F59E0B" if a["match"] >= 45 else "#E8336D")
                label = "Strong fit" if a["match"] >= 70 else ("Partial fit" if a["match"] >= 45 else "Stretch role")
                html(f"""<div class="card"><div class="kicker">Your fit</div>
                <div class="ring">{ring(a['match'], color)}<div><div class="big" style="font-size:28px">{label}</div>
                <div class="muted">{jt[0][0]} job · you have {len(a['have'])} of {len(a['have']) + len(a['missing'])} skills it asks for</div></div></div>
                <div style="margin-top:10px">{chips(a['have'], 'ok')}</div>
                <div style="margin-top:6px">{chips(a['missing'], 'mid') if a['missing'] else ''}</div></div>""")
        if scam["red_flags"]:
            rows = "".join(f'<div class="why"><b>⚠️ {f}</b><span>{he.explain_flag(f)}</span></div>' for f in scam["red_flags"])
            html(f"""<div class="card"><div class="kicker">What these red flags mean</div>{rows}</div>""")
        if scam["verdict"] != "Likely scam":
            sp = he.sponsorship(job, st.session_state.get("job_company", ""))
            tone = {"Yes": ("ok", "✅"), "No": ("bad", "⛔"), "Not mentioned": ("mid", "🔎")}[sp["status"]]
            links = " ".join(f'<a class="linkbtn" href="{u}" target="_blank">{k} ↗</a>' for k, u in sp["links"].items())
            html(f"""<div class="card"><div class="kicker">Visa sponsorship</div>
            <div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-top:6px">
            <span class="big" style="font-size:26px">{tone[1]} {sp['status']}</span><span style="color:var(--ink2)">{sp['line']}</span></div>
            {f'<div class="muted" style="margin-top:6px">From the posting: “{sp["quote"]}”</div>' if sp['quote'] else ''}
            {'<div class="muted" style="margin-top:4px">The posting mentions E-Verify, which STEM OPT needs.</div>' if sp['everify'] else ''}
            <div style="margin-top:8px">{links}</div></div>""")
        if scam["verdict"] != "Likely scam":
            cc = he.company_check(job, st.session_state.get("job_company", ""))
            who = f"<b>{cc['name']}</b>" if cc["name"] else "the company"
            if cc["found"]:
                head = f"This posting gives you {' and '.join(cc['found'])}. Open it yourself and check it matches {who}."
            else:
                head = (f"This posting has <b>no company website, careers link or company email</b>, so nothing in it proves "
                        f"{who} exists. Made-up companies can write a perfectly normal ad.")
            links = " ".join(f'<a class="linkbtn" href="{u}" target="_blank">{k} ↗</a>' for k, u in cc["links"].items()) \
                or '<span class="muted">Add the company name in the box at the top of the results to get one-click checks.</span>'
            html(f"""<div class="card"><div class="kicker">Last check · is the company real?</div>
            <div style="margin-top:4px;color:var(--ink2)">Our Scam Shield reads <i>how the ad is written</i>. It can't see whether the company exists. Take one minute before you apply:</div>
            <div class="why" style="margin-top:8px"><b>{'✅' if cc['found'] else '🔎'} {head}</b>
            <span>A real company has a LinkedIn page with employees, a working website, and reviews. Apply on their own site, not through a stranger.</span></div>
            <div style="margin-top:8px">{links}</div></div>""")
        if scam["verdict"] != "Likely scam" and not he.profile_is_empty(st.session_state.profile):
            co = st.session_state.get("job_company") or "this company"
            html(f"""<div class="kicker" style="margin:18px 0 8px">Ready for you</div><div class="nextgrid">
            <div class="next"><span class="ico">📄</span><b>Your resume</b><span>One page, tailored, nothing invented.</span><em>Tab 3</em></div>
            <div class="next"><span class="ico">✉️</span><b>Cover letter</b><span>Built from the same projects.</span><em>Tab 4</em></div>
            <div class="next"><span class="ico">🤝</span><b>Who to contact</b><span>People at {co} who can refer you.</span><em>Tab 5</em></div></div>""")
        # save this job to the tracker (tab 6), once per posting
        key = str(abs(hash(job.strip()[:2000])))
        tr = st.session_state.setdefault("tracker", [])
        is_scam = scam["verdict"] == "Likely scam"
        if not any(r["id"] == key for r in tr):
            an = st.session_state.get("analysis") if not is_scam else None
            tr.append(new_row(key, company=st.session_state.get("job_company") or "",
                              role=st.session_state.get("job_role") or "", scam=scam["verdict"], risk=scam["risk"],
                              fit=an["match"] if an and not he.profile_is_empty(st.session_state.profile) else None,
                              sponsor="—" if is_scam else he.sponsorship(job)["status"],
                              link=st.session_state.get("fetched_url") or ""))
        row = next(r for r in tr if r["id"] == key)
        for col, val in (("Company", st.session_state.get("job_company")), ("Role", st.session_state.get("job_role"))):
            if val and not row.get(col):          # typed after the check: keep the tracker in step
                row[col] = val
                st.session_state.pop("tracker_editor", None)
        if not is_scam:
            with st.container(border=True):
                t1, t2 = st.columns([2.2, 1])
                t1.markdown("📌 **Saved to 6 · My applications.** Applied? Flip the switch and we'll note the date "
                            "and remind you to follow up after a week.")
                st.session_state[f"applied_{key}"] = bool(row.get("Applied"))
                t2.toggle("I applied to this job", key=f"applied_{key}",
                          on_change=mark_applied, args=(key,))


def ready():
    return not he.profile_is_empty(st.session_state.profile) and st.session_state.checked and st.session_state.get("scam", {}).get("verdict") != "Likely scam" \
        and st.session_state.get("analysis") is not None


# ---------------------------------------------------------------- 2. tailored resume
with tab_resume:
    html('<div class="steph"><div class="kicker">Step 3</div><h3>Your resume, made for this job.</h3>'
         '<p>Your experience, leadership and education stay exactly as you wrote them. We only pick and order your projects, '
         'move the job’s skills to the front, and keep it to one page. Edit anything before you download.</p></div>')
    if not ready():
        empty("Nothing here yet", "Add your resume in <b>1 · You</b>, then paste a job in <b>2 · The job</b>. We’ll build this for you."
              if he.profile_is_empty(st.session_state.profile) else "Paste a job in <b>2 · The job</b> and we’ll build this for you.")
    else:
        a = st.session_state.analysis
        base_prof = st.session_state.profile
        ed = st.session_state.edited
        prof = ed["profile"] if ed else base_prof
        r = ed["resume"] if ed else a["resume"]
        kw = ed["keywords"] if ed else a["keyword_after"]
        pages = ed["pages"] if ed else a["pages"]
        delta = kw["score"] - a["keyword_before"]["score"]
        html(f"""<div class="tiles">
        <div class="tile"><div class="v">{a['keyword_before']['score']}%</div><div class="l">Keyword match, your resume as it was</div></div>
        <div class="tile hot"><div class="v">{kw['score']}% <span style="font-size:16px">({delta:+d})</span></div><div class="l">Keyword match, made for this job</div></div>
        <div class="tile"><div class="v">{'Passed' if r['honesty']['ok'] else 'Check'}</div><div class="l">Honesty check: no invented skills</div></div>
        <div class="tile"><div class="v">{'1 page' if pages == 1 else str(pages) + ' pages'}</div><div class="l">US resume length</div></div></div>""")
        if not r["honesty"]["ok"]:
            st.warning(f"Your edits mention skills that aren't in your profile: {', '.join(r['honesty']['invented'])}. "
                       "Add them to your profile with a real project first, or remove them.")
        if pages > 1:
            st.warning("Your edited resume runs past one page. Remove a bullet or a project.")

        added_now = [w for w in kw["matched"] if w not in a["keyword_before"]["matched"]]
        reasons = he.fit_reasons({**a, "added_keywords": added_now}, kw, st.session_state.get("job_role", ""),
                                 st.session_state.get("job_company", ""))
        html('<div class="card fitwhy"><div class="kicker">Why this version is your best fit</div>' +
             "".join(f"<div class='fw'><span>✓</span><div>{x}</div></div>" for x in reasons) + "</div>")

        left, right = st.columns([1, 1.7])
        with left:
            html('<div class="kicker">Projects we chose</div>')
            for it in a["kept"]:
                html(f"""<div class="card" style="padding:12px 14px"><b>{it['title']}</b>
                <span style="float:right;color:#0E8F75;font-weight:700">{int(it['score']*100)}%</span><br>
                <span class="muted">{it['why']}</span></div>""")
            if a["dropped"]:
                html('<div class="kicker">Left out for this job</div>')
                for it in a["dropped"]:
                    html(f"""<div class="card" style="padding:10px 14px;background:#FAFAF8;border-style:dashed">
                    <span style="color:#5B5E66"><b>{it['title']}</b> · {int(it['score']*100)}%</span><br>
                    <span class="muted">{it['why']}</span></div>""")
            if kw["missing"]:
                html(f"""<div class="card" style="background:#FFF2DB;border-color:#F3D7A6"><b>Keywords not on your resume</b><br>
                <span class="muted">The job asks for these. If you don’t have them, we won’t add them. Build them instead:</span><br>
                {chips(kw['missing'], 'mid')}</div>""")

        with right:
            h_name, h_contact, h_head = he._hdr(prof, r)
            tpl = st.pills("Template", list(he.TEMPLATES), default="Original", key="tpl_pick")  or "Original"
            st.caption(he.TEMPLATES[tpl]["about"])
            show_hl = st.toggle("Highlight the job’s keywords", value=True, key="hl_on")
            if show_hl:
                html("<div class='muted' style='margin:-4px 0 8px'><mark class='kw'>yellow</mark> = job keyword already on your "
                     "resume &nbsp; <mark class='add'>pink</mark> = added for this job (only on screen, not in your file)</div>")
            _kw_all = sorted(set(kw["matched"]), key=len, reverse=True)
            _kw_rx = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(w) for w in _kw_all) + r")(?![A-Za-z])", re.I) if _kw_all else None
            _added = {w.lower() for w in added_now}

            def hl(text):
                if not (show_hl and _kw_rx and text):
                    return text
                return _kw_rx.sub(lambda m: f"<mark class='{'add' if m.group(1).lower() in _added else 'kw'}'>{m.group(1)}</mark>", text)

            def lnk(text, url):
                return f'<a href="{url}" target="_blank">{text}</a>' if url else text

            def row(lft, rgt):
                return f"<div style='display:flex;justify-content:space-between;gap:8px'><span>{lft}</span><span style='white-space:nowrap'>{rgt}</span></div>"

            def block(title, entries, kind):
                if not entries:
                    return ""
                out = f"<h4>{title.upper()}</h4>"
                for it, bl in entries:
                    if kind == "exp":
                        out += row(f"<b>{it.get('org', '')}</b>", it.get("location", "")) + row(f"<i>{it.get('title', '')}</i>", it.get("dates", ""))
                    elif kind == "proj":
                        t_ = f"<b>{lnk(it.get('title', ''), it.get('url', ''))}</b>" + (f" | <i>{hl(it['tools'])}</i>" if it.get("tools") else "")
                        if it.get("org") or it.get("location"):
                            out += row(t_, it.get("location", "")) + row(it.get("org", ""), it.get("dates", ""))
                        else:
                            out += row(t_, it.get("dates", ""))
                    else:
                        out += row(f"<b>{it.get('title', '')}</b>" + (f", {it['org']}" if it.get("org") else ""), it.get("dates", ""))
                    if bl:
                        out += "<ul style='margin:0 0 4px 0'>" + "".join(f"<li>{hl(b)}</li>" for b in bl) + "</ul>"
                return out
            edu = "".join(row(f"<b>{e.get('school', '')}</b>", e.get("location", "")) + row(f"<i>{e.get('degree', '')}</i>", e.get("dates", ""))
                          + (f"<div>{e['details']}</div>" if e.get("details") else "") for e in r.get("education", []))
            skills = "".join(f"<div><b>{k}:</b> {hl(v)}</div>" for k, v in r["groups"].items())
            contact = " | ".join(lnk(c, he._link_for(c)) for c in h_contact)
            head = f"<div style='text-align:center;font-weight:700;margin-top:2px'>{h_head}</div>" if h_head else ""
            T = lambda k, d: he._title(r, k, d).upper()
            lead_lines = "".join(f"<div><b>{k}:</b> {v}</div>" for k, v in r.get("leadership_lines", {}).items())
            parts = {"summary": (f"<h4>{T('summary', 'Summary')}</h4>" + hl(r['summary'])) if r.get('summary') else "",
                     "experience": block(he._title(r, 'experience', 'Experience'), r['sections']['experience'], 'exp'),
                     "projects": block(he._title(r, 'projects', 'Projects'), r['sections']['projects'], 'proj'),
                     "skills": (f"<h4>{T('skills', 'Skills')}</h4>" + skills) if skills else "",
                     "education": (f"<h4>{T('education', 'Education')}</h4>" + edu) if edu else "",
                     "leadership": (block(he._title(r, 'leadership', r.get('leadership_title') or 'Leadership'), r['sections']['leadership'], 'lead')
                                    or (f"<h4>{T('leadership', r.get('leadership_title') or 'Leadership')}</h4>" if lead_lines else "")) + lead_lines}
            body = "".join(parts[k] for k in he.section_order(r))
            _tp = he.TEMPLATES[tpl]
            _ff = {"Calibri": "Calibri, Carlito, 'IBM Plex Sans', sans-serif", "Times New Roman": "'Times New Roman', Tinos, serif",
                   "Arial": "Arial, Helvetica, sans-serif"}[_tp["word"]]
            _hc = "#%02x%02x%02x" % _tp["head_color"]
            _al = _tp["name_align"]
            preview = f"""<style>.resume h4{{color:{_hc} !important;border-color:{_hc} !important}}</style>
            <div class="resume" style="font-family:{_ff}"><div style="text-align:{_al}"><div style="font-size:22px;font-weight:800;color:{"#%02x%02x%02x" % _tp["name_color"]}">
            {h_name}</div><div class="muted">{contact}</div></div>{head}{body}</div>"""
            st.markdown("".join(line.strip() for line in preview.splitlines()), unsafe_allow_html=True)
            fname = f"{(h_name or 'Resume').replace(' ', '_')}_Resume" + (f"_{st.session_state.get('job_company', '').replace(' ', '_')}" if st.session_state.get('job_company') else "")
            docx_b, pdf_b, removed = template_files(json.dumps(prof, default=str), json.dumps(r, default=str), tpl)
            if removed:
                st.info(f"To keep **{tpl}** to one page, we left out: {', '.join(removed)}. The other templates keep it.")
            fname += "" if tpl == "Original" else "_" + tpl.replace(" ", "_")
            d1, d2 = st.columns(2)
            d1.download_button(f"⬇  Word (.docx) · {tpl}", docx_b, file_name=f"{fname}.docx",
                               mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", type="primary",
                               use_container_width=True)
            d2.download_button(f"⬇  PDF · {tpl}", pdf_b, file_name=f"{fname}.pdf", mime="application/pdf",
                               type="primary", use_container_width=True)

        # ---- edit everything ----------------------------------------------------------
        with st.expander("✏️  Edit everything before you download: header, summary, every section", expanded=False):
            st.caption("One bullet per line. Leave a box empty to remove that entry. When you apply, we re-check honesty, keywords and the one-page limit.")
            all_projects = {p["title"]: p for p in base_prof.get("projects", [])}
            chosen_now = {it["title"]: (it, bl) for it, bl in r["sections"]["projects"]}
            with st.form("edit_resume"):
                st.markdown("##### Header")
                e1, e2 = st.columns([1, 2])
                n_name = e1.text_input("Name", h_name)
                n_contact = e2.text_input("Contact line (separate with | )", " | ".join(h_contact))
                n_head = st.text_input("Line under your contact info (e.g. work authorization, target roles)", h_head or "")
                st.markdown("##### Summary")
                want_sum = st.checkbox("Include a summary", value=bool(r.get("summary")))
                sum_default = r.get("summary") or he._summary_text(prof, a["job_skills"], he.profile_skills(prof),
                                                                   [i for i, _ in r["sections"]["experience"]], len(r["sections"]["projects"]))
                n_sum = st.text_area("Summary text", sum_default, height=80)
                st.markdown("##### Experience")
                exp_edits = []
                for i, (it, bl) in enumerate(r["sections"]["experience"]):
                    c1, c2, c3, c4 = st.columns([2, 2, 1.2, 1.2])
                    org = c1.text_input("Organization", it.get("org", ""), key=f"e_org_{i}")
                    tit = c2.text_input("Title", it.get("title", ""), key=f"e_tit_{i}")
                    loc = c3.text_input("Location", it.get("location", ""), key=f"e_loc_{i}")
                    dts = c4.text_input("Dates", it.get("dates", ""), key=f"e_dts_{i}")
                    bls = st.text_area("Bullets", "\n".join(bl), key=f"e_bl_{i}", height=90, label_visibility="collapsed")
                    exp_edits.append(({**it, "org": org, "title": tit, "location": loc, "dates": dts}, bls))
                st.markdown("##### Projects")
                picked = st.multiselect("Projects on this resume (order = order on the page)", list(all_projects), default=list(chosen_now))
                proj_edits = []
                for t in picked:
                    it, bl = chosen_now.get(t, (all_projects[t], all_projects[t].get("bullets", [])[:1]))
                    c1, c2, c3, c4 = st.columns([2.2, 2, 1.4, 1.1])
                    pt = c1.text_input("Project", it.get("title", ""), key=f"p_t_{t}")
                    pu = c2.text_input("Link (GitHub, case study) — makes the title clickable", it.get("url", ""), key=f"p_u_{t}")
                    pl = c3.text_input("Tools", it.get("tools", ""), key=f"p_l_{t}")
                    pd = c4.text_input("Dates", it.get("dates", ""), key=f"p_d_{t}")
                    pb = st.text_area("Bullets", "\n".join(bl), key=f"p_b_{t}", height=70, label_visibility="collapsed")
                    proj_edits.append(({**it, "title": pt, "url": pu.strip(), "tools": pl, "dates": pd}, pb))
                st.markdown("##### Skills")
                n_skills = st.text_area("One group per line, like  Group: skill, skill",
                                        "\n".join(f"{k}: {v}" for k, v in r["groups"].items()), height=110)
                st.markdown("##### Education")
                edu_edits = []
                for i, e in enumerate(r.get("education", [])):
                    c1, c2, c3 = st.columns([2.2, 1.2, 1.2])
                    sc = c1.text_input("School", e.get("school", ""), key=f"d_s_{i}")
                    lo = c2.text_input("Location", e.get("location", ""), key=f"d_l_{i}")
                    dt = c3.text_input("Dates", e.get("dates", ""), key=f"d_d_{i}")
                    dg = st.text_input("Degree", e.get("degree", ""), key=f"d_g_{i}")
                    de = st.text_input("Details (coursework, GPA)", e.get("details", ""), key=f"d_x_{i}")
                    edu_edits.append({**e, "school": sc, "location": lo, "dates": dt, "degree": dg, "details": de})
                st.markdown("##### Leadership")
                n_lt = st.text_input("Section title", r.get("leadership_title") or prof.get("leadership_title", "Leadership"))
                lead_edits = []
                for i, (it, bl) in enumerate(r["sections"]["leadership"]):
                    c1, c2, c3 = st.columns([2, 2.4, 1.2])
                    lt = c1.text_input("Role", it.get("title", ""), key=f"l_t_{i}")
                    lo = c2.text_input("Organization", it.get("org", ""), key=f"l_o_{i}")
                    ld = c3.text_input("Dates", it.get("dates", ""), key=f"l_d_{i}")
                    lead_edits.append(({**it, "title": lt, "org": lo, "dates": ld}, bl))
                submitted = st.form_submit_button("Apply my edits", type="primary")
            if submitted:
                lines = lambda t: [b.strip().lstrip("•- ").strip() for b in t.splitlines() if b.strip()]
                new_r = copy.deepcopy(r)
                new_r["header"] = {"name": n_name.strip(), "contact": [c.strip() for c in n_contact.split("|") if c.strip()],
                                   "headline": n_head.strip()}
                new_r["summary"] = n_sum.strip() if want_sum else ""
                new_r["sections"]["experience"] = [(it, lines(t)) for it, t in exp_edits if it.get("org") or it.get("title")]
                new_r["sections"]["projects"] = [(it, lines(t)) for it, t in proj_edits if it.get("title")]
                new_r["sections"]["leadership"] = [(it, bl) for it, bl in lead_edits if it.get("title")]
                new_r["groups"] = {k.strip(): v.strip() for k, v in (l.split(":", 1) for l in n_skills.splitlines() if ":" in l)}
                new_r["education"] = [e for e in edu_edits if e.get("school")]
                new_r["leadership_title"] = n_lt.strip() or "Leadership"
                with st.spinner("Re-checking honesty, keywords and length..."):
                    res = he.refresh(base_prof, new_r, a["job_skills"])
                st.session_state.edited = {"profile": base_prof, **res}
                st.session_state.pop("letter", None)
                st.rerun()
        if ed:
            u1, _ = st.columns([1, 3])
            if u1.button("Undo all my edits"):
                st.session_state.edited = None
                st.rerun()

# ---------------------------------------------------------------- 3. cover letter
with tab_letter:
    html('<div class="steph"><div class="kicker">Step 4</div><h3>A cover letter that sounds like you.</h3>'
         '<p>A full, specific letter built from your real experience and projects. It names skills you’re still building instead of claiming them.</p></div>')
    if not ready():
        empty("Nothing here yet", "Add your resume in <b>1 · You</b>, then paste a job in <b>2 · The job</b>. We’ll build this for you."
              if he.profile_is_empty(st.session_state.profile) else "Paste a job in <b>2 · The job</b> and we’ll build this for you.")
    else:
        a = st.session_state.analysis
        ed = st.session_state.edited
        prof = ed["profile"] if ed else st.session_state.profile
        a_for_letter = {**a, "resume": ed["resume"]} if ed else a
        h_name, h_contact, _ = he._hdr(prof, ed["resume"] if ed else a["resume"])
        c1, c2 = st.columns(2)
        role = c1.text_input("Role", st.session_state.get("job_role", ""), placeholder="Job title")
        company = c2.text_input("Company", st.session_state.get("job_company", ""), placeholder="Company name")
        c3, c4 = st.columns([1, 2])
        l_name = c3.text_input("Your name on the letter", h_name)
        l_contact = c4.text_input("Contact line on the letter (separate with | )", " | ".join(h_contact))
        if st.button("Write my cover letter", type="primary") or "letter" not in st.session_state:
            st.session_state.letter = he.cover_letter({**prof, "name": l_name}, st.session_state.job, a_for_letter, role, company)
        letter = st.text_area("Your cover letter (edit anything)", st.session_state.letter, height=520)
        st.session_state.letter = letter
        claimed = he.letter_honesty(prof, letter)
        words = len(letter.split())
        html(f"""<div class="tiles" style="grid-template-columns:repeat(2,minmax(0,1fr))">
        <div class="tile"><div class="v">{words}</div><div class="l">words (aim for 250–400: one page)</div></div>
        <div class="tile {'hot' if not claimed else ''}"><div class="v">{'Passed' if not claimed else 'Check'}</div><div class="l">Honesty check: no skills you don’t have</div></div></div>""")
        if claimed:
            st.warning(f"The letter mentions skills that aren't in your profile: {', '.join(claimed)}.")
        contact_list = [c.strip() for c in l_contact.split("|") if c.strip()]
        lp = {**prof, "name": l_name, "contact": contact_list}
        fname = f"{(l_name or 'Cover').replace(' ', '_')}_Cover_Letter" + (f"_{company.replace(' ', '_')}" if company else "")
        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button("⬇  Word (.docx)", he.cover_letter_docx(lp, letter), file_name=f"{fname}.docx",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", type="primary",
                           use_container_width=True)
        d2.download_button("⬇  PDF", he.letter_pdf(l_name, contact_list, letter), file_name=f"{fname}.pdf",
                           mime="application/pdf", type="primary", use_container_width=True)

# ---------------------------------------------------------------- 5. networking
def render_net():
    html('<div class="steph"><div class="kicker">Step 5</div><h3>Get a referral, not a cold application.</h3>'
         '<p>Pick a person, open them on LinkedIn, paste the note we wrote. Three clicks. '
         'Everything opens in your own LinkedIn account. We never scrape or guess emails.</p></div>')
    if not ready():
        empty("Nothing here yet", "Add your resume in <b>1 · You</b>, then paste a job in <b>2 · The job</b>. We’ll find who to talk to."
              if he.profile_is_empty(st.session_state.profile) else "Paste a job in <b>2 · The job</b> and we’ll find who to talk to.")
        return
    a = st.session_state.analysis
    prof = st.session_state.profile
    job = st.session_state.job
    g_role, g_company = he.guess_role_company(job)
    n_role = st.session_state.get("job_role") or g_role
    n_company = st.session_state.get("job_company") or g_company
    if not n_company:
        with st.container(border=True):
            html('<div class="askco"><b>🏢 Which company is this job at?</b> The posting doesn’t name it clearly. '
                 'Type it once and press Enter: we’ll show the people to message there.</div>')
            st.text_input("Company", key="net_company_fix", placeholder="e.g. Wellington Management",
                          label_visibility="collapsed", on_change=set_company, args=("net_company_fix",))
        return
    us = he.job_in_us(job)
    plan = he.networking_plan(prof, job, n_company, n_role)
    school = he.school_name(prof)

    # ---- everyone worth messaging for THIS job, best first ------------------------------------------
    LONG = {"referral": "Referral request", "alumni": "alumni message", "recruiter": "Recruiter message"}
    opts = []   # icon, title, why, url, name (if known), email, long (message after they accept)
    for p in he.posting_people(job):
        opts.append({"icon": "🧾", "title": p["name"], "sub": f"{p['kind']} named in the posting",
                     "why": "Tied directly to this job.", "url": he.person_link(p["name"], n_company), "name": p["name"],
                     "email": p["email"], "long": "recruiter"})
    li_conn = st.session_state.get("li_connections")
    df = he.parse_connections(li_conn) if li_conn else None
    df = he.add_people(df, [p for p in st.session_state.get("added_people", []) if he.same_company(p["company"], n_company)])
    for p in (he.rank_connections(df, job, n_company, top=3) if df is not None else []):
        mine = str(p["source"]).startswith(("1st", "Your connection"))
        opts.append({"icon": "⭐", "title": p["name"], "sub": p["position"], "why": "You already know them." if mine else "Works there now.",
                     "url": he.person_link(p["name"], n_company, p.get("url", "")), "name": p["name"],
                     "email": p.get("email", ""), "long": "referral" if mine else "alumni"})
    opts.append({"icon": "👋", "title": "Your connections there", "sub": f"1st-degree at {n_company}",
                 "why": "They reply most and can refer you.", "url": he.my_network_search(n_company, "F", us),
                 "name": "", "email": "", "long": "referral"})
    for s_ in plan["searches"]:
        long = {"🎓": "alumni", "📨": "recruiter"}.get(s_["icon"], "referral")
        opts.append({"icon": s_["icon"], "title": s_["who"], "sub": f"at {n_company}", "why": s_["why"].split(".")[0].split(";")[0] + ".",
                     "url": s_["url"], "name": "", "email": "", "long": long})
    opts.append({"icon": "🤝", "title": "Friends of friends", "sub": f"2nd-degree at {n_company}",
                 "why": "Mention who you both know.", "url": he.my_network_search(n_company, "S", us),
                 "name": "", "email": "", "long": "referral"})
    opts = opts[:9]

    # ---- ① pick who ------------------------------------------------------------------------------
    html(f'<div class="netstep"><span class="num">1</span>Pick who to message about {n_role or "this job"} at {n_company}</div>')
    pick_key = f"net_pick_{n_company}"
    if st.session_state.get(pick_key, 99) >= len(opts):
        st.session_state[pick_key] = 0
    for row in range(0, len(opts), 4):
        cols = st.columns(4)
        for i, o in enumerate(opts[row:row + 4], start=row):
            on = st.session_state[pick_key] == i
            with cols[i - row].container(border=True):
                html(f'<div class="whocard{" on" if on else ""}"><span class="ico">{o["icon"]}</span><div><b>{o["title"]}</b>'
                     f'<div class="sub">{o["sub"]}</div><div class="why2">{o["why"]}</div></div></div>')
                st.button("✓ Writing to them" if on else "Write to them", key=f"pick_{n_company}_{i}", help=o["why"],
                          type="primary" if on else "secondary", use_container_width=True,
                          on_click=lambda k=pick_key, v=i: st.session_state.__setitem__(k, v))
    o = opts[st.session_state[pick_key]]

    # ---- ② find them  ③ copy & send -----------------------------------------------------------------
    html(f'<div class="netstep"><span class="num">2</span>Find them, then copy your note</div>')
    left, right = st.columns([1.7, 1])
    with right:
        with st.container(border=True):
            html(f'<div class="kicker">Writing to</div><div style="font:700 17px var(--disp);margin:4px 0 2px">{o["icon"]} {o["title"]}</div>'
                 f'<div class="muted">{o["sub"]}</div><div style="margin:6px 0 10px;font-size:14px">{o["why"]}</div>')
            st.link_button(f"Open {o['name'].split()[0]} on LinkedIn ↗" if o["name"] else "Find them on LinkedIn ↗",
                           o["url"], type="primary", use_container_width=True)
            first = o["name"].split()[0] if o["name"] else (st.text_input(
                "Their first name", key=f"net_first_{n_company}_{st.session_state[pick_key]}",
                placeholder="From their profile, e.g. Jordan").strip() or "there")
            html('<div class="howto"><b>On LinkedIn:</b><br>① Open a profile<br>② Click <b>Connect → Add a note</b> '
                 '(or <b>Message</b>)<br>③ Paste your note</div>')
    with left:
        msgs = he.outreach_messages(prof, a, n_role, n_company, first)
        stage = st.segmented_control("When", ["Before you connect · short note", "After they accept · message"],
                                     default="Before you connect · short note", key=f"net_stage_{n_company}",
                                     label_visibility="collapsed") or "Before you connect · short note"
        if stage.startswith("Before"):
            title = next(k for k in msgs if k.startswith("Connection note"))
        else:
            title = next(k for k in msgs if LONG[o["long"]] in k)
        tkey = f"edit_{n_company}_{st.session_state[pick_key]}_{title}_{first}"
        txt = st.session_state.get(tkey) or msgs[title]
        st.code(txt, language=None, wrap_lines=True)
        n = len(txt)
        info = f"Copy with the icon at the top-right of the box. {n}/300 characters, LinkedIn's limit for notes." \
            if stage.startswith("Before") else "Copy with the icon at the top-right of the box. Send this once they’ve accepted."
        (st.caption if n <= 300 or not stage.startswith("Before") else st.warning)(info)
        with st.expander("✏️  Change the wording"):
            st.text_area("Your note", value=msgs[title], key=tkey, height=90 if stage.startswith("Before") else 200,
                         label_visibility="collapsed")
        if o["email"] and not stage.startswith("Before"):
            st.link_button(f"✉️  Email {first} instead", he.mailto(o["email"], f"{n_role or 'Your open'} role at {n_company}", txt))

    # ---- optional: names LinkedIn already showed you -----------------------------------------------
    with st.expander("Saw names on LinkedIn’s “People you can reach out to”? Paste them to add cards for them"):
        pasted = st.text_area("People copied from LinkedIn", key="people_paste", height=100, label_visibility="collapsed",
                              placeholder="Nishanth Reddy\n· 2nd\nData Analyst at Liberty Mutual Insurance\nMessage\n…")
        if st.button("Add cards for these people", type="primary") and pasted.strip():
            found = he.parse_pasted_people(pasted, n_company)
            have = {p["name"] for p in st.session_state.setdefault("added_people", [])}
            st.session_state.added_people += [p for p in found if p["name"] not in have]
            st.rerun()


with tab_net:
    render_net()


# ---------------------------------------------------------------- 6. my applications
def add_manual_job():
    co, ro = st.session_state.get("man_co", "").strip(), st.session_state.get("man_role", "").strip()
    if not co:
        return
    d = st.session_state.get("man_date")
    key = str(abs(hash(f"manual{co}{ro}{d}")))
    if not any(r["id"] == key for r in st.session_state.tracker):
        st.session_state.tracker.append(new_row(key, company=co, role=ro, link=st.session_state.get("man_link", "").strip(),
                                                applied=True, date_applied=d.isoformat() if d else today()))
    for k in ("man_co", "man_role", "man_link"):
        st.session_state[k] = ""
    st.session_state.pop("tracker_editor", None)


with tab_track:
    html('<div class="steph"><div class="kicker">Step 6</div><h3>Every job you check, and every job you apply to.</h3>'
         '<p>Jobs you check are saved here on their own. Tick <b>Applied</b> when you apply, pick what you <b>heard back</b>, '
         'and we’ll tell you when it’s time to follow up. Applied somewhere else? Add it below so everything lives in one place.</p></div>')
    tr = st.session_state.setdefault("tracker", [])
    st.session_state.tracker = tr = [tidy_row(r) for r in tr]

    a1, a2 = st.columns([1.3, 1])
    with a1:
        with st.popover("➕  Add a job I applied to somewhere else", use_container_width=True):
            st.text_input("Company", key="man_co", placeholder="e.g. Fidelity Investments")
            st.text_input("Role", key="man_role", placeholder="e.g. Data Analyst Intern")
            st.text_input("Job link (optional)", key="man_link", placeholder="https://...")
            st.date_input("I applied on", key="man_date")
            st.button("Add to my applications", type="primary", on_click=add_manual_job, use_container_width=True)
    with a2:
        up = st.file_uploader("Continue an earlier tracker (.csv or .xlsx)", type=["csv", "xlsx"], key="tracker_file")
    if up is not None and st.session_state.get("tracker_loaded") != up.file_id:
        import pandas as pd
        old_df = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
        have = {r["id"] for r in tr}
        for r in old_df.to_dict("records"):
            r["id"] = str(r.get("id") or abs(hash(f"{r.get('Company')}{r.get('Role')}{r.get('Date checked', r.get('Date'))}")))
            if r["id"] not in have:
                tr.append(tidy_row(r))
        st.session_state.tracker_loaded = up.file_id
        st.session_state.pop("tracker_editor", None)
        st.rerun()

    if not tr:
        empty("No jobs yet", "Check a job in <b>2 · The job</b> and it shows up here on its own, or add one you applied to above.")
    else:
        import pandas as pd
        applied = [r for r in tr if r["Applied"]]
        heard = [r for r in applied if r["Heard back"] in ("Interview", "Offer", "Rejected")]
        n_int = sum(r["Heard back"] in ("Interview", "Offer") for r in tr)
        n_scam = sum(r["Scam Shield"] == "Likely scam" for r in tr)
        rate = f"{round(100 * len(heard) / len(applied))}%" if applied else "–"
        html(f"""<div class="tiles" style="grid-template-columns:repeat(5,minmax(0,1fr))">
        <div class="tile"><div class="v">{len(tr)}</div><div class="l">jobs saved</div></div>
        <div class="tile"><div class="v">{len(applied)}</div><div class="l">applied</div></div>
        <div class="tile"><div class="v">{rate}</div><div class="l">heard back</div></div>
        <div class="tile"><div class="v">{n_int}</div><div class="l">interviews or offers</div></div>
        <div class="tile hot"><div class="v">{n_scam}</div><div class="l">scams avoided</div></div></div>""")

        due = [(r, days_since(r["Date applied"])) for r in applied if r["Heard back"] == "Not yet"]
        due = [(r, d) for r, d in due if d is not None and d >= 7]
        if due:
            items = "".join(f'<div class="todo"><span>{i}</span><b>{r["Company"] or "This job"}</b>'
                            f'{" · " + r["Role"] if r["Role"] else ""}: applied {d} days ago, no reply yet. '
                            'Send a short, friendly follow-up to the recruiter or the person you contacted.</div>'
                            for i, (r, d) in enumerate(due[:5], 1))
            html(f'<div class="card"><div class="kicker">Time to follow up</div>{items}</div>')

        st.caption("Tick **Applied** and choose **Heard back** right in the table. Your changes save as you go.")
        df = pd.DataFrame(tr).set_index("id")[TRACK_COLS]
        edited = st.data_editor(
            df, use_container_width=True, hide_index=True, num_rows="fixed", key="tracker_editor",
            column_config={
                "Date checked": st.column_config.TextColumn("Checked on", disabled=True),
                "Scam Shield": st.column_config.TextColumn("Scam Shield", disabled=True),
                "Risk %": st.column_config.ProgressColumn("Scam risk", min_value=0, max_value=100, format="%d%%"),
                "Fit %": st.column_config.ProgressColumn("Fit", min_value=0, max_value=100, format="%d%%"),
                "Applied": st.column_config.CheckboxColumn("Applied ✓", help="Tick when you apply"),
                "Date applied": st.column_config.TextColumn("Applied on", help="Filled in for you when you tick Applied (YYYY-MM-DD)"),
                "Heard back": st.column_config.SelectboxColumn("Heard back?", options=REPLIES, required=True,
                                                               help="Not yet, Interview, Offer, Rejected or No reply"),
                "Next step": st.column_config.TextColumn("Next step", help="e.g. Follow up with the recruiter on Friday"),
                "Link": st.column_config.LinkColumn("Link", display_text="open")})
        new = [tidy_row({"id": i, **row}) for i, row in edited.to_dict("index").items()]
        if new != tr:
            st.session_state.tracker = new
        out = pd.DataFrame(st.session_state.tracker)
        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button("⬇  Excel (.xlsx)", (lambda b: (out.to_excel(b, index=False), b.getvalue())[1])(io.BytesIO()),
                           file_name="my_job_applications.xlsx", type="primary", use_container_width=True,
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        d2.download_button("⬇  CSV", out.to_csv(index=False), file_name="my_job_applications.csv", use_container_width=True)

# ---------------------------------------------------------------- profile
with tab_profile:
    prof = st.session_state.profile
    html('<div class="steph"><div class="kicker">Step 1</div><h3>Tell us what you’ve done, once.</h3>'
         '<p>Add your resume, your LinkedIn, or both. This becomes your <b>master profile</b>: everything you’ve done, even '
         'what doesn’t fit on one page. For each job, we pick the parts that matter.</p></div>')

    # ---- three sources, side by side, always on screen (so nothing disappears) ---------------
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            html('<div class="src"><span class="ico">📄</span><b>Your resume</b><span>PDF or Word. We read your jobs, '
                 'projects, skills, education and leadership.</span></div>')
            up = st.file_uploader("Resume", type=["pdf", "docx"], key="resume_file", label_visibility="collapsed")
            if up is not None and st.session_state.get("resume_file_id") != up.file_id:
                parsed = he.parse_resume(he.resume_text_from_file(up.name, up.getvalue()))
                parsed["portfolio"] = st.session_state.profile.get("portfolio", "")
                st.session_state.profile = parsed
                st.session_state.resume_file_id = up.file_id
                st.session_state.checked = False
                st.rerun()
            if up is not None:
                html('<div class="srcok">✓ Read and added to your profile</div>')
    with c2:
        with st.container(border=True):
            html('<div class="src"><span class="ico">🔗</span><b>Your LinkedIn</b><span>LinkedIn → Settings → Data privacy → '
                 'Download your data. Upload the .zip. We never open your messages.</span></div>')
            liz = st.file_uploader("LinkedIn export", type="zip", key="li_zip", label_visibility="collapsed")
            if liz is not None:
                li = he.parse_linkedin_export(liz.getvalue())
                if li["_connections_csv"]:
                    st.session_state.li_connections = li["_connections_csv"]
                if he.profile_is_empty(st.session_state.profile):
                    st.session_state.profile = he.li_to_profile(li)
                    st.session_state.li_applied = liz.file_id
                    st.rerun()
                html('<div class="srcok">✓ Read. See what’s new and what doesn’t match below</div>')
    with c3:
        with st.container(border=True):
            html('<div class="src"><span class="ico">🌐</span><b>Your portfolio</b><span>Optional. GitHub, a personal site or '
                 'Behance. We read your projects from it and add the link to your resume and cover letter.</span></div>')
            pf = st.text_input("Portfolio link", value=prof.get("portfolio", ""), key="portfolio_box",
                               placeholder="yourname.github.io", label_visibility="collapsed")
            if pf.strip() != prof.get("portfolio", ""):
                url = pf.strip().removeprefix("https://").removeprefix("http://").rstrip("/")
                prof["portfolio"] = url
                contact = [c for c in prof.get("contact", []) if not re.search(r"github\.io|portfolio|behance|\.dev\b|vercel|netlify", c)]
                prof["contact"] = contact + ([url] if url else [])
                st.session_state.checked = False
            if prof.get("portfolio"):
                html('<div class="srcok">✓ On your resume header</div>')

    if he.profile_is_empty(st.session_state.profile):
        html('<div class="empty" style="margin-top:6px"><div class="et">Start with your resume or LinkedIn 👆</div>'
             'No resume handy? Try the app with a made-up student first.</div>')
        d1, d2, _ = st.columns([1, 1.2, 2])
        if d1.button("Try a demo student", type="primary"):
            st.session_state.profile = json.loads((ROOT / "profiles" / "sample_profile.json").read_text())
            st.session_state.checked = False
            st.rerun()
        saved = d2.file_uploader("Load a saved profile (.json)", type="json", key="saved_json", label_visibility="collapsed")
        if saved is not None:
            st.session_state.profile = json.loads(saved.getvalue())
            st.rerun()
    else:
        prof = st.session_state.profile
        # LinkedIn: what's new + what doesn't match the resume
        if liz is not None and st.session_state.get("li_applied") != liz.file_id:
            li = he.parse_linkedin_export(liz.getvalue())
            merged, added = he.merge_linkedin(prof, li)
            issues = he.consistency_check(prof, li)
            l1, l2 = st.columns(2)
            with l1:
                html(f"""<div class="card"><div class="kicker">New from LinkedIn</div>
                <div style="margin-top:8px"><b>Projects</b><br>{chips(added['projects'], 'ok')}</div>
                <div style="margin-top:12px"><b>Skills</b><br>{chips(added['skills'][:14] + ([f"+{len(added['skills']) - 14} more"] if len(added['skills']) > 14 else []), 'ok')}</div>
                <div style="margin-top:12px"><b>Certifications</b><br>{chips(added['certifications'], 'ok')}</div></div>""")
                if st.button("Add these to my profile", type="primary"):
                    st.session_state.profile = merged
                    st.session_state.li_applied = liz.file_id
                    st.session_state.checked = False
                    st.rerun()
            with l2:
                rows = "".join(f'<div class="issue"><span class="chip {"bad" if k == "Possible typo" else "mid"}">{k}</span>{m}</div>'
                               for k, m in issues)
                html(f"""<div class="card"><div class="kicker">Resume vs LinkedIn</div>
                <div class="muted" style="margin:4px 0 6px">Recruiters compare the two. Fix these so they match.</div>
                {rows or '<div>Everything matches. Nice!</div>'}</div>""")

        # Portfolio: read the student's own project pages (and public GitHub repos) once per link
        pf_url = prof.get("portfolio", "")
        if pf_url and st.session_state.get("pf_read_for") != pf_url:
            with st.spinner("Reading the projects on your portfolio…"):
                try:
                    st.session_state.pf_found = he.portfolio_projects(pf_url)
                    st.session_state.pf_error = ""
                except Exception as e:
                    st.session_state.pf_found, st.session_state.pf_error = [], str(e)
            st.session_state.pf_read_for = pf_url
        if pf_url and st.session_state.get("pf_read_for") == pf_url:
            fresh = he.new_projects(prof, st.session_state.get("pf_found", []))
            if fresh:
                with st.container(border=True):
                    html(f'<div class="kicker">New from your portfolio</div><div style="margin:4px 0 8px"><b>{len(fresh)} '
                         f'project{"s" if len(fresh) != 1 else ""} on {pf_url} that aren’t in your profile yet.</b> '
                         '<span class="muted">We copy your own titles and descriptions word for word. Adding them doesn’t '
                         'change your resume layout: they become extra choices we can swap in when a job fits them better.</span></div>')
                    titles = [f["title"] for f in fresh]
                    pick = st.multiselect("Projects to add", titles, default=titles, key=f"pf_pick_{pf_url}",
                                          label_visibility="collapsed")
                    with st.expander("See what we found"):
                        for f in fresh:
                            st.markdown(f"**{f['title']}**" + (f" · *{f['tools']}*" if f["tools"] else "") +
                                        "".join(f"\n- {b}" for b in f["bullets"]) + (f"\n\n[open]({f['url']})" if f["url"] else ""))
                    if st.button(f"Add {len(pick)} project{'s' if len(pick) != 1 else ''} to my profile", type="primary",
                                 disabled=not pick, key="pf_add"):
                        prof.setdefault("projects", [])
                        prof["projects"] += [{k: v for k, v in f.items() if k != "source"} for f in fresh if f["title"] in pick]
                        st.session_state.profile = prof
                        st.session_state.checked = False
                        st.rerun()
            elif st.session_state.get("pf_error"):
                html(f'<div class="tip">🌐 We couldn’t open {pf_url} just now, so no projects were read from it. '
                     'Check the link, or add projects by hand below.</div>')

        # ---- the profile ------------------------------------------------------------
        n_exp, n_proj, n_lead = (len(prof.get(k, [])) for k in ("experience", "projects", "leadership"))
        n_lead += sum(len(he.split_skills(v)) for k, v in prof.get("leadership_lines", {}).items()
                      if re.search(r"activit|leadership|involvement|volunteer|club", k, re.I))
        n_sk = len(he.profile_skills(prof))
        html(f"""<div class="me"><div class="av big-av">{''.join(w[0] for w in (prof.get('name') or 'You').split()[:2]).upper()}</div>
        <div style="flex:1;min-width:0"><div class="nf-title" style="margin:0">{prof.get('name') or 'Your name'}</div>
        <div class="muted">{prof.get('degree_short', '')}{' · ' + prof['headline_note'] if prof.get('headline_note') else ''}</div></div>
        <div class="mestats"><div><b>{n_exp}</b>jobs</div><div><b>{n_proj}</b>projects</div><div><b>{n_lead}</b>leadership</div><div><b>{n_sk}</b>skills</div></div></div>""")
        tips = []
        if n_proj < 4:
            tips.append("Add at least 4 projects so we have room to pick the right ones for each job.")
        if prof.get("experience") and sum(any(c.isdigit() for c in b) for e in prof["experience"] for b in e.get("bullets", [])) < 2:
            tips.append("Add numbers to your bullets (records, %, $, time saved). Recruiters skim for them.")
        for t in tips:
            html(f'<div class="tip">💡 {t}</div>')
        cols = st.columns(3)
        for col, (sec, label, ico) in zip(cols, [("experience", "Experience", "💼"), ("projects", "Projects", "🛠️"),
                                                 ("leadership", "Leadership", "🌟")]):
            items = "".join(f'<div class="pitem"><b>{it.get("title", "")}</b><span>{it.get("org") or it.get("tools") or ""}</span></div>'
                            for it in prof.get(sec, []))
            col.markdown(f'<div class="card"><div class="kicker">{ico} {label}</div>{items or "<span class=muted>Nothing yet</span>"}</div>',
                         unsafe_allow_html=True)

        with st.expander("✍️  Add a project, job or club that isn’t on your resume"):
            with st.form("add_item", clear_on_submit=True):
                f1, f2, f3 = st.columns([1, 2, 1])
                kind = f1.selectbox("Type", ["Project", "Experience", "Leadership"])
                title = f2.text_input("Title", placeholder="Customer Churn Model")
                dates = f3.text_input("When", placeholder="Fall 2026")
                f1, f2 = st.columns(2)
                org = f1.text_input("Organization (jobs and clubs)")
                tools = f2.text_input("Tools", placeholder="Python, SQL, Tableau")
                did = st.text_input("1 · What did you do?", placeholder="built a model that predicts which customers will cancel")
                how = st.text_input("2 · With what data or tools?", placeholder="Python and 7,000 telecom customer records")
                result = st.text_input("3 · What happened? (a number helps)", placeholder="catching 78% of customers who left")
                if st.form_submit_button("Add to my profile", type="primary") and title and did:
                    bullets = [he.guided_bullet(did, how, result)]
                    sec = {"Project": "projects", "Experience": "experience", "Leadership": "leadership"}[kind]
                    st.session_state.profile.setdefault(sec, []).append(
                        {"title": title, "org": org, "dates": dates, "tools": tools, "bullets": bullets})
                    st.session_state.checked = False
                    st.success(f"Added: {bullets[0]}")
        with st.expander("More: edit as text, save your profile, or start over"):
            txt = st.text_area("Profile", json.dumps(prof, indent=2), height=260)
            e1, e2, e3 = st.columns(3)
            if e1.button("Save changes"):
                try:
                    st.session_state.profile = json.loads(txt)
                    st.success("Saved.")
                except json.JSONDecodeError as e:
                    st.error(f"That isn't valid: {e}")
            e2.download_button("Download my profile", json.dumps(prof, indent=2), file_name="my_wegotyourback_profile.json")
            if e3.button("Start over"):
                for k in ("resume_file_id", "li_applied", "analysis", "scam", "letter"):
                    st.session_state.pop(k, None)
                st.session_state.profile = copy.deepcopy(he.EMPTY_PROFILE)
                st.session_state.checked = False
                st.rerun()
        html('<div class="tip">👉 Looks right? Go to <b>2 · The job</b> and paste a job you like.</div>')


# ---------------------------------------------------------------- hero (drawn last, so the console shows live status)
def hero_html() -> str:
    prof = st.session_state.profile
    first = (prof.get("name") or "there").split()[0]
    n_items = sum(len(prof.get(k, [])) for k in ("experience", "projects", "leadership"))
    lines = [f'<div class="row"><span><span class="k">load</span> profile</span><span class="cok">✓ {n_items} items</span></div>' if n_items else
             '<div class="row"><span><span class="k">load</span> profile</span><span class="cdim">waiting for your resume…</span></div>']
    if st.session_state.get("checked"):
        v = st.session_state.get("scam", {}).get("verdict", "")
        cls = {"Looks genuine": "cok", "Be careful": "cwarn", "Likely scam": "cbad"}.get(v, "cdim")
        co = st.session_state.get("job_company") or "this job"
        lines.append(f'<div class="row"><span><span class="k">check</span> <span class="s">"{co[:30]}"</span></span><span class="{cls}">{v}</span></div>')
        an = st.session_state.get("analysis")
        if an and v != "Likely scam":
            lines.append(f'<div class="row"><span><span class="k">match</span> skills</span><span class="cok">{an["match"]}%</span></div>')
            lines.append(f'<div class="row"><span><span class="k">build</span> resume</span><span class="cok">1 page · honest</span></div>')
            lines.append('<div class="row"><span><span class="k">find</span> people</span><span class="cok">ready</span></div>')
    else:
        lines.append('<div class="row"><span><span class="k">check</span> job</span><span class="cdim">waiting for a job…</span></div>')
    return f"""<div class="hero"><div>
<div class="brandrow"><div class="mark">{LOGO}</div><b>WE<em>got</em>your<em>Back</em></b></div>
<div class="hello"><span class="wave">👋</span> Hi {first}, let’s find jobs worth your time.</div>
<h1>Your job search,<br><span class="hl">finally on your side.</span></h1>
<p class="lead">Check if a job is <span class="ul">real</span>, get a <span class="ul">one-page resume</span> made for it, \
and find the <span class="ul">people</span> who can refer you. Honest, every time.</p>
<div class="status"><span class="on">Scam Shield on</span><span>No invented skills</span><span>1-page US resumes</span></div></div>
<div class="console"><div class="bar"><i></i><i></i><i></i><span>wegotyourback ~ live</span></div>
<div class="body"><div class="c"># what we've done for you so far</div>{''.join(lines)}
<div style="margin-top:8px"><span class="f">next</span>(<span class="s">"{'add your resume in tab 1' if not n_items else ('paste a job in tab 2' if not st.session_state.get('checked') else 'open tabs 3, 4, 5')}"</span>)<span class="caret"></span></div></div></div></div>"""


with hero_slot:
    html(hero_html())

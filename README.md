<img src="assets/logo.png" width="72" align="left" style="margin-right:12px">

# WEgotyourBack
**Your job search, finally on your side.**

**Kashish Kamble** · Applied Machine Learning project · Brandeis International Business School · Fall 2026

A job-search copilot for students, built in Python with scikit-learn and Streamlit. Paste any job posting and in seconds you know:
- **Is it real?** A machine-learning *Scam Shield* checks it, with every reason explained in plain words.
- **Do I fit?** It shows your skill match for the job.
- **What do I send?** It builds a **one-page resume and a cover letter tailored to the job, with no invented skills.**
- **Who do I contact?** It shows the people at the company to reach out to for a referral.

> **Try it:** run it locally in 5 minutes (below), or deploy your own free copy on Streamlit Community Cloud with the steps in [Share a live link](#share-a-live-link-free-about-10-minutes).

![WEgotyourBack home screen](screens/1_profile.png)

## Results at a glance

| What we measured | Result |
|---|---|
| **Scam Shield** on 3,174 job ads it never saw (143 fake) | Catches **80%** of fakes with **91% precision** (F1 **0.85**, ROC-AUC **0.98**). A simple keyword rule only reaches F1 0.17 |
| False alarms on real ads in that test | **11 of 3,031** real ads flagged (0.4%) |
| 10 polished, AI-written fake postings (fake check, reshipping, money mule, training fee, mystery shopper, crypto…) | **10 / 10** flagged *Likely scam* |
| Fake "pay for your OPT paperwork" posting | *Likely scam*, **99%** risk, 9 red flags explained |
| **Job-type model** (19 job functions, 1,821 unseen ads) | **77%** accuracy, vs 19% for always guessing the most common type |
| Tailored resumes on 6 postings (demo student) | All **one page**, all pass the **honesty check** (no skill the student doesn't have) |
| Automated tests | **22 / 22 pass** |

---

## What it does, step by step

| Step | What it does |
|---|---|
| **1 · You** | Builds a master profile from your **resume (PDF/Word)** and/or your **LinkedIn data export**, then checks that your resume and LinkedIn tell the same story |
| **2 · The job** | Reads a **job link** or pasted posting. **Scam Shield** says if it looks genuine, gives your **skill match**, and shows **visa sponsorship**: what the posting says, plus links to the company's past H-1B filings |
| **3 · Your resume** | Your own resume, kept as you wrote it (experience, leadership and education untouched), with the best projects for this job and its keywords. One page, **nothing invented**. Edit every line, then download **Word or PDF** in one of 4 US templates (Original, Harvard Classic, Modern, Compact). A *Why this version is your best fit* box explains the choices, and keywords are highlighted (yellow = already yours, pink = added) |
| **4 · Cover letter** | A full (~300-word), honest letter from your real experience and projects. Edit it, then download **Word or PDF** |
| **5 · Who to contact** | Who to reach out to for a referral, then send in 2 clicks: copy the note and open their LinkedIn. The app never messages anyone for you |
| **6 · My applications** | Every job you check is saved automatically (company, role, scam verdict, fit, sponsorship). Tick **Applied**, pick **Heard back?**, and add jobs you applied to elsewhere. After 7 days with no reply, it reminds you to follow up. Download as Excel or CSV and upload it next time to continue |

![Scam check](screens/2_scam_check.png)

---

## How the machine learning works (plain English)

- **Scam Shield:** each ad becomes weighted words and two-word phrases (TF-IDF), and a logistic regression learns which wording shows up in fake ads. It was trained on the public *Employment Scam Aegean Dataset* (17,880 ads, about 5% fake).
  - **Duplicates are removed before the train/test split.** 2,013 duplicate ads would otherwise have inflated the test score.
  - **The 0.61 threshold is chosen by cross-validation on training data only,** so the test set stays fair.
- **Red-flag rules on top of the model:** the dataset is from 2012–2014, so today's scams aren't in it. Explainable rules catch the newer patterns: fees, chat-app interviews, free email addresses, "no interview needed", payments tied to OPT or a visa, crypto and gift cards, SSN requests, urgency, and vague "placement" listings. Each flag comes with a one-line reason ("Fake checks bounce days later, after you've sent real money back").
- **Trust signals** (a salary range, the company's own careers site, a company description) lower the model's part of the risk score. Red flags always count in full.
- **Job-type model:** the same approach predicts the job function across 19 types.
- **Skill match:** a dictionary of 55 analytics and business skills, each with its spelling variants ("PowerBI", "Power BI"). Match = the job's skills you have ÷ all the job's skills.
- **Project picker:** text similarity (TF-IDF cosine) plus the job skills a project shows. Domain skills (healthcare, supply chain, marketing) count 3×, and methods count 2×.
- **Honesty check:** every skill on the tailored resume and cover letter must already be in your profile. Skills the job wants that you don't have are listed as *keywords not on your resume*, never added.
- **One page, always:** it tries layouts from richest to leanest, renders each one, and keeps the first that fits on one page.

![Tailored resume](screens/3_resume.png)

## Resume tailoring results

On the demo student in `profiles/sample_profile.json`. Every resume is one page and passes the honesty check. Re-create these with `python examples/make_examples.py`. The files are in [`examples/`](examples).

| Job posting | Skill match | Keyword match: generic → tailored |
|---|---|---|
| Healthcare data analyst (sample) | 82% | 64% → **73%** |
| Marketing analyst (sample) | 67% | 44% → **67%** |
| Dana-Farber BI analyst (real) | 75% | 38% → **50%** |
| BI analyst (sample) | 69% | 69% → **69%** |
| Supply chain analyst (sample) | 75% | 69% → **69%** |
| Recorded Future BI analyst (real) | 57% | 57% → **57%** |

The gains are modest on purpose: the resume keeps a normal skills section, and a keyword is only added when the skill already shows in the student's own bullets.

## What we tested, found and fixed

1. **Duplicate ads inflated the score.** 2,013 copies were in the data, so we removed them before splitting.
2. **The data is old (2012–2014).** The model alone gave our OPT-fee scam only 31%. We added explainable red-flag rules, and it now scores 99%.
3. **A real job was flagged.** The model learned "000" (as in $68,000) as a scam word. Trust signals fixed it.
4. **The rewriter broke grammar** ("Trained an predictive modeling model"). Bullets now only get spelling fixes.
5. **The honesty check caught our own bug:** the skills line echoed "demand forecasting", which the student didn't have. Echoed job wording is now only used when every skill inside it is already theirs.
6. **Generic tools outweighed domain experience,** so domain skills now count 3×.
7. **Resumes ran to 2 pages,** so we added the render-and-fit step.
8. **"R" matched every r.** Whole-word matching lowered our own scores to honest numbers.
9. **Real postings showed inflated 100% matches.** We added BI skills (DOMO, data modeling, requirements gathering…). A placement-style listing passed as genuine, so we added vague-posting and placement flags.
10. **Networking misread teams.** "Health score" in a customer-success job looked like healthcare, so team detection now reads the job title first.
11. **The LinkedIn import added duplicates and paired the wrong roles.** We added stem-based duplicate detection and compare roles at the same company first.
12. **The honesty check raised a false alarm.** Adding "data quality checks" to the skills line also matched *data cleaning*, which the student hadn't claimed. The phrase is now "data validation".

## Privacy by design

- **No scraping.** It never scrapes LinkedIn, looks up strangers or guesses email addresses.
- **Limited LinkedIn import.** The importer reads only Positions, Projects, Skills, Education, Certifications, Connections and Profile. **Messages are never opened.**
- **Nothing kept.** Everything runs locally, and nothing is stored after you close the app. You download your own profile as JSON.
- **Made-up demo data.** The demo student, connections and LinkedIn export in `profiles/` are invented.

## Limits

- **Old training data.** The scam data is from 2012–2014. The rules cover newer patterns but need updating as scams change.
- **Wording only.** Scam Shield reads the posting, not the company. A fake that copies a real company's ad word for word is only caught by checking the company's own careers site. That's why the app shows one-click checks (LinkedIn page, web search, scam reports, Glassdoor).
- **Our own keyword score.** It's similar in spirit to Jobscan, but real applicant-tracking systems differ by employer.
- **Analytics and business roles only.** New fields need new entries in the skill dictionary.
- **Some sites block reading.** LinkedIn and Indeed block automatic reading of job pages, so for those you paste the job text.
- **Less LinkedIn data.** Since December 2026, LinkedIn's data download no longer includes connections' companies or titles. The app uses searches in your own LinkedIn account instead, and never scrapes to fill the gap.

---

## Run it (5 minutes)

You need **Python 3.11 or newer**, because the saved models use scikit-learn 1.9.1.

```bash
cd WEgotyourBack
python3.12 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py
```

It opens at http://localhost:8501. The trained models are included, so there's nothing to train first. On a Mac with conda, you can also double-click **Start WEgotyourBack.command** (the first time: right-click → Open).

### Try it in 60 seconds
1. Tab **1 · You**: click **Try a demo student** (or upload your own resume).
2. Tab **2 · The job**: pick the **Opt Scam** sample, then **Check this job** → *Likely scam*, with every red flag explained.
3. Pick **Healthcare Analyst** and check it → *Looks genuine*, 82% skill match.
4. Tab **3 · Your resume**: keyword match goes from 64% to 73%, the resume is one page, and it passes the honesty check.
5. Tabs **4** and **5**: the cover letter, and the people to contact (upload `profiles/sample_connections.csv`).

**Run the tests:** `python tests/test_engine.py` runs 22 checks, including a round trip that writes a PDF and a Word resume, reads them back, and compares them.

**Retrain the models** (about 1 minute): `python train_models.py`. This rewrites `models/` and `reports/metrics.json`.

## Share a live link (free, about 10 minutes)

1. Go to **share.streamlit.io**, sign in with GitHub, and click **Create app → Deploy a public app from GitHub**.
2. Choose this repository, branch `main`, main file `app.py`.
3. Open **Advanced settings**, pick **Python 3.12**, and click **Deploy**.
4. You get a link like `https://wegotyourback.streamlit.app`. A built-in fake job page for testing the link reader is at `/app/static/fake_job.html`.

---

## Project structure
```
WEgotyourBack/
├── app.py                 Streamlit app (6 tabs)
├── hire_engine.py         Scam check, matching, resume and cover letter, import, networking
├── train_models.py        Trains and evaluates both models
├── requirements.txt
├── .streamlit/config.toml Theme and colors
├── assets/                Logo, theme and bundled fonts (Open Font License)
├── data/                  fake_job_postings.csv.gz (training data, compressed)
├── models/                scam_model.joblib, function_model.joblib
├── reports/metrics.json   All model test scores
├── profiles/              Made-up demo student, demo connections, demo LinkedIn export
├── sample_jobs/           6 demo postings (2 scams, 4 genuine)
├── real_tests/            3 real postings and their results
├── examples/              Generated resumes and cover letters (PDF/DOCX)
├── screens/               App screenshots
├── static/                A fake job page for testing the link reader
└── tests/                 22 automated checks, plus 10 polished fake and several genuine postings
```

**Data source:** Employment Scam Aegean Dataset (EMSCAD), University of the Aegean, public for research.
**Built with:** Python, scikit-learn, Streamlit, pandas, python-docx, ReportLab, pypdf, BeautifulSoup.

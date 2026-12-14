# Example outputs

Made by running the current engine on real and sample postings. Re-create them with `python examples/make_examples.py`.

| Job | Profile | Scam Shield | Skill match | Keywords before → after | Pages | Honesty | Files |
|---|---|---|---|---|---|---|---|
| bi analyst sample | sample student | Looks genuine (1%) | 69% | 69% → 69% | 1 | Passed | `sample_student__bi_analyst_sample_resume.pdf/.docx`, `sample_student__bi_analyst_sample_cover_letter.pdf/.docx` |
| dana farber bi | sample student | Looks genuine (7%) | 75% | 38% → 50% | 1 | Passed | `sample_student__dana_farber_bi_resume.pdf/.docx`, `sample_student__dana_farber_bi_cover_letter.pdf/.docx` |
| recorded future bi | sample student | Looks genuine (2%) | 57% | 57% → 57% | 1 | Passed | `sample_student__recorded_future_bi_resume.pdf/.docx`, `sample_student__recorded_future_bi_cover_letter.pdf/.docx` |
| healthcare analyst sample | sample student | Looks genuine (3%) | 82% | 64% → 73% | 1 | Passed | `sample_student__healthcare_analyst_sample_resume.pdf/.docx`, `sample_student__healthcare_analyst_sample_cover_letter.pdf/.docx` |

## Scam Shield on the fake OPT posting (`sample_jobs/1_opt_scam.txt`)

**Likely scam**, risk 99%. Red flags found:

- Asks you to pay money before or to start the job
- Moves contact or interviews to a chat app
- Uses a free personal email address, not a company domain
- Promises a job without a real interview
- Ties a payment or guarantee to your visa or work authorization
- Charges a fee (training, registration or placement)
- Pressure or urgency language
- Pay of $40/hour for easy or entry-level work is too good to be true
- No specific requirements or qualifications listed

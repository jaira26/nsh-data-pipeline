# Usability check (owner 4)

Owner: Het Prajapati · final task assigner v3, owner 4 task 6: "Usability check with 5 people: ≥ 80% of tasks
completed unaided; results in the README" · Decision: row 197 in [decisions.md](decisions.md).

Files:
- this page: protocol, the facilitator's script, tasks, scoring
- [usability/handout.md](usability/handout.md): the participant's task sheet, with no hints
- [usability/results.csv](usability/results.csv): one row per participant and task, to fill in during sessions

## Pass rule

- 5 participants × 8 tasks = 40 attempts. **The check passes when at least 32 of the 40 attempts (80%) are
  completed unaided.**
- Even when the check passes, a task completed unaided by 3 or fewer of the 5 people is a design problem. Its fix
  (or the reason for not fixing it) goes into the results.

## Participants

- 5 people who are not on the team and have not seen the app. Mix backgrounds: ideally 2 who use spreadsheets or
  BI tools at work (the analyst the app is built for) and 3 others.
- Refer to them as P1–P5 only. No names, emails or other personal details go into the repo or the README.
- Tell them that no personal data is needed: every email they type is `test@example.com`.

## Setup

Use one laptop that the facilitator controls; the participant uses it during the session.

| | A. Live app (recommended) | B. Local app (fallback) |
|---|---|---|
| What runs | `arp-ui` on Cloud Run with the fine-tuned model (decision 192), as in the demo | the app and API on the laptop with the base 1.5B model, as in [evidence/product.md](evidence/product.md#reproduce) |
| Open it | `gcloud run services proxy arp-ui --region us-east1 --project nsh-capstone-hiral`, then `http://localhost:8080`. The facilitator's Google account needs `run.invoker` on `arp-ui` (Hiral adds it with `INVOKERS`) | `ARP_API_URL=http://localhost:8090 streamlit run src/nsh_pipeline/ui/app.py` |
| Reset between people | open a new private window (Recent is kept per browser session); delete the saved recipe in All reports | the same, or delete the run folder's `data/api/reports.json` |

**Before the first session:**
- The app opens. "Monthly MLR report" answers `ok`. "Which ticket priority has the highest SLA breach rate?"
  answers `ok`. Try one other wording for it too.
- The Excel export downloads in this browser. A schedule saves and shows its next run.
- No saved recipes are left over, the downloads folder is empty, the browser zoom is 100%, and the theme is light.
- Print the [handout](usability/handout.md), or open it on a second screen. Have the [results sheet](usability/results.csv) and a timer ready.

## Session (20–25 minutes)

1. **Introduction** (2 min). Read this out:
   > Thanks for helping. We're testing the app, not you: if something is hard, that's the app's fault and it's
   > exactly what we need to know. Please think aloud: say what you're looking for and what you expect to happen.
   > I can't help during the tasks, but you can stop at any time. Nothing you type needs to be personal; for any
   > email address, use test@example.com. I'll take notes; nothing that identifies you is kept.

   If you want a screen recording (for example for the video), ask for consent and note it. Without consent, don't
   record.
2. **First look** (1 min, not scored). Ask: "Without clicking, what do you think this app does?" Note the answer.
3. **The 8 tasks** (about 15 min). Give one task at a time from the handout and start the timer. Stop when the
   participant says they are done, gives up, or reaches 3 minutes.
4. **After each task** (optional, recommended): "How easy was that, from 1 (very hard) to 7 (very easy)?"
5. **Closing questions** (3 min): What was the most confusing part? Would you trust these numbers enough to send
   them to a client, and why or why not? What did you expect to find that wasn't there?

**During tasks you may say only:** "What are you looking for?", "What would you try next?", "Please read the task
again." Anything that names a button, a place on the screen or a next step, or that confirms an answer before
the participant says they're done, counts as help.

## Tasks

The participant sees only the task text ([handout](usability/handout.md)). The success column is for the
facilitator.

| # | Task (as the participant reads it) | Success when | Covers |
|---|---|---|---|
| T1 | Open the monthly MLR report for the first half of 2025. | The MLR report is on screen (KPI tiles, chart and table), by any route: a report card, a suggestion or typing it | starting from a report type |
| T2 | Find out which ticket priority has the highest SLA breach rate. | They ask in their own words and name the priority that is highest in the report they got (on data-v2.0: Medium, 63%) | asking in plain English; reading a chart or table |
| T3 | Show the database query the app ran for that answer, and copy it. | They open "Reasoning & generated query" and press **Copy SQL** | seeing the SQL |
| T4 | Go back to the MLR report. Which data was it calculated from, and does the app warn you about anything in it? | They name `pmpm_monthly` (from Data sources or the reasoning) and mention the warning that the last 30 days are provisional. Reopening from Recent or asking again both count; note which | provenance and data warnings |
| T5 | Find how this platform defines "medical loss ratio". | They find "claims paid divided by premium" under Defined metrics or Glossary terms, or the formula in the reasoning | the semantic layer |
| T6 | Download the MLR report as an Excel file. | An `.xlsx` file is downloaded | export |
| T7 | Save the MLR report so you can find it again later, and name it "My MLR report". | "My MLR report" appears under Saved recipes | saving a report |
| T8 | Have that saved report emailed to test@example.com every Monday at 07:00 UTC. When will the next email go out? | The schedule is confirmed and they read the next run time (on the recipe card or in the schedule dialog) | scheduling |

Not scored, if there is time: rate a report with the thumbs, and (local app only) use "View as" to see a broker's
view of the same report.

## Scoring

Fill in one row of [results.csv](usability/results.csv) per participant and task:

| Column | Values |
|---|---|
| `background` | for example "analyst, uses Excel daily" or "student, no BI tools", never a name |
| `setup` | `live` or `local`, and the model version shown in the trust panel |
| `outcome` | `S` = completed unaided · `A` = completed after help · `F` = failed, gave up, wrong answer or over 3 minutes |
| `seconds` | time until they said they were done (or 180 for a timeout) |
| `ease` | 1–7 from the question after the task, or empty |
| `path` | how they did it, in a few words (for example "Recent → trust panel") |
| `notes` | what confused them, errors, a short quote |

Only `S` counts towards the 80%. Count the totals with:

```bash
python - <<'EOF'
import csv
rows = [r for r in csv.DictReader(open("docs/usability/results.csv")) if r["outcome"]]
unaided = sum(r["outcome"] == "S" for r in rows)
print(f"overall: {unaided}/{len(rows)} unaided = {unaided / len(rows):.0%} (pass: >= 80% of 40)")
for task in sorted({r["task"] for r in rows}):
    done = [r for r in rows if r["task"] == task]
    s = sum(r["outcome"] == "S" for r in done)
    print(f"{task}: {s}/{len(done)} unaided" + ("  <- design problem" if s <= 3 and len(done) == 5 else ""))
EOF
```

## Results for the README

When the five sessions are done, add a "Usability check" section to the README with:

1. The date, the setup (live or local, and the model version) and who the participants were (P1–P5 and their
   background, nothing that identifies them).
2. A table with one row per task, columns P1–P5 (S / A / F), and the task's unaided rate. The last row is the overall
   rate and whether it passes.
3. The tasks completed unaided by 3 or fewer people, each with what went wrong and the fix (or why it isn't fixed).
4. Two or three quotes from the closing questions, if they say something useful.

Keep `results.csv` in the repo next to this page as the raw data.

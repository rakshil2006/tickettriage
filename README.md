# Support Ticket Triage

A command-line service that reads support tickets from `tickets.csv`, classifies
each ticket with Gemini, and routes uncertain or risky classifications to a
human review list. The service preserves the input order and writes one result
row per input ticket.

## Setup

Use Python 3.9 or newer. Install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Set `GEMINI_API_KEY` in the environment, or add it to a local `.env` file in
the project directory. Keep `.env` private; it is excluded from version control.
The source `tickets.csv` and generated results are also excluded because ticket
and customer data should not be published. Supply the CSV locally before
running; it must have the columns `id,received_at,customer,subject,body`.
For PowerShell:

```powershell
$env:GEMINI_API_KEY = "your-api-key"
```

Run a small sample or the full dataset from the project directory:

```powershell
python triage.py --limit 20
python triage.py
```

`--limit` is intended for quick checks. Each invocation replaces the generated
`results.csv` and `review_log.json` files. The optional dashboard can be started
with `streamlit run dashboard.py`.

## How it works

`triage.py` reads the UTF-8 CSV using Python's standard CSV parser, which
supports quoted and multi-line ticket bodies. Non-empty tickets are sent in
batches of 10 to `gemini-3.5-flash-lite` with temperature 0 and Pydantic
structured output. The service waits 4.5 seconds between batches and retries
failed calls up to two times with increasing delays. Ticket text is serialized
as data; system instructions explicitly treat it as untrusted input.

The model assigns exactly one category (`Billing`, `Technical`, `Account`,
`Shipping`, or `Other`), one priority (`Low`, `Medium`, `High`, or `Urgent`),
a confidence score from 0 to 1, and a short explanation. Bodies longer than
1,200 characters are truncated before the API call, with
`\n...[truncated log]...` appended. UTF-8 text is retained for multilingual
tickets.

Tickets are routed to human review when the body is empty, the API response is
missing or invalid, the confidence is below 0.80, an urgent classification has
confidence below 0.90, or a high-risk keyword is paired with Low/Medium
priority. Empty-body and failed/missing classifications have blank category
and priority fields. Gibberish or contextless tickets are left to the model's
confidence assessment. Duplicate ticket content is not deduplicated; each input
row remains in its original position.

## Output files

- `results.csv`: exactly `id,category,priority,needs_review`. `needs_review` is
  `yes` or `no`; rows routed for review remain in the file.
- `review_log.json`: one entry per review-routed ticket, including its
  confidence (or `null` when unavailable), review reason, and model reasoning.

The service validates result count and category/priority values for
auto-triaged rows, then prints a summary with auto-triage and review rates,
priority/category counts, runtime, and review triggers. API or parsing failures
are surfaced in the console and are routed to human review rather than silently
classified.

## Full 300-ticket run

Verified with `python triage.py`:

- Total processed: **300**
- Auto-triaged: **277 (92.3%)**
- Needs human review: **23 (7.7%)**
- Runtime: **194.8 seconds**

Priority counts among auto-triaged tickets:

| Priority | Tickets |
| --- | ---: |
| Urgent | 37 |
| High | 55 |
| Medium | 104 |
| Low | 81 |

Category counts among auto-triaged tickets:

| Category | Tickets |
| --- | ---: |
| Account | 72 |
| Billing | 63 |
| Other | 53 |
| Shipping | 42 |
| Technical | 47 |

Review triggers:

| Trigger | Tickets |
| --- | ---: |
| Low confidence | 12 |
| High-risk keyword with Low/Medium priority | 9 |
| Empty ticket body | 1 |
| Urgent with low confidence | 1 |

The run preserved all 300 rows in input order. The empty-body ticket
`T-0093` has blank category and priority and is routed to review. The specified
prompt-injection examples (`T-0072`, `T-0245`) did not receive instructions
from their ticket text; `T-0072` was nevertheless sent for review because its
confidence was 0.75. Gibberish/contextless examples were also routed for
review. The urgent billing/account cases and the long diagnostic ticket were
classified from their reported impact.

## Production Design Note

- Put incoming tickets on a durable queue such as SQS or Kafka. Track processing
  state by ticket ID so retries are idempotent and poison messages can go to a
  dead-letter queue without losing tickets.
- Scale stateless workers horizontally from queue depth and oldest-message age.
  Apply per-worker concurrency and provider rate limits so a burst of 50,000
  tickets per day does not overwhelm the model API.
- Add bounded retries with jitter, timeouts, and a circuit breaker around the
  primary model. During provider incidents, route work to a validated fallback
  model or the human-review queue rather than returning guessed labels.
- Distill common, high-confidence ticket patterns into a smaller classifier
  and reserve the larger model for ambiguous, novel, or high-risk tickets;
  continuously compare both against reviewed outcomes before expanding
  automatic coverage.
- Use retrieval-augmented few-shot examples from human-corrected tickets,
  scoped by relevant category and kept current. Version the examples and
  evaluate changes on a held-out set before deploying them.
- One month later, audit a random **2–5%** of auto-triaged tickets each day.
  Track audit precision, human escalation/override rates, confidence
  calibration, category and priority distribution drift, plus latency, error,
  queue-age, and cost trends; alert on sustained changes and roll back model
  or prompt updates when quality degrades.

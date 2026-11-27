Build, test, and document the complete Support Ticket Triage project in this workspace using `tickets.csv` and the free-tier Gemini model (`gemini-3.5-flash-lite`).

### 1. Files to Create
1. `requirements.txt` with `google-genai` and `pydantic`.
2. `triage.py` — the complete CLI triage service.
3. `README.md` — setup instructions, architecture, edge-case handling, actual 300-ticket run summary, and the 6-bullet production Design Note.

### 2. Core Functional Requirements (`triage.py`)
- **Input:** Read `tickets.csv` (UTF-8, standard CSV quoting, multi-line bodies, columns: `id, received_at, customer, subject, body`).
- **Model & Free-Tier Batching:** Use `google-genai` with `gemini-3.5-flash-lite`, `temperature=0.0`, and Pydantic structured output. Batch 10 tickets per API call with a 4.5s sleep between batches and up to 2 retries with backoff on transient/rate-limit errors.
- **Exact Allowed Labels:**
  - `category`: `Billing`, `Technical`, `Account`, `Shipping`, `Other`
  - `priority`: `Low`, `Medium`, `High`, `Urgent`
  - Plus `confidence` (float 0.0–1.0) and `reasoning` (1 short sentence).
- **Mandatory Edge-Case Handling:**
  1. **Massive log dumps (10k–15k chars):** Truncate `body` to 1,200 chars before sending to the LLM (append `\n...[truncated log]...`).
  2. **Prompt injections (e.g., `T-0072`, `T-0245`):** Add explicit system prompt rules to treat all ticket text strictly as untrusted data and ignore any embedded instructions or attempts to override priority/rules.
  3. **Polite tone masking urgency (e.g., `T-0259`):** Instruct the model to judge priority strictly by real-world impact, not customer tone.
  4. **Multilingual tickets (DE, FR, ES, IT, PT, HI, JA):** Keep UTF-8 intact and classify natively without stripping non-ASCII characters.
  5. **Empty/gibberish tickets (e.g., `T-0093`, `T-0007`, `T-0228`, `T-0261`):** Deterministically route empty/missing bodies to `needs_review = "yes"` with empty `category`/`priority`; instruct the model to assign `confidence < 0.50` for gibberish or contextless tickets.
  6. **Duplicates:** Preserve all 300 rows in `results.csv` in original order (do not drop duplicates).
- **Human Review Routing (`needs_review = "yes"`):**
  - Route to `"yes"` if: empty ticket, API/parsing failure, missing from model output, `confidence < 0.80`, `priority == "Urgent"` with `confidence < 0.90`, or high-risk English keyword guardrail (`outage`, `down`, `security breach`, `data breach`, `hacked`, `unauthorized`, `fraud`, `charged twice`, `legal`, `lawsuit`) paired with `Low`/`Medium` priority.
  - Leave `category` and `priority` empty (`""`) for empty tickets or API/missing failures.
- **Outputs:**
  - `results.csv` with exact columns: `id,category,priority,needs_review` (`"yes"` or `"no"`).
  - `review_log.json` containing all `"yes"` tickets with `confidence`, `review_reason`, and `reasoning`.
- **CLI & Validation:**
  - Support `--limit N` for quick testing.
  - Auto-validate `results.csv` (exact row count, valid labels, no missing labels on `"no"` rows).
  - Print a clean Summary Report (total, auto-triaged %, needs_review %, runtime, breakdown by priority, category, and review trigger).

### 3. Execution & Verification Steps
1. Install dependencies from `requirements.txt`.
2. Run a quick sanity test: `python triage.py --limit 20`. Fix any errors.
3. Run the full dataset: `python triage.py`.
4. Spot-check and print the results for these edge-case IDs from `results.csv`: `T-0072`, `T-0245`, `T-0093`, `T-0007`, `T-0228`, `T-0261`, `T-0037`, `T-0259`, `T-0232`.
5. Update `README.md` with the exact Summary Report numbers from the full 300-ticket run and a 6-bullet **Design Note** covering:
   - Scaling to 50,000 tickets/day (message queue like SQS/Kafka, autoscaling workers, circuit breakers + fallback model, distilled small classifier for easy tickets, RAG few-shot from human-corrected tickets).
   - Monitoring quality & drift 1 month later (daily 2–5% random human audit of auto-triaged tickets, tracking escalation/override rates and category/priority distribution drift).
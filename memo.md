# Halden Credit — Complaint Desk Triage
## Project Decision Memo

### Situation

Halden Credit needs to route incoming customer complaints to the correct specialist desk. Incorrect routing creates unnecessary queue transfers, increases handling time and can delay customer resolution. The training dataset contains 20,000 complaints across eight desks and is highly imbalanced: Credit reporting represents 60.43% of records. Therefore, a majority-desk baseline achieves 60.43% accuracy, making accuracy alone insufficient to assess routing quality.

### What I built

I developed and evaluated two complaint-routing approaches:

- **Classical ML:** TF-IDF with Logistic Regression, trained using an 80/20 stratified split.
- **LLM router:** Google Gemini using a structured prompt with eight permitted desk labels.

Both approaches were compared on the same frozen 40-complaint evaluation dataset. I also examined routing errors, logged experiments and metrics in MLflow, and refined the Gemini prompt to address ambiguity between Debt collection and Credit reporting.

### Results

The classical model achieved 85.95% accuracy and 71.76% macro-F1 on its separate 4,000-record held-out test set.

On the common 40-complaint evaluation set:

| Metric | Classical ML | Gemini |
|---|---:|---:|
| Accuracy | 70.00% | 82.50% |
| Macro-F1 | 68.45% | 81.85% |
| Misroutes per 1,000 | 300 | 175 |

Gemini made 7 incorrect routing decisions compared with 12 for the classical model. Its stronger macro-F1 also suggests more balanced performance across desks on this small evaluation sample.

### What I would deploy

I would select Gemini for a controlled pilot, with human review before routing is finalized. Its results on the common evaluation set are stronger than the classical baseline. I would not enable fully autonomous routing yet.

I would reconsider this choice if a larger, representative evaluation showed Gemini performing below the classical model or exceeding 300 misroutes per 1,000 complaints.

### Risks

The evaluation set contains only 40 complaints, so the observed performance may not generalize to production traffic. The imbalanced training data also makes smaller desks harder to classify reliably.

The classical model particularly struggles with less-represented categories such as Other lending and Vehicle loan. Gemini also made mistakes involving overlapping complaint topics, especially Debt collection and Credit reporting. These errors could send customers to the wrong specialists and delay resolution.

Prompt refinement improved the handling of one identified failure case, but a single corrected example does not establish general improvement.

### What I would monitor

I would review the following weekly:

- Accuracy, macro-F1 and misroutes per 1,000, using human-verified outcomes.
- Routing performance and recall for each of the eight desks.
- Complaint volume and changes in desk distribution.
- Human overrides, escalations and repeated routing transfers.
- Gemini API errors, invalid responses, latency and operating cost.
- New ambiguous complaint patterns and prompt-related failures.

I would use these findings to decide whether the pilot is safe to expand, requires prompt or model changes, or should revert to human-led routing.
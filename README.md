# Halden Credit — Complaint Desk Triage

## 1. Project Overview

This project builds a complaint-routing system for Halden Credit. Its purpose is to classify incoming customer complaints into one of eight specialist desks.

The project compares two routing approaches:

1. **Classical ML:** TF-IDF vectorization with Logistic Regression.
2. **LLM-based routing:** Google Gemini using a structured classification prompt.

The evaluation also examines routing errors, class imbalance, prompt weaknesses, and the use of improved prompt instructions.

## 2. Routing Categories

The system supports eight desks:

- Credit reporting
- Debt collection
- Cards
- Bank and transfers
- Mortgage
- Student loan
- Vehicle loan
- Other lending

## 3. Project Structure

```text
halden-credit/
│
├── data/
│   ├── halden_sample.csv
│   ├── eval_pool.csv
│   ├── eval40.csv
│   └── drift_window.csv
│
├── outputs/
│   ├── gemini_eval40_results.csv
│   ├── c4_complaint_level_comparison.csv
│   ├── c4_router_comparison.csv
│   ├── c5_original_prompt.txt
│   ├── c5_corrected_prompt.txt
│   └── c5_corrected_response.txt
│
├── main.py
├── data_inspection.py
├── make_eval40.py
├── requirements.txt
├── README.md
├── memo.md
├── mlflow.db
├── mlruns/
└── .gitignore
```

Additional MLflow artifact directories may be generated during execution.

## 4. Environment Setup

### Prerequisites

- Python 3.10 or later
- Git
- Internet connection for installing dependencies
- Google Gemini API key only when performing a fresh LLM evaluation

### Clone the repository

```bash
git clone https://github.com/ChanchalSanwariya/halden-credit-repo.git
cd halden-credit-repo
```

### Create a virtual environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Dataset Setup

Place the project datasets inside the `data/` directory.

| Dataset | Purpose |
|---|---|
| `halden_sample.csv` | 20,000 records for training and testing |
| `eval_pool.csv` | Reserved evaluation pool |
| `eval40.csv` | Frozen 40-complaint evaluation dataset |
| `drift_window.csv` | Later-period data for drift analysis |

The frozen `eval40.csv` dataset is used for comparing both routing approaches.

Do not regenerate or modify this evaluation dataset when reproducing the reported results.

## 6. Execution Order

The main project execution is handled by `main.py`.

### Option A: Run using saved Gemini results

```bash
python main.py
```

This executes:

1. C1 — Data audit and stratified train/test split.
2. C2 — Classical ML model training and evaluation.
3. C3 — Loads previously saved Gemini evaluation results.
4. C4 — Compares Classical ML and Gemini on the same 40 complaints.
5. C5 — Preserves existing corrected-prompt evidence.

This mode does not make Gemini API calls.

The saved file `outputs/gemini_eval40_results.csv` must be present.

### Option B: Perform a fresh Gemini evaluation

First configure the Gemini API key as described in Section 7.

Then execute:

```bash
python main.py --run-gemini
```

This performs:

1. A fresh Gemini evaluation across all 40 complaints.
2. Saves the raw Gemini responses and mapped predictions.
3. Logs the Gemini evaluation to MLflow.
4. Runs the C4 comparison using the new results.
5. Tests the corrected C5 prompt and saves its raw response.

This mode makes up to 41 Gemini API requests: 40 evaluation requests and one corrected-prompt request.

A fresh evaluation may produce different metrics from the previously recorded evaluation.

## 7. Gemini API Configuration

A Gemini API key is required only for a fresh Gemini evaluation.

Create a `.env` file in the project root:

```text
GEMINI_API_KEY=your_gemini_api_key
```

Do not commit the `.env` file or expose the API key in source code.

The project uses the Google GenAI Python SDK.

The default execution mode uses saved Gemini results and does not require an API key.

## 8. MLflow Tracking

The project uses MLflow with a local SQLite tracking database.

The tracking database is:

```text
mlflow.db
```

Two experiments are logged:

- `Halden-Classical-Router`
- `Halden-Gemini-Router`

The experiments record model parameters, evaluation metrics, and supporting artifacts.

### Start the MLflow UI

From the project root, open a separate terminal and execute:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the following address in a browser:

http://127.0.0.1:5000

Select an experiment to inspect its runs, parameters, metrics, and artifacts.

Press `Ctrl+C` in the terminal to stop the MLflow UI.

## 9. Evaluation Metrics

The project evaluates routing performance using:

- **Accuracy:** Percentage of complaints routed to the correct desk.
- **Macro-F1:** Average F1-score across all eight desks, treating each desk equally.
- **Misroutes per 1,000:** Number of incorrect routing decisions scaled to 1,000 complaints.

The comparison uses the same frozen 40-complaint evaluation dataset for both routers.

### Recorded evaluation results

| Metric | Classical ML | Gemini |
|---|---:|---:|
| Accuracy | 70.00% | 82.50% |
| Macro-F1 | 68.45% | 81.85% |
| Misroutes per 1,000 | 300 | 175 |

The classical model's separate held-out test evaluation on 4,000 records achieved:

- Accuracy: 85.95%
- Macro-F1: 71.76%

These results use different evaluation datasets and should not be directly compared.

## 10. Expected Outputs

After a successful default execution, the project generates or updates:

```text
outputs/
├── c4_complaint_level_comparison.csv
└── c4_router_comparison.csv
```

The existing Gemini evaluation results and C5 evidence are preserved.

MLflow records the classical and cached Gemini evaluation runs.

A fresh Gemini execution additionally generates or updates:

```text
outputs/
├── gemini_eval40_results.csv
├── c5_corrected_prompt.txt
└── c5_corrected_response.txt
```

## 11. Key Observations

- The dataset is imbalanced, with Credit reporting representing approximately 60.43% of the training dataset.
- The majority-desk baseline is 60.43%.
- The classical model performs well on the majority category but has weaker recall for smaller categories.
- Gemini achieved better accuracy and macro-F1 than the classical model on the frozen 40-complaint evaluation set.
- Prompt refinement helps address ambiguity between Debt collection and Credit reporting.
- The 40-complaint evaluation is a limited sample. Further evaluation is required before production deployment.

## 12. Limitations and Future Improvements

- Expand evaluation data, particularly for underrepresented desks.
- Evaluate routing performance across different time periods.
- Add confidence-based escalation and human review for uncertain predictions.
- Monitor misrouting rates and changes in complaint distribution.
- Evaluate prompt robustness against ambiguous and adversarial complaint narratives.

## 13. Author

**Project:** Mini Project 2 — Futurense  
**Case Study:** Halden Credit — Complaint Desk Triage  
**GitHub:** https://github.com/ChanchalSanwariya/halden-credit-repo.git

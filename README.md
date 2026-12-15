# Spotter Freight Rate Assessment

## Inputs

The assessment PDF and input CSV files are supplied separately and are not tracked in this repository. Place the supplied CSV files in `data/` with these exact names before running the project:

- `train-test.csv`
- `validation.csv`
- `validation-predictions-template.csv`
- `december-chart-inputs.csv`

## Environment

Tested with Python 3.13.5. Package versions are pinned in `requirements.txt`.

## Run

From the project folder, run these commands in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

`src/predict.py` trains `HGBR_DecSafe_NoDOY`, creates `validation_predictions.csv`, and saves the model and feature pipeline under `outputs/models/`. It also writes `predicted_rate` into `data/december-chart-inputs.csv`, overwriting that file. Keep a backup of the original December input if you need it.

`score.py` validates the prediction files and creates `scorer_results/candidate_december.png`. Spotter calculates the final validation metrics after submission.

## Assessment deliverables

- Accessible GitHub repository with solution code, dependencies, and run instructions.
- `validation_predictions.csv` with exactly `load_id,predicted_rate`.
- PDF or DOCX report describing the validation approach and split, and containing the fixed December prediction chart.
- 2–3 minute Loom video with camera on, covering data findings, data-quality handling, model reasoning, validation, and a brief code walkthrough.

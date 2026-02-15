# Diabetes Project

A small Python project for cleaning, training, and visualizing a diabetes dataset.

**Project overview**
- Data cleaning pipeline, model training scripts, and visualization utilities.
- Intended as a reproducible example for experimenting with model training and evaluation on the diabetes dataset.

**Repository structure**
- `main.py` — Project entry point (runs selected tasks).
- `requirements.txt` — Python dependencies.
- `app/cleaning/data_clean.py` — Data cleaning and preprocessing.
- `data/` — Raw and cleaned datasets (`diabetes.csv`, `cleaned_diabetes.csv`).
- `models/training/` — Training code and config (`model_training.py`, `config.py`, `utils.py`).
- `visualizing/` — Plotting and metric visualization scripts.

**Requirements**
- Python 3.10+ (recommended)
- Install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Quick start**
- Clean data (if needed):

```bash
python app/cleaning/data_clean.py
```

- Train model:

```bash
python models/training/model_training.py
```

- Visualize results:

```bash
python visualizing/diabetes_plot.py
python visualizing/plot_metrics.py
python visualizing/plot_importance.py
```

- Run the project entry (if implemented):

```bash
python main.py
```

**Data**
- The repository includes `data/diabetes.csv` and a cleaned version `data/cleaned_diabetes.csv` for convenience. Do not commit sensitive data in other projects.

**Notes**
- Check `models/training/config.py` to adjust hyperparameters and output paths.
- Visualizations save plots to `visualizing/plots/` by default.

**Contributing**
- Open an issue or submit a PR with improvements or fixes.

**License & Contact**
- Add a license file if you plan to share this publicly.
- For questions, contact the repository owner or maintainer.

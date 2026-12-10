# Early identification of students likely to fail exams (DSC8203)
Access numbers: B40818_B41266 | Stakeholder: District Education Officer | Python 3.12

## Description
Predicts students scoring below a pass-risk cut-off (Exam_Score < 65, ~22% of students) using a public student-performance dataset, with a Gamma GLM for explanation, tuned ML classifiers for screening, NLP on 724 feedback comments, and a Streamlit prototype.
The cut-off is relative because scores run 55-100; replace `FAIL_CUTOFF` with the official pass mark.

## Contents
- `B40818_B41266_PartA_Notebook.ipynb` / `PartB` / `PartC` - executed notebooks
- `B40818_B41266_raw.csv`, `_clean.csv`, `_text.csv` - data (no personal identifiers)
- `B40818_B41266_Stat_model.pkl`, `_ML_model.pkl`, `_recommended_model.pkl` - saved models (need `b40818_models.py` on the path)
- `app.py` - Streamlit prototype: `streamlit run app.py`
- `build_a.py`, `build_b.py`, `build_c.py`, `nbh.py`, `md_b.json`, `md_c.json` - scripts that regenerate and execute the notebooks (preprocessing, training, evaluation)
- `B40818_B41266_drift_reference.csv` - training distribution for drift monitoring

## Reproduce
`pip install -r requirements.txt`, then `python build_a.py && python build_b.py && python build_c.py` (Part B takes ~5 minutes; run Part A first because it writes the clean CSV).
Random seed: 42 everywhere. Environment: scikit-learn 1.9.1, statsmodels 0.15.0, Python 3.12.

## Data sources and collection dates
- Structured: Kaggle "Student Performance Factors" (lainguyn123), https://www.kaggle.com/datasets/lainguyn123/student-performance-factors. 
- Text: `B40818_B41266_text.csv`. 

## Notes
No credentials or personal data are included. Flags are a prompt for support, never a decision about a learner.

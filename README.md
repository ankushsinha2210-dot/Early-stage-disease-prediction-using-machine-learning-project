# Machine Learning Based Heart Disease Prediction System
Educational prototype using the UCI Heart Disease processed Cleveland subset.

## Setup (VS Code Terminal, from this project folder)
```powershell
py -m venv .venv
.\.venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```
If `py` is unavailable, try `python` instead.

## Run in this order
```powershell
py check_environment.py
py src\download_data.py
py src\train_model.py
py -m streamlit run app.py
py -m pytest -q
```
Do not report metrics until training has actually run. Genuine outputs are saved in `results/`.

## Dataset citation
A. Janosi, W. Steinbrunn, M. Pfisterer, and R. Detrano, “Heart Disease,” UCI Machine Learning Repository, 1989, doi: 10.24432/C52P4X.
Dataset: https://archive.ics.uci.edu/dataset/45/heart+disease
Raw Cleveland file: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data

The original `num` target is preserved; `target=0` for num=0 and `target=1` for num=1..4. Missing `?` values are preserved in the prepared CSV and imputed only inside model pipelines. This is an educational demo, not a medical diagnosis tool.

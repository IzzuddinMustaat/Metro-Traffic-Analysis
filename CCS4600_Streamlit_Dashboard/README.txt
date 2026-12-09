CSC4600 | I-94 Metro Traffic Analytics — Streamlit dashboard

WINDOWS: extract the entire ZIP; double-click START_DASHBOARD.bat.
Python 3 must be installed; first installation needs internet. If asked by
Streamlit for an email, skip by pressing Enter. Keep the terminal open.
The browser normally opens at http://localhost:8501.

MANUAL: open a terminal in the extracted folder and run:
  python -m pip install -r requirements.txt
  python -m streamlit run dashboard_app.py
On Windows, use py instead of python if required. Ctrl+C stops the server.
Do not upload data manually or run the Colab notebook to open the dashboard.

DATA: Traffic.csv is the existing filtered Task 2/3 export adapted for the
visuals (48,187 rows); Predictions.csv contains the existing Task 4 paired
held-out predictions (14,453 rows). ModelMetrics.csv and FeatureImportance.csv
are the corresponding model outputs. The record_id columns are independent
row identifiers, not join keys. No new training or algorithm changes.

DEMO: show the Descriptive tab, change Day type to Weekend and observe the
record count (13,700 with weather All), reset to All, then open Predictive.
Explain the actual vs predicted hourly line, scatter, importance and MAE.
The predictive results remain fixed to the complete test set.

Report: Section 6 currently describes standalone Plotly HTML. If you use
Streamlit as the submitted dashboard, update the platform wording and
Appendix C screenshots, and disclose the adaptation in the AI-use statement.

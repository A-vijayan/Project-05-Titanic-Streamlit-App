# Project 05 — Titanic Survival Predictor

Interactive Streamlit app using the Decision Tree classifier from Project 04.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
1. Push all files in this folder to the GitHub repository.
2. In Streamlit Community Cloud, choose **New app**.
3. Select repository `A-vijayan/Project-05-Titanic-Streamlit-App`, branch `main`, main file `app.py`.
4. Deploy and test the public app URL.

## Model
- Target: survived (0 = did not survive, 1 = survived)
- Inputs: pclass, sex (female=1, male=0), age, fare
- Estimator: DecisionTreeClassifier(max_depth=4, random_state=42)
- Cleaned rows: 714
- Test accuracy on Project 04 split: 79.720%

Educational demonstration only. Historical data is limited and does not support conclusions about any real individual.

# 🔍 Quora Duplicate Question Detector

A machine learning system that predicts whether two Quora questions are
duplicates of each other — trained on TF-IDF and Word2Vec representations,
served through a **FastAPI** backend, and used through a **Streamlit** web
interface.

---

## 📁 Project Structure

```
quora_duplicate_question_detector/
├── notebooks/
│   ├── Quora_Word2Vec_Full.ipynb
│   ├── feature_utils.py
│   └── word2vec_utils.py
├── dataset/
│   └── questions.csv                   # Kaggle Quora Question Pairs dataset
├── backend/
│   ├── Dockerfile                      # backend container definition
│   ├── requirements.txt
│   ├── main.py                         # FastAPI entrypoint
│   ├── model/
│   │   ├── __init__.py
│   │   ├── feature_utils.py            # bundled copy for deployment
│   │   ├── word2vec_utils.py           # bundled copy for deployment
│   │   └── quora_final.pkl             # final trained pipeline
│   ├── schema/
│   │   ├── __init__.py
│   │   ├── user_input.py               # request schema (Pydantic)
│   │   └── response_verify.py          # response schema (Pydantic)
├── frontend/
│   ├── Dockerfile                      # frontend container definition
│   ├── requirements.txt
│   └── app.py                          # Streamlit UI
├── edit/
│   ├── docker-compose.yml              # orchestrates backend + frontend
│   ├── env.example                     # example environment variables
│   └── notes.md                        # documentation for edits/config changes
└── README.md
```

---

## 🧠 Model Development Workflow

### 1. Data Collection
Dataset sourced from **Kaggle** — the
[Quora Question Pairs](https://www.kaggle.com/competitions/quora-question-pairs/data)
dataset.

### 2. Feature Engineering
22 numeric features were engineered from the raw question pairs (word
counts, common-word overlap, fuzzy-matching ratios, token-based similarity
scores, etc.) and combined with the original dataframe.

### 3. Baseline Model Comparison
Text was vectorized with **TF-IDF**, and six models were trained without
tuning to establish a baseline:

| Model |
|---|
| Logistic Regression |
| LinearSVC |
| Decision Tree |
| Random Forest |
| Gradient Boosting |
| XGBoost |

Random Forest and XGBoost gave the strongest results, but Random Forest
showed clear overfitting — **XGBoost** was selected going forward.

### 4. Hyperparameter Tuning — TF-IDF + XGBoost
Tuned with **Optuna** on a 15,000-row subsample for speed, with class
imbalance handled via `scale_pos_weight`. The best parameters were then
used to train the final model on the **full dataset (404,351 rows)**.

| Accuracy | Recall | Precision | F1 |
|---|---|---|---|
| 0.79 | 0.81 | 0.69 | 0.74 |

A manual sanity check revealed the model failing on genuine duplicate
questions phrased differently — a sign that TF-IDF's lexical/word-overlap
representation wasn't capturing **semantic meaning**.

### 5. Switching to Word2Vec
**Word2Vec** replaced TF-IDF for vectorization, since it captures semantic
similarity rather than just word overlap. A **cosine similarity** feature
(between question1's and question2's averaged Word2Vec vectors) was added
on top of the 22 existing features.

Hyperparameters were re-tuned with Optuna (again on a 15,000-row
subsample), with class imbalance again handled via `scale_pos_weight`, and
the final model was trained on the full dataset.

| Accuracy | Recall | Precision | F1 |
|---|---|---|---|
| **0.81** | 0.81 | **0.71** | **0.76** |

The sanity check now correctly identified duplicate questions, confirming
that semantic representation meaningfully improved real-world performance.

### 6. Final Pipeline
The final model — Word2Vec vectorization + 22 engineered features + cosine
similarity + tuned XGBoost — was assembled into a single `sklearn.Pipeline`
and saved as `quora_final.pkl`, ready for deployment.

---

## ⚙️ Backend — FastAPI

A REST API was built with **FastAPI** to serve predictions from the final
trained pipeline.

- Loads `quora_final.pkl` once at startup
- `POST /predict` — accepts two questions, returns whether they're
  duplicates and the model's confidence
- Request/response validation handled via Pydantic schemas
  (`schema/user_input.py`, `schema/response_verify.py`)

**Run the backend:**
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Example request:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"question1": "How do I learn Python?", "question2": "What is the best way to learn Python programming?"}'
```

**Example response:**
```json
{
  "prediction": 1,
  "probability": 0.83
}
```

---

## 🖥️ Frontend — Streamlit

A simple web interface built with **Streamlit**, where users enter two
questions and the app calls the FastAPI backend to get a prediction.

**Run the frontend:**
```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

Make sure the backend is running first — the Streamlit app calls it over
HTTP at `http://localhost:8000/predict`.

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Data & Modeling | pandas, scikit-learn, XGBoost, Optuna, gensim (Word2Vec) |
| Feature Engineering | custom functions (`feature_utils.py`) |
| Backend / API | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Model Serialization | pickle |

---

## 📊 Final Results Summary

| Model | Vectorization | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|
| XGBoost (tuned) | TF-IDF | 0.79 | 0.81 | 0.69 | 0.74 |
| **XGBoost (tuned)** | **Word2Vec + cosine similarity** | **0.81** | **0.81** | **0.71** | **0.76** |

Switching from TF-IDF to Word2Vec improved every metric, most notably
precision and F1 — supporting the conclusion that capturing semantic
similarity, not just lexical overlap, was key to correctly identifying
duplicate questions.

---

## 🚀 Further Improvements

- Deploy the app to a cloud platform for public access.
- Explore transformer-based embeddings (e.g. BERT, Sentence-BERT) for
  better semantic similarity detection.

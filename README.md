# Smart Employee Manager (NLP Assistant)

An employee management assistant built with **Flask** and classic **NLP** that parses natural-language commands to detect user intent (`add_employee`, `search_employee`, etc.) and extract basic entities like names, roles, salaries, or IDs.

Born from a traditional employee management workflow (following an earlier Java version), this project adds a lightweight text-classification and rule-based extraction layer so actions can be triggered from plain text instead of rigid forms.

## What It Does
- **Intent Classification (`/predict`):** Cleans incoming English text (`re`, lowercase, English stopword removal, and `PorterStemmer`), transforms it with a saved vectorizer, predicts the intent via a trained model (`employee_model.pkl`), and decodes it with `label_encoder.pkl` (returning `confidence` when `predict_proba` is supported).
- **Rule-Based Entity Extraction (`heuristics`):** Extracts `name`, `position`, and `salary` for `add_employee` commands, or `id` for `search_employee` queries using regular expressions.
- **Health Check (`/health`):** Returns `{"status": "ok"}` to verify the Flask service is running.

## Tech Stack
- **Backend & API:** Python, Flask
- **NLP & ML:** NLTK (`stopwords`, `PorterStemmer`), scikit-learn / Joblib artifacts, Regex heuristics
- **Frontend & Data:** HTML templates (`templates/index.html`), training dataset (`.csv`), serialized model/vectorizer/encoder files

## Project Structure
```text
.
├── app.py                  # Flask app, text preprocessing, heuristics & /predict endpoint
├── employee_model.pkl      # Trained intent classification model
├── vectorizer.pkl          # Fitted text vectorizer (check filename: vectorizer.pkl or vectorizer (1).pkl)
├── label_encoder.pkl       # Encoded intent labels
├── templates/
│   └── index.html          # Web UI template
├── data.csv                # Training dataset
└── requirements.txt        # Python dependencies
Quick Start
Install dependencies:

Bash
pip install -r requirements.txt
Run the server:

Bash
python app.py
The API starts on http://localhost:5000.

Example Request
POST /predict

JSON
{
  "text": "please add employee Ahmed developer 5000"
}
Example Response:

JSON
{
  "intent": "add_employee",
  "confidence": 0.95,
  "entities": {
    "name": "Ahmed",
    "position": "developer",
    "salary": 5000
  }
}

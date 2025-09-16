from flask import Flask, request, render_template
import joblib

# Load model and vectorizer
model = joblib.load("employee_model.pkl")
vectorizer = joblib.load("vectorizer (1).pkl")

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        text = request.form["text"]
        # Transform input
        X = vectorizer.transform([text])
        # Predict intent
        intent = model.predict(X)[0]
        prediction = f"Predicted intent: {intent}"
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)

print("App file started")

from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

# Load saved model files
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    complaint_text = ""

    if request.method == "POST":
        complaint_text = request.form["complaint"]
        cleaned = clean_text(complaint_text)
        vec = tfidf.transform([cleaned])
        pred = model.predict(vec)
        prediction = le.inverse_transform(pred)[0]

    return render_template(
        "index.html",
        prediction=prediction,
        complaint=complaint_text
    )

if __name__ == "__main__":
    app.run(debug=True)

from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

@app.route("/predict", methods=["POST"])
def predict():
    text = request.json.get("text", "")
    X = vectorizer.transform([text])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0].max()
    label = "positive" if pred == 1 else "negative"
    return jsonify({"label": label, "probability": float(prob)})

@app.route("/")
def home():
    return "Service running"

if __name__ == "__main__":
    app.run()

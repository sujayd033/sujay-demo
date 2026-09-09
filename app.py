"""Flask web application for sentiment analysis."""

from flask import Flask, render_template, request, jsonify
from src.predict import predict_sentiment

app = Flask(__name__)


@app.route("/")
def index():
    """Render the main page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handle prediction requests."""
    data = request.get_json()
    review = data.get("review", "")
    
    if not review:
        return jsonify({"error": "No review provided"}), 400
    
    try:
        result = predict_sentiment(review)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/crop_model.pkl", "rb"))

# Fertilizer recommendations
fertilizer_tips = {
    "rice": "Use balanced NPK fertilizer and maintain proper water levels.",
    "maize": "Use nitrogen-rich fertilizer for healthy crop growth.",
    "cotton": "Use balanced NPK fertilizer based on soil requirements.",
    "wheat": "Use nitrogen and phosphorus fertilizer as needed.",
    "chickpea": "Avoid excess nitrogen and maintain phosphorus levels.",
    "coffee": "Use suitable organic manure and balanced NPK fertilizer."
}

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        nitrogen = float(request.form["nitrogen"])
        phosphorus = float(request.form["phosphorus"])
        potassium = float(request.form["potassium"])
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        ph = float(request.form["ph"])
        rainfall = float(request.form["rainfall"])

        input_data = np.array([[
            nitrogen, phosphorus, potassium,
            temperature, humidity, ph, rainfall
        ]])

        prediction = model.predict(input_data)[0]

        fertilizer = fertilizer_tips.get(
            str(prediction).lower(),
            "Check soil nutrient levels and consult a local agricultural expert for fertilizer selection."
        )

        return render_template(
            "index.html",
            prediction=prediction,
            fertilizer=fertilizer
        )

    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    app.run(debug=True)
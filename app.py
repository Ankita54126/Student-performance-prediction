from flask import Flask, request, render_template
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load Dataset
data = pd.read_csv("Student_Performance.csv")

# Select Columns
X = data[[
    "Hours Studied",
    "Previous Scores",
    "Extracurricular Activities",
    "Sleep Hours",
    "Sample Question Papers Practiced"
]]

y = data["Performance Index"]

# Train Model
model = LinearRegression()
model.fit(X, y)

# Home Route
@app.route('/')
def home():
    return render_template('index.html')

# Predict Route (FIXED VERSION)
@app.route('/predict', methods=['POST'])
def predict():
    hours = float(request.form['hours'])
    previous_scores = float(request.form['previous_scores'])
    extracurricular = float(request.form['extracurricular'])
    sleep = float(request.form['sleep'])
    papers = float(request.form['papers'])

    input_data = [[hours, previous_scores, extracurricular, sleep, papers]]
    prediction = model.predict(input_data)

    return render_template('index.html',
                           prediction_text=f"Predicted Performance Index: {round(prediction[0],2)}")

if __name__ == "__main__":
    app.run(debug=True)
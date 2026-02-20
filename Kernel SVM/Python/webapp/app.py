from flask import Flask, request, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the model and scaler from pickle file
MODEL_PATH = os.path.join(os.path.dirname(__file__), '../kernel_svm_model.pkl')
with open(MODEL_PATH, 'rb') as file:
    data = pickle.load(file)
    model = data['model']
    scaler = data['scaler']

@app.route('/', methods=['GET', 'POST'])
def predict():
    prediction = None
    if request.method == 'POST':
        try:
            age = float(request.form['age'])
            salary = float(request.form['salary'])
            features = scaler.transform([[age, salary]])
            prediction = model.predict(features)[0]
        except Exception as e:
            prediction = f"Error: {e}"
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)

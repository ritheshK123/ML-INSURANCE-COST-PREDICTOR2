from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    input_data = [
        int(request.form['age']),
        int(request.form['sex']),
        float(request.form['bmi']),
        int(request.form['children']),
        int(request.form['smoker']),
        int(request.form['region'])
    ]

    input_array = np.asarray(input_data).reshape(1, -1)
    prediction = model.predict(input_array)
    cost = round(prediction[0], 2)

    return render_template('index.html', prediction_text=f'Estimated Insurance Cost: ${cost}')

if __name__ == '__main__':
    app.run(debug=True)

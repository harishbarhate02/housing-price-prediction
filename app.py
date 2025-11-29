from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the pipeline
with open('model.pkl', 'rb') as file:
    pipeline = pickle.load(file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get data from form
            features = {
                'area': float(request.form['area']),
                'bedrooms': int(request.form['bedrooms']),
                'bathrooms': int(request.form['bathrooms']),
                'stories': int(request.form['stories']),
                'mainroad': request.form['mainroad'],
                'guestroom': request.form['guestroom'],
                'basement': request.form['basement'],
                'hotwaterheating': request.form['hotwaterheating'],
                'airconditioning': request.form['airconditioning'],
                'parking': int(request.form['parking']),
                'prefarea': request.form['prefarea'],
                'furnishingstatus': request.form['furnishingstatus']
            }

            # Create DataFrame
            df = pd.DataFrame([features])

            # Predict using the pipeline
            # The pipeline handles all preprocessing (scaling, encoding)
            prediction = pipeline.predict(df)[0]
            
            return render_template('index.html', prediction_text=f'Estimated House Price: ${prediction:,.2f}')
        
        except Exception as e:
            return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)

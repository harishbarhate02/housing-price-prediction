# Housing Price Prediction

This project implements a machine learning model to predict housing prices based on various features such as area, number of bedrooms, bathrooms, etc. It includes a training script to build the model and a Flask web application to serve predictions.

## Project Structure

- `housing_price_prediction.py`: Script to train the model. It uses Scikit-Learn Pipelines to handle data preprocessing (scaling, encoding) and model training. It saves the best performing model pipeline to `model.pkl`.
- `app.py`: Flask web application that loads the trained pipeline and serves a web interface for users to get price predictions.
- `Housing.csv`: The dataset used for training.
- `templates/index.html`: HTML template for the web interface.
- `static/style.css`: CSS styling for the web interface.
- `model.pkl`: The serialized trained model pipeline (generated after running the training script).

## Setup

1.  **Install Python**: Ensure you have Python installed.
2.  **Install Dependencies**: Install the required Python libraries using pip:

    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Train the Model

To train the model (or retrain it with new data/changes), run the training script:

```bash
python housing_price_prediction.py
```

This will:
- Load and preprocess the data.
- Train multiple models (Linear Regression, Ridge, Lasso, Random Forest).
- Compare their performance.
- Save the best model pipeline to `model.pkl`.
- Display visualizations of the model's performance.

### 2. Run the Web Application

To start the web server and use the prediction interface:

```bash
python app.py
```

Once the server is running, open your web browser and go to:

[http://127.0.0.1:5000](http://127.0.0.1:5000)

Enter the details of the house and click "Predict Price" to see the estimated value.

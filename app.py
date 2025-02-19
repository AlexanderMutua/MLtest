from flask import Flask, request, jsonify
import pickle
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
with open('iris_model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return "Welcome to the Iris Prediction API! Use the `/predict` endpoint to make predictions."

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json()
        features = np.array(data['features']).reshape(1, -1)  # Reshape for model input

        # Make prediction
        prediction = model.predict(features)
        species = ['Setosa', 'Versicolor', 'Virginica']

        # Return result as JSON
        return jsonify({'prediction': species[prediction[0]]})

    except Exception as e:
        return jsonify({'error': str(e)})

# Run the Flask app
if __name__ == '__main__':
    app.run(debug=True)

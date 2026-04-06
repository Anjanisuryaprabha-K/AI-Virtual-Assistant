from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
except FileNotFoundError:
    print("Warning: Model or scaler not found. Please run train_model.py first.")
    model = None
    scaler = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'error': 'Model not trained! Run train_model.py first.', 'prediction': 'Error'}), 500
        
    try:
        data = request.json
        
        features = [
            int(data.get('follower_count', 0)),
            int(data.get('following_count', 0)),
            int(data.get('account_age_days', 0)),
            int(data.get('num_posts', 0)),
            int(1) if str(data.get('has_profile_pic')).lower() in ['true', '1', 'yes'] else int(0),
            int(data.get('bio_length', 0))
        ]
        
        # Scale features
        final_features = np.array(features).reshape(1, -1)
        final_features_scaled = scaler.transform(final_features)
        
        # Predict
        prediction = model.predict(final_features_scaled)
        prob = model.predict_proba(final_features_scaled)[0]
        
        result = "Fake" if prediction[0] == 1 else "Real"
        confidence = float(max(prob) * 100)
        
        return jsonify({
            'prediction': result,
            'confidence': f"{confidence:.2f}%"
        })
    except Exception as e:
        return jsonify({'error': str(e), 'prediction': 'Error'}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)

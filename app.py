from flask import Flask, request, jsonify, render_template
from datetime import datetime
import numpy as np
from predictor import StockPredictor

app = Flask(__name__)

predictor = StockPredictor()

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction and Reporting Module: Main prediction endpoint
    """
    try:
        data = request.get_json()
        symbol = data.get('symbol', 'AAPL').upper()
        
        # Data Collection
        print(f"Collecting data for {symbol}...")
        raw_data = predictor.collect_data(symbol)
        
        if raw_data is None or raw_data.empty:
            return jsonify({'error': 'Failed to collect data for the specified symbol'})
        
        # Preprocessing
        print("Preprocessing data...")
        processed_data = predictor.preprocess_data(raw_data)
        
        if processed_data is None or processed_data.empty:
            return jsonify({'error': 'Failed to preprocess data'})
        
        # Model Training and Evaluation
        print("Training model...")
        evaluation_results = predictor.train_model(processed_data)
        
        # Prediction
        print("Making prediction...")
        next_day_prediction = predictor.predict_next_day(processed_data)

        # Get current price for comparison
        current_price = raw_data['Close'].iloc[-1]

        # Convert all numpy float32 to native float
        def to_float(val):
            if isinstance(val, (float, np.floating, np.float32, np.float64)):
                return float(val)
            return val

        next_day_prediction = to_float(next_day_prediction)
        current_price = to_float(current_price)

        # Calculate prediction confidence and trend
        price_change = to_float(next_day_prediction - current_price)
        price_change_pct = to_float((next_day_prediction - current_price) / current_price * 100)
        trend = "UP" if price_change > 0 else "DOWN"

        # Prepare response
        response = {
            'symbol': symbol,
            'current_price': round(current_price, 2),
            'predicted_price': round(next_day_prediction, 2),
            'price_change': round(price_change, 2),
            'price_change_pct': round(price_change_pct, 2),
            'trend': trend,
            'model_performance': {
                'rmse': round(to_float(evaluation_results['rmse']), 2),
                'mae': round(to_float(evaluation_results['mae']), 2),
                'r2_score': round(to_float(evaluation_results['r2']), 4),
                'accuracy': f"{round(to_float(evaluation_results['accuracy']), 2)}%"
            },
            'historical_data': {
                'dates': [str(date.date()) for date in raw_data.index[-30:]],
                'prices': [round(to_float(price), 2) for price in raw_data['Close'].iloc[-30:].tolist()]
            }
        }

        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': f'An error occurred: {str(e)}'})

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
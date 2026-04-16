# stock-market-prediction
📈 AI Stock Market Predictor

A Flask-based web application that predicts stock prices using Machine Learning (XGBoost).
It fetches real-time stock data, processes it, trains a model, and predicts the next day’s stock price with performance metrics.

---

🚀 Features

- 📊 Real-time stock data using Yahoo Finance
- 🤖 Machine Learning model (XGBoost)
- 📈 Technical indicators (RSI, MACD, Moving Averages, Bollinger Bands)
- 📉 Prediction of next-day stock price
- 📊 Model performance metrics (RMSE, MAE, R², Accuracy)
- 📉 Interactive chart (last 30 days data)
- 🌐 User-friendly web interface

---

🛠️ Tech Stack

- Frontend: HTML, CSS, JavaScript, Chart.js
- Backend: Flask (Python)
- Machine Learning: XGBoost, Scikit-learn
- Data Source: Yahoo Finance (yfinance)

---

📂 Project Structure

├── app.py              # Flask backend
├── predictor.py        # ML model & preprocessing
├── templates/
│   └── index.html      # Frontend UI

---

⚙️ Installation & Setup

1️⃣ Clone the repository

git clone https://github.com/sneha2e3/stock-market-predictor.git
cd stock-market-predictor

---

2️⃣ Install dependencies

pip install -r requirements.txt

If you don’t have requirements.txt, install manually:

pip install flask numpy pandas scikit-learn xgboost yfinance

---

3️⃣ Run the application

python app.py

---

4️⃣ Open in browser

http://127.0.0.1:5000/

---

📊 How It Works

1. User enters stock symbol (e.g., AAPL)
2. Backend fetches stock data using yfinance
3. Data preprocessing:
   - Moving Averages (MA5, MA10, MA20)
   - RSI, MACD
   - Bollinger Bands
4. Model training using XGBoost
5. Predicts next-day price
6. Displays results + chart

---

📈 API Endpoints

🔹 Home

GET /

🔹 Predict Stock

POST /predict

Request:

{
  "symbol": "AAPL"
}

🔹 Health Check

GET /health

---

📸 Output

- Current Price
- Predicted Price
- Price Change & %
- Trend (UP/DOWN)
- Model Performance
- Historical Chart

---

⚠️ Disclaimer

This project is for educational purposes only.
Stock market predictions are not guaranteed and should not be used for financial decisions.

---

⭐ Future Improvements

- Add LSTM / Deep Learning models
- Deploy on cloud (AWS / Render / Heroku)
- Add multiple stock comparison
- Improve UI/UX

---

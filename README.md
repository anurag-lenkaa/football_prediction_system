# ⚽ Football Prediction System

## 🌐 Live Demo
👉 [Click here to open the app](https://footballpredictionsystem-nwvdtuyecc4v3sctr2ne3k.streamlit.app/)

A machine learning web app that predicts international football match outcomes and scorelines — built with **Python · Pandas · Scikit-learn · Streamlit**.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)
![Pandas](https://img.shields.io/badge/Pandas-Data-green)

---

## 🖥️ App Preview

| Feature | Description |
|---------|-------------|
| 🏠 Team selector | 300+ international teams |
| 🏆 Tournament type | World Cup, Euros, Friendly, etc. |
| 🔮 Outcome prediction | Win / Draw / Loss with % probabilities |
| 🎯 Scoreline prediction | Predicted goals for each team |
| 📊 Team stats | Win rate, goals, form (last 10 matches) |
| 📡 Radar chart | Visual team strength comparison |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/football_prediction_system.git
cd football_prediction_system
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the data
Download the dataset from Kaggle:
👉 [International Football Results 1872–2026](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017)

Place the CSV files inside a `data/` folder:
```
football_prediction_system/
└── data/
    ├── results.csv        ← main file (required)
    ├── goalscorers.csv
    ├── shootouts.csv
    └── former_names.csv
```

### 4. Train the ML models (run once)
```bash
python train_model.py
```
This takes ~2 minutes and creates a `model.pkl` file.

### 5. Launch the web app
```bash
streamlit run app.py
```
Open your browser at **http://localhost:8501** 🎉

---

## 🧠 How It Works

```
results.csv (49,000+ matches)
        ↓
  pandas — Feature Engineering
  • Rolling win rate (last 10 games)
  • Rolling goals scored / conceded
  • Rolling points per game
  • Tournament importance tier
  • Neutral venue flag
        ↓
  scikit-learn — Two ML Models
  ┌──────────────────────────────────────┐
  │ RandomForestClassifier               │
  │ → Predicts: Home Win / Draw / Away Win│
  │ → Accuracy: ~48%  (random = 33%)    │
  └──────────────────────────────────────┘
  ┌──────────────────────────────────────┐
  │ RandomForestRegressor (×2)           │
  │ → Predicts: Home goals               │
  │ → Predicts: Away goals               │
  │ → Error: ±1.0 goals (MAE)            │
  └──────────────────────────────────────┘
        ↓
  Streamlit — Interactive Web App
```

---

## 📁 Project Structure

```
football_prediction_system/
│
├── app.py               ← Streamlit web app
├── train_model.py       ← Train & save ML models
├── requirements.txt     ← Python dependencies
├── README.md            ← This file
├── .gitignore           ← Files excluded from GitHub
│
└── data/                ← Add your CSV files here (not in repo)
    ├── results.csv
    ├── goalscorers.csv
    ├── shootouts.csv
    └── former_names.csv
```

---

## 📦 Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading & feature engineering |
| `numpy` | Numerical computations |
| `scikit-learn` | ML models (Random Forest) |
| `matplotlib` | Charts & radar plot |
| `streamlit` | Web app interface |

---

## 🌍 Deploy to Streamlit Cloud (Free)

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file as `app.py`
5. Done! Your app is live 🚀

> Note: You'll need to upload `model.pkl` separately or add a training step in the cloud setup.

---

## 🛠️ Future Improvements

- [ ] Add Elo rating system
- [ ] Include player-level features (injuries, top scorer form)
- [ ] Try XGBoost / LightGBM for better accuracy
- [ ] Add head-to-head historical stats
- [ ] Add live match data via API

---

## 📄 License

MIT License — free to use and modify.

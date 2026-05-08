"""
train_model.py
==============
Run this ONCE before launching the app.
It trains the ML models and saves them to model.pkl

Usage:
    python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, classification_report
import pickle
import os

print("=" * 55)
print("  TRAINING FOOTBALL PREDICTION MODELS")
print("=" * 55)

# ── 1. Load data ──────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "results.csv")
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df[df["date"] >= "2000-01-01"].copy()
df = df.sort_values("date").reset_index(drop=True)
print(f"\n✓ Loaded {len(df):,} matches (2000–2026)")

# ── 2. Outcome label ──────────────────────────────────────
def get_outcome(row):
    if row["home_score"] > row["away_score"]: return "Home Win"
    elif row["home_score"] < row["away_score"]: return "Away Win"
    else: return "Draw"

df["outcome"] = df.apply(get_outcome, axis=1)

# ── 3. Build rolling team stats ───────────────────────────
WINDOW = 10

def build_team_stats(df, window=WINDOW):
    all_teams = pd.concat([df["home_team"], df["away_team"]]).unique()
    team_histories = {}
    for team in all_teams:
        home = df[df["home_team"] == team][["date","home_score","away_score"]].copy()
        home.columns = ["date","gf","ga"]
        away = df[df["away_team"] == team][["date","away_score","home_score"]].copy()
        away.columns = ["date","gf","ga"]
        combined = pd.concat([home, away]).sort_values("date")
        combined["won"]  = (combined["gf"] > combined["ga"]).astype(int)
        combined["drew"] = (combined["gf"] == combined["ga"]).astype(int)
        combined["points"] = combined["won"] * 3 + combined["drew"]
        combined["roll_win_rate"] = combined["won"].shift(1).rolling(window, min_periods=3).mean()
        combined["roll_gf"]       = combined["gf"].shift(1).rolling(window, min_periods=3).mean()
        combined["roll_ga"]       = combined["ga"].shift(1).rolling(window, min_periods=3).mean()
        combined["roll_pts"]      = combined["points"].shift(1).rolling(window, min_periods=3).mean()
        team_histories[team] = combined.set_index("date")
    return team_histories

print("✓ Building rolling team stats...")
team_stats = build_team_stats(df)

# ── 4. Attach features ────────────────────────────────────
TIER1 = {"FIFA World Cup","UEFA Euro","Copa America","Africa Cup of Nations","AFC Asian Cup"}
TIER2 = {"FIFA World Cup qualification","UEFA Euro qualification",
         "Copa America qualification","Africa Cup of Nations qualification"}

def tournament_tier(t):
    if t in TIER1: return 3
    if t in TIER2: return 2
    if "Friendly" in t: return 1
    return 2

def get_stat(stats, col, date):
    past = stats[stats.index < date]
    if past.empty or col not in past.columns: return np.nan
    val = past[col].dropna()
    return float(val.iloc[-1]) if not val.empty else np.nan

rows = []
for _, row in df.iterrows():
    ht, at, date = row["home_team"], row["away_team"], row["date"]
    hs  = team_stats.get(ht, pd.DataFrame())
    as_ = team_stats.get(at, pd.DataFrame())
    neutral = row.get("neutral", False)
    if isinstance(neutral, str): neutral = neutral.upper() == "TRUE"
    rows.append({
        "outcome":       get_outcome(row),
        "home_score":    row["home_score"],
        "away_score":    row["away_score"],
        "home_win_rate": get_stat(hs,  "roll_win_rate", date),
        "home_gf":       get_stat(hs,  "roll_gf",       date),
        "home_ga":       get_stat(hs,  "roll_ga",       date),
        "home_pts":      get_stat(hs,  "roll_pts",      date),
        "away_win_rate": get_stat(as_, "roll_win_rate", date),
        "away_gf":       get_stat(as_, "roll_gf",       date),
        "away_ga":       get_stat(as_, "roll_ga",       date),
        "away_pts":      get_stat(as_, "roll_pts",      date),
        "is_neutral":    int(bool(neutral)),
        "tournament_tier": tournament_tier(row["tournament"]),
    })

fdf = pd.DataFrame(rows).dropna()
fdf["win_rate_diff"]   = fdf["home_win_rate"] - fdf["away_win_rate"]
fdf["gf_diff"]         = fdf["home_gf"]       - fdf["away_gf"]
fdf["ga_diff"]         = fdf["home_ga"]       - fdf["away_ga"]
fdf["pts_diff"]        = fdf["home_pts"]      - fdf["away_pts"]
fdf["attack_strength"] = fdf["home_gf"]       + fdf["away_ga"]
fdf["defense_gap"]     = fdf["home_ga"]       - fdf["away_gf"]
fdf["date"] = df.loc[fdf.index, "date"].values

FEATURE_COLS = [
    "home_win_rate","home_gf","home_ga","home_pts",
    "away_win_rate","away_gf","away_ga","away_pts",
    "is_neutral","tournament_tier",
    "win_rate_diff","gf_diff","ga_diff","pts_diff",
    "attack_strength","defense_gap"
]

train = fdf[fdf["date"] < "2022-01-01"]
test  = fdf[fdf["date"] >= "2022-01-01"]

X_train, X_test       = train[FEATURE_COLS], test[FEATURE_COLS]
y_cls_train, y_cls_test     = train["outcome"],     test["outcome"]
y_home_train, y_home_test   = train["home_score"],  test["home_score"]
y_away_train, y_away_test   = train["away_score"],  test["away_score"]

print(f"✓ Train: {len(train):,}  |  Test: {len(test):,}")

# ── 5. Train ──────────────────────────────────────────────
print("✓ Training classifier...")
clf = RandomForestClassifier(n_estimators=300, max_depth=8,
                              min_samples_leaf=5, class_weight="balanced",
                              random_state=42, n_jobs=-1)
clf.fit(X_train, y_cls_train)

print("✓ Training home goals regressor...")
reg_home = RandomForestRegressor(n_estimators=300, max_depth=6,
                                  min_samples_leaf=10, random_state=42, n_jobs=-1)
reg_home.fit(X_train, y_home_train)

print("✓ Training away goals regressor...")
reg_away = RandomForestRegressor(n_estimators=300, max_depth=6,
                                  min_samples_leaf=10, random_state=42, n_jobs=-1)
reg_away.fit(X_train, y_away_train)

# ── 6. Evaluate ───────────────────────────────────────────
y_pred   = clf.predict(X_test)
acc      = accuracy_score(y_cls_test, y_pred)
home_mae = mean_absolute_error(y_home_test, reg_home.predict(X_test))
away_mae = mean_absolute_error(y_away_test, reg_away.predict(X_test))

print(f"\n  Classifier Accuracy : {acc:.1%}")
print(f"  Home Goals MAE      : {home_mae:.3f}")
print(f"  Away Goals MAE      : {away_mae:.3f}")
print()
print(classification_report(y_cls_test, y_pred))

# ── 7. Save ───────────────────────────────────────────────
save = {
    "clf":          clf,
    "reg_home":     reg_home,
    "reg_away":     reg_away,
    "team_stats":   team_stats,
    "feature_cols": FEATURE_COLS,
    "teams":        sorted(pd.concat([df["home_team"], df["away_team"]]).unique().tolist()),
    "accuracy":     acc,
    "home_mae":     home_mae,
    "away_mae":     away_mae,
}

model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
with open(model_path, "wb") as f:
    pickle.dump(save, f)

print(f"✅ model.pkl saved!")
print(f"   Now run:  streamlit run app.py")

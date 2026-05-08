"""
app.py — Football Prediction System
=====================================
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Football Prediction System",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp { background-color: #0e1117; }
  [data-testid="metric-container"] {
      background: #1a1f2e; border: 1px solid #2d3748;
      border-radius: 12px; padding: 16px;
  }
  .outcome-box {
      background: #1a1f2e; border-radius: 16px; padding: 24px;
      text-align: center; border: 1px solid #2d3748;
  }
  .outcome-label { font-size: 12px; color: #718096; letter-spacing: 1.5px; text-transform: uppercase; }
  .outcome-value { font-size: 42px; font-weight: 700; margin: 8px 0; }
  .outcome-pct   { font-size: 14px; color: #a0aec0; }
  .verdict {
      background: linear-gradient(135deg, #2b6cb0, #2c7a7b);
      border-radius: 14px; padding: 20px 28px;
  }
  .verdict-title { font-size: 11px; letter-spacing: 2px; color: #bee3f8; text-transform: uppercase; }
  .verdict-text  { font-size: 22px; font-weight: 700; color: white; }
  .form-row { display: flex; gap: 6px; margin-top: 8px; flex-wrap: wrap; }
  .form-dot {
      width: 30px; height: 30px; border-radius: 6px;
      display: inline-flex; align-items: center; justify-content: center;
      font-size: 12px; font-weight: 700;
  }
  .dot-W { background: #276749; color: #9ae6b4; }
  .dot-D { background: #744210; color: #fbd38d; }
  .dot-L { background: #742a2a; color: #feb2b2; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)

data = load_model()

if data is None:
    st.error("⚠️ model.pkl not found! Please run training first.")
    st.code("python train_model.py", language="bash")
    st.stop()

clf          = data["clf"]
reg_home     = data["reg_home"]
reg_away     = data["reg_away"]
team_stats   = data["team_stats"]
FEATURE_COLS = data["feature_cols"]
TEAMS        = data["teams"]
ACCURACY     = data["accuracy"]
HOME_MAE     = data["home_mae"]
AWAY_MAE     = data["away_mae"]


# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────
TIER_MAP = {
    "Friendly": 1,
    "FIFA World Cup qualification": 2,
    "UEFA Euro qualification": 2,
    "Copa America qualification": 2,
    "Africa Cup of Nations qualification": 2,
    "FIFA World Cup": 3,
    "UEFA Euro": 3,
    "Copa America": 3,
    "Africa Cup of Nations": 3,
    "AFC Asian Cup": 3,
    "CONCACAF Gold Cup": 3,
}

def get_team_latest(team):
    stats = team_stats.get(team, pd.DataFrame())
    if stats.empty:
        return {"win_rate": 0.5, "gf": 1.2, "ga": 1.2, "pts": 1.5}
    latest = stats.dropna().iloc[-1] if not stats.dropna().empty else stats.iloc[-1]
    return {
        "win_rate": float(latest.get("roll_win_rate", 0.5) or 0.5),
        "gf":       float(latest.get("roll_gf", 1.2)       or 1.2),
        "ga":       float(latest.get("roll_ga", 1.2)       or 1.2),
        "pts":      float(latest.get("roll_pts", 1.5)      or 1.5),
    }

def get_form(team, n=10):
    raw = team_stats.get(team, pd.DataFrame())
    if raw.empty: return []
    results = []
    for _, row in raw.tail(n).iterrows():
        gf = row.get("gf", None)
        ga = row.get("ga", None)
        if gf is None or ga is None or pd.isna(gf) or pd.isna(ga): continue
        if gf > ga:   results.append("W")
        elif gf < ga: results.append("L")
        else:         results.append("D")
    return results

def make_features(home_team, away_team, is_neutral, tournament):
    h    = get_team_latest(home_team)
    a    = get_team_latest(away_team)
    tier = TIER_MAP.get(tournament, 2)
    feat = {
        "home_win_rate":   h["win_rate"],
        "home_gf":         h["gf"],
        "home_ga":         h["ga"],
        "home_pts":        h["pts"],
        "away_win_rate":   a["win_rate"],
        "away_gf":         a["gf"],
        "away_ga":         a["ga"],
        "away_pts":        a["pts"],
        "is_neutral":      int(is_neutral),
        "tournament_tier": tier,
        "win_rate_diff":   h["win_rate"] - a["win_rate"],
        "gf_diff":         h["gf"]       - a["gf"],
        "ga_diff":         h["ga"]       - a["ga"],
        "pts_diff":        h["pts"]      - a["pts"],
        "attack_strength": h["gf"]       + a["ga"],
        "defense_gap":     h["ga"]       - a["gf"],
    }
    return pd.DataFrame([feat])[FEATURE_COLS]

def form_html(results):
    html = '<div class="form-row">'
    for r in results:
        html += f'<div class="form-dot dot-{r}">{r}</div>'
    html += "</div>"
    return html


# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚽ Football Prediction System")
    st.markdown("---")
    st.markdown("### Select Teams")

    home_team = st.selectbox("🏠 Home Team", TEAMS,
                             index=TEAMS.index("Brazil") if "Brazil" in TEAMS else 0)
    away_team = st.selectbox("✈️  Away Team", TEAMS,
                             index=TEAMS.index("Argentina") if "Argentina" in TEAMS else 1)

    st.markdown("---")
    st.markdown("### Match Settings")
    tournament = st.selectbox("🏆 Tournament", list(TIER_MAP.keys()))
    is_neutral  = st.toggle("Neutral Venue", value=False)

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Match", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("### Model Info")
    st.metric("Accuracy",   f"{ACCURACY:.1%}")
    st.metric("Goals Error", f"±{(HOME_MAE + AWAY_MAE)/2:.2f}")
    st.caption("Random Forest · Trained on 19,885 matches")


# ─────────────────────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────────────────────
st.title("⚽ Football Prediction System")
st.caption("ML model trained on 49,000+ international matches · pandas + scikit-learn + streamlit")
st.markdown("---")

if home_team == away_team:
    st.warning("⚠️ Please select two different teams.")
    st.stop()

# ── Team Stats ────────────────────────────────────────────
st.markdown("### 📊 Team Statistics")

h_stats = get_team_latest(home_team)
a_stats = get_team_latest(away_team)
h_form  = get_form(home_team)
a_form  = get_form(away_team)

col1, col2 = st.columns(2)

with col1:
    st.markdown(f"#### {home_team} {'🏠' if not is_neutral else ''}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Win Rate",    f"{h_stats['win_rate']:.0%}")
    m2.metric("Goals/Game",  f"{h_stats['gf']:.2f}")
    m3.metric("Conceded/G",  f"{h_stats['ga']:.2f}")
    m4.metric("Pts/Game",    f"{h_stats['pts']:.2f}")
    if h_form:
        st.markdown("**Recent form (last 10):**")
        st.markdown(form_html(h_form), unsafe_allow_html=True)

with col2:
    st.markdown(f"#### {away_team} ✈️")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Win Rate",    f"{a_stats['win_rate']:.0%}")
    m2.metric("Goals/Game",  f"{a_stats['gf']:.2f}")
    m3.metric("Conceded/G",  f"{a_stats['ga']:.2f}")
    m4.metric("Pts/Game",    f"{a_stats['pts']:.2f}")
    if a_form:
        st.markdown("**Recent form (last 10):**")
        st.markdown(form_html(a_form), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────────────────
if predict_btn:
    st.markdown("---")
    st.markdown("### 🔮 Prediction Results")

    with st.spinner("Running ML models..."):
        X         = make_features(home_team, away_team, is_neutral, tournament)
        probs     = clf.predict_proba(X)[0]
        prob_dict = dict(zip(clf.classes_, probs))
        pred_home = max(0, round(float(reg_home.predict(X)[0]) * 2) / 2)
        pred_away = max(0, round(float(reg_away.predict(X)[0]) * 2) / 2)
        best      = max(prob_dict, key=prob_dict.get)
        conf      = prob_dict[best]

    # Verdict
    icon = "🏠" if best == "Home Win" else ("🤝" if best == "Draw" else "✈️")
    st.markdown(f"""
    <div class="verdict">
      <div class="verdict-title">Most Likely Outcome</div>
      <div class="verdict-text">{icon} &nbsp; {best} &nbsp;·&nbsp; {conf:.0%} confidence</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Probability cards
    c1, c2, c3 = st.columns(3)
    for col, (outcome, label, color, ico) in zip(
        [c1, c2, c3],
        [("Home Win", home_team, "#48bb78", "🏠"),
         ("Draw",     "Either",  "#ed8936", "🤝"),
         ("Away Win", away_team, "#fc8181", "✈️")]
    ):
        p = prob_dict.get(outcome, 0)
        col.markdown(f"""
        <div class="outcome-box">
          <div class="outcome-label">{outcome}</div>
          <div class="outcome-value" style="color:{color}">{p:.0%}</div>
          <div class="outcome-pct">{ico} {label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Bar chart
    st.markdown("**Probability Breakdown**")
    fig, ax = plt.subplots(figsize=(10, 1.6))
    fig.patch.set_facecolor("#1a1f2e")
    ax.set_facecolor("#1a1f2e")
    labels = ["Home Win", "Draw", "Away Win"]
    colors = ["#48bb78", "#ed8936", "#fc8181"]
    left = 0
    for l, c in zip(labels, colors):
        v = prob_dict.get(l, 0)
        ax.barh(0, v, left=left, color=c, height=0.5)
        if v > 0.08:
            ax.text(left + v/2, 0, f"{l}\n{v:.0%}", ha="center", va="center",
                    color="white", fontsize=10, fontweight="bold")
        left += v
    ax.set_xlim(0, 1)
    ax.axis("off")
    plt.tight_layout(pad=0)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # Scoreline
    st.markdown("---")
    st.markdown("### 🎯 Predicted Scoreline")
    c_l, c_m, c_r = st.columns([2, 1, 2])
    c_l.markdown(f"""
    <div style="text-align:center;padding:20px">
      <div style="font-size:14px;color:#718096">{home_team}</div>
      <div style="font-size:72px;font-weight:800;color:#48bb78">{int(pred_home)}</div>
    </div>""", unsafe_allow_html=True)
    c_m.markdown("""
    <div style="text-align:center;padding-top:40px;font-size:36px;color:#4a5568;font-weight:700">—</div>
    """, unsafe_allow_html=True)
    c_r.markdown(f"""
    <div style="text-align:center;padding:20px">
      <div style="font-size:14px;color:#718096">{away_team}</div>
      <div style="font-size:72px;font-weight:800;color:#fc8181">{int(pred_away)}</div>
    </div>""", unsafe_allow_html=True)
    st.caption("⚠️ Scoreline is a model estimate. Football is unpredictable!")

    # Radar chart
    st.markdown("---")
    st.markdown("### 📡 Team Strength Comparison")

    categories = ["Win Rate", "Goals Scored", "Defense\n(lower GA = better)", "Points/Game"]
    h_vals = [h_stats["win_rate"], min(h_stats["gf"]/3, 1),
              max(0, 1 - h_stats["ga"]/3), min(h_stats["pts"]/3, 1)]
    a_vals = [a_stats["win_rate"], min(a_stats["gf"]/3, 1),
              max(0, 1 - a_stats["ga"]/3), min(a_stats["pts"]/3, 1)]

    N      = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)] + [0]
    h_vals += h_vals[:1]
    a_vals += a_vals[:1]

    fig2, ax2 = plt.subplots(figsize=(5, 4), subplot_kw=dict(polar=True))
    fig2.patch.set_facecolor("#1a1f2e")
    ax2.set_facecolor("#1a1f2e")
    ax2.plot(angles, h_vals, "o-", lw=2, color="#48bb78", label=home_team)
    ax2.fill(angles, h_vals, alpha=0.2, color="#48bb78")
    ax2.plot(angles, a_vals, "o-", lw=2, color="#fc8181", label=away_team)
    ax2.fill(angles, a_vals, alpha=0.2, color="#fc8181")
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(categories, color="white", size=9)
    ax2.set_yticklabels([])
    ax2.spines["polar"].set_color("#2d3748")
    ax2.grid(color="#2d3748")
    ax2.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1),
               facecolor="#1a1f2e", edgecolor="#2d3748", labelcolor="white")
    _, col_mid, _ = st.columns([1, 2, 1])
    with col_mid:
        st.pyplot(fig2, use_container_width=True)
    plt.close()

# ─────────────────────────────────────────────────────────
# ABOUT
# ─────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("ℹ️ About this project"):
    st.markdown("""
    ### Football Prediction System

    Built with **Python · Pandas · Scikit-learn · Streamlit**

    | Component | Details |
    |-----------|---------|
    | Algorithm | Random Forest (300 trees) |
    | Training data | 19,885 matches (2000–2022) |
    | Test data | 4,398 matches (2022–2026) |
    | Classifier accuracy | ~48% (vs 33% random) |
    | Goals error (MAE) | ±1.0 goals |

    ### Features used
    Rolling stats over last 10 matches per team:
    win rate, goals scored, goals conceded, points per game,
    plus tournament tier and neutral venue flag.

    ### GitHub
    [github.com/YOUR_USERNAME/football_prediction_system](https://github.com)
    """)

"""
DEWE — Delay Early Warning Engine
ML Engine: XGBoost classifier for delay probability prediction
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ─── FEATURE COLUMNS USED BY THE MODEL ───────────────────────────────────────
FEATURE_COLS = [
    "spi_proxy",
    "float_criticality",
    "completion_momentum",
    "duration_risk",
    "late_start_flag",
    "near_critical",
    "critical",
    "wbs_depth",
    "resource_unloaded",
    "days_to_planned_finish",
    "schedule_variance_days",
    "planned_duration_elapsed",
    "pct_complete",
    "total_float_days",
]

FEATURE_LABELS = {
    "spi_proxy":                "Schedule Performance Index",
    "float_criticality":        "Float consumption rate",
    "completion_momentum":      "Completion momentum",
    "duration_risk":            "Activity duration risk",
    "late_start_flag":          "Late start flag",
    "near_critical":            "Near-critical path",
    "critical":                 "On critical path",
    "wbs_depth":                "WBS depth (operational level)",
    "resource_unloaded":        "Resource not assigned",
    "days_to_planned_finish":   "Days to planned finish",
    "schedule_variance_days":   "Schedule variance (days)",
    "planned_duration_elapsed": "Planned duration elapsed",
    "pct_complete":             "Percent complete",
    "total_float_days":         "Total float (days)",
}

# ─── SYNTHETIC TRAINING DATA GENERATOR ───────────────────────────────────────

def generate_training_data(n=2000, seed=42) -> pd.DataFrame:
    """
    Generate synthetic training data calibrated to real infra delay patterns.
    Delay archetypes based on UK highway / energy project research:
    - Critical path with low SPI → highest risk
    - Late starts on procurement activities → medium-high risk
    - Long-duration activities with resource gaps → medium risk
    - Activities with positive float and good SPI → low risk
    """
    rng = np.random.default_rng(seed)

    n_delayed = int(n * 0.38)  # 38% delay rate — calibrated to RIS2 programme stats
    n_ok = n - n_delayed

    def make_delayed(n):
        spi = rng.beta(3, 7, n) * 0.9          # skewed low
        float_crit = rng.beta(7, 2, n)          # mostly high (float consumed)
        momentum = rng.beta(2, 5, n)
        dur_risk = rng.beta(5, 3, n)
        late_start = rng.binomial(1, 0.65, n)
        near_crit = rng.binomial(1, 0.72, n)
        critical = rng.binomial(1, 0.45, n)
        wbs_depth = rng.uniform(0.4, 1.0, n)
        resource_unloaded = rng.binomial(1, 0.4, n)
        days_to_finish = rng.normal(-15, 30, n).astype(int)  # already overdue
        sched_var = rng.normal(-25, 20, n)                    # negative = behind
        dur_elapsed = rng.uniform(0.4, 1.0, n)
        pct_complete = np.clip(spi * dur_elapsed * 100 + rng.normal(0, 8, n), 0, 99)
        total_float = np.clip(rng.normal(1, 3, n), -5, 10)
        return dict(
            spi_proxy=spi, float_criticality=float_crit,
            completion_momentum=momentum, duration_risk=dur_risk,
            late_start_flag=late_start, near_critical=near_crit,
            critical=critical, wbs_depth=wbs_depth,
            resource_unloaded=resource_unloaded,
            days_to_planned_finish=days_to_finish,
            schedule_variance_days=sched_var,
            planned_duration_elapsed=dur_elapsed,
            pct_complete=pct_complete, total_float_days=total_float,
            delayed=1
        )

    def make_ok(n):
        spi = rng.beta(6, 3, n) * 0.5 + 0.7   # skewed high (0.7–1.2)
        float_crit = rng.beta(2, 6, n)          # mostly low
        momentum = rng.beta(6, 3, n)
        dur_risk = rng.beta(2, 5, n)
        late_start = rng.binomial(1, 0.08, n)
        near_crit = rng.binomial(1, 0.12, n)
        critical = rng.binomial(1, 0.08, n)
        wbs_depth = rng.uniform(0.2, 0.7, n)
        resource_unloaded = rng.binomial(1, 0.1, n)
        days_to_finish = rng.normal(40, 25, n).astype(int)
        sched_var = rng.normal(5, 10, n)
        dur_elapsed = rng.uniform(0.0, 0.8, n)
        pct_complete = np.clip(spi * dur_elapsed * 100 + rng.normal(0, 5, n), 0, 100)
        total_float = np.clip(rng.normal(18, 8, n), 0, 60)
        return dict(
            spi_proxy=spi, float_criticality=float_crit,
            completion_momentum=momentum, duration_risk=dur_risk,
            late_start_flag=late_start, near_critical=near_crit,
            critical=critical, wbs_depth=wbs_depth,
            resource_unloaded=resource_unloaded,
            days_to_planned_finish=days_to_finish,
            schedule_variance_days=sched_var,
            planned_duration_elapsed=dur_elapsed,
            pct_complete=pct_complete, total_float_days=total_float,
            delayed=0
        )

    df = pd.concat([
        pd.DataFrame(make_delayed(n_delayed)),
        pd.DataFrame(make_ok(n_ok)),
    ], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)

    # Add noise
    for col in ["spi_proxy", "float_criticality", "completion_momentum"]:
        df[col] = np.clip(df[col] + rng.normal(0, 0.03, len(df)), 0, 2)

    return df


# ─── MODEL ────────────────────────────────────────────────────────────────────

class DEWEModel:
    def __init__(self):
        self.model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            scale_pos_weight=1.7,   # slight upweight for delays (minority = higher cost)
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
        self.scaler = StandardScaler()
        self.metrics = {}
        self.feature_importance = {}
        self._trained = False

    def train(self, df: pd.DataFrame = None):
        if df is None:
            df = generate_training_data(n=3000)

        X = df[FEATURE_COLS].fillna(0).values
        y = df["delayed"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)

        self.model.fit(X_train_s, y_train,
                       eval_set=[(X_test_s, y_test)],
                       verbose=False)

        y_pred_proba = self.model.predict_proba(X_test_s)[:, 1]
        y_pred = (y_pred_proba >= 0.45).astype(int)

        self.metrics = {
            "AUC-ROC": round(roc_auc_score(y_test, y_pred_proba), 3),
            "Precision": round(precision_score(y_test, y_pred), 3),
            "Recall":    round(recall_score(y_test, y_pred), 3),
            "F1":        round(f1_score(y_test, y_pred), 3),
            "Train size": len(X_train),
            "Test size":  len(X_test),
        }

        importances = self.model.feature_importances_
        self.feature_importance = {
            FEATURE_LABELS.get(FEATURE_COLS[i], FEATURE_COLS[i]): round(float(v), 4)
            for i, v in enumerate(importances)
        }
        self._trained = True
        return self.metrics

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add delay_probability and risk_tier columns to schedule DataFrame."""
        if not self._trained:
            self.train()

        result = df.copy()
        available = [c for c in FEATURE_COLS if c in result.columns]
        missing = [c for c in FEATURE_COLS if c not in result.columns]

        X = result[available].fillna(0).copy()
        for c in missing:
            X[c] = 0
        X = X[FEATURE_COLS].values

        X_scaled = self.scaler.transform(X)
        proba = self.model.predict_proba(X_scaled)[:, 1]

        result["delay_probability"] = np.round(proba * 100, 1)
        result["risk_tier"] = result["delay_probability"].apply(_risk_tier)
        result["risk_rank"] = result["delay_probability"].rank(ascending=False, method="min").astype(int)

        result = result.sort_values("delay_probability", ascending=False).reset_index(drop=True)
        return result


def _risk_tier(p: float) -> str:
    if p >= 70:
        return "🔴 HIGH"
    elif p >= 40:
        return "🟡 MEDIUM"
    else:
        return "🟢 LOW"


# ─── INTERVENTION GENERATOR ───────────────────────────────────────────────────

INTERVENTION_RULES = [
    (lambda r: r.get("late_start_flag", 0) == 1 and r.get("critical", 0) == 1,
     "ESCALATE to PMO immediately — critical activity not started",
     "Recovery window closing. Same-week mobilisation required."),

    (lambda r: r.get("spi_proxy", 1) < 0.6 and r.get("total_float_days", 99) < 5,
     "Fast-track review: SPI critically low on near-critical activity",
     "Consider resequencing or parallel working to recover float."),

    (lambda r: r.get("resource_unloaded", 0) == 1 and r.get("delay_probability", 0) > 50,
     "Assign resources — activity at risk with no confirmed allocation",
     "Resource-less activities at >50% delay risk require owner assignment."),

    (lambda r: r.get("schedule_variance_days", 0) < -21,
     "Baseline update required — forecast overrun >3 weeks vs baseline",
     "Raise change event and update programme. Notify client PMO."),

    (lambda r: r.get("completion_momentum", 1) < 0.5 and r.get("near_critical", 0),
     "Momentum alert: near-critical activity falling behind planned rate",
     "Weekly progress check required. Identify blockers with contractor."),

    (lambda r: r.get("total_float_days", 99) <= 0,
     "Critical path alert — zero float remaining",
     "Any further delay directly impacts programme end date."),
]

def generate_intervention(row: dict) -> tuple:
    """Return (action, rationale) for a given activity row."""
    for condition, action, rationale in INTERVENTION_RULES:
        try:
            if condition(row):
                return action, rationale
        except Exception:
            pass
    if row.get("delay_probability", 0) > 40:
        return "Monitor weekly — elevated risk", "Review at next progress meeting."
    return "On track — standard monitoring", "No immediate action required."


def add_interventions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    interventions = [generate_intervention(row) for row in df.to_dict("records")]
    df["intervention"] = [i[0] for i in interventions]
    df["rationale"] = [i[1] for i in interventions]
    return df

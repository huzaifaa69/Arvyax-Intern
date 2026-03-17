"""
ArvyaX ML Pipeline — updated for real dataset
Emotional State Prediction + Intensity Estimation
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
import joblib
import os

# ─────────────────────────────────────────────
# 1. EMOTION LEXICON  (tuned for actual label set)
# ─────────────────────────────────────────────

EMOTION_LEXICON = {
    "calm": ["calm", "peaceful", "relaxed", "serene", "still", "quiet",
             "settled", "ease", "soft", "gentle", "tranquil", "slowed"],
    "restless": ["restless", "racing", "buzz", "fidgety", "unsettled",
                 "agitated", "distracted", "scattered", "unable", "keep"],
    "neutral": ["ok", "fine", "alright", "okay", "normal", "average",
                "nothing", "so-so", "just", "ordinary"],
    "focused": ["focused", "clear", "sharp", "motivated", "productive",
                "determined", "ready", "energized", "organized", "steps",
                "concentrate", "plan", "task"],
    "mixed": ["mixed", "between", "unsure", "both", "confused", "weird",
              "strange", "conflicted", "complex", "but", "yet", "however",
              "although", "though"],
    "overwhelmed": ["overwhelmed", "too much", "heavy", "swamped", "flooded",
                    "drowning", "anxious", "worried", "stressed", "panicking",
                    "chaotic", "mess", "lost"],
}

NEGATIONS = {"not", "no", "never", "nothing", "neither", "nor",
             "barely", "hardly", "scarcely", "without", "cant", "couldnt"}

def extract_text_features(texts):
    features = []
    for text in texts:
        text = str(text).lower().strip()
        words = set(re.findall(r'\b\w+\b', text))
        word_list = re.findall(r'\b\w+\b', text)

        feat = {}

        # Lexicon scores
        for emotion, keywords in EMOTION_LEXICON.items():
            feat[f"lex_{emotion}"] = sum(1 for w in keywords if w in words)

        # Negation
        feat["has_negation"] = int(bool(words & NEGATIONS))

        # Length signals
        feat["text_len"] = len(text)
        feat["word_count"] = len(word_list)
        feat["is_very_short"] = int(len(word_list) <= 4)

        # Punctuation
        feat["exclamation_count"] = text.count("!")
        feat["question_count"] = text.count("?")
        feat["ellipsis"] = int("..." in text)

        # Contrast/mixed signal words
        contrast_words = {"but", "yet", "however", "although", "though", "still", "despite"}
        feat["contrast_count"] = sum(1 for w in word_list if w in contrast_words)

        # Positive / negative polarity
        positive_words = {"good", "great", "nice", "love", "happy", "better",
                         "wonderful", "amazing", "settled", "clearer", "ready"}
        negative_words = {"bad", "terrible", "awful", "hate", "horrible",
                         "sad", "upset", "anxious", "stressed", "heavy"}
        feat["positive_count"] = sum(1 for w in word_list if w in positive_words)
        feat["negative_count"] = sum(1 for w in word_list if w in negative_words)
        feat["sentiment_balance"] = feat["positive_count"] - feat["negative_count"]

        features.append(feat)

    return pd.DataFrame(features).fillna(0)


# ─────────────────────────────────────────────
# 2. METADATA FEATURE ENGINEERING
# ─────────────────────────────────────────────

TIME_MAP = {"early_morning": 0, "morning": 1, "afternoon": 2, "evening": 3, "night": 4}

# previous_day_mood uses same label space as emotional_state
PREV_MOOD_MAP = {"calm": 4, "focused": 4, "neutral": 3, "mixed": 2,
                 "restless": 1, "overwhelmed": 0}

QUALITY_MAP = {"clear": 2, "vague": 1, "conflicted": 0}

FACE_MAP = {"calm_face": 4, "happy_face": 4, "neutral_face": 3,
            "tired_face": 2, "tense_face": 1, "none": 2}

def engineer_metadata(df):
    meta = pd.DataFrame(index=df.index)

    for col in ["sleep_hours", "energy_level", "stress_level", "duration_min"]:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce")
            meta[col] = series.fillna(series.median())
        else:
            meta[col] = 5.0

    meta["time_of_day_enc"] = df["time_of_day"].str.lower().map(TIME_MAP).fillna(2).astype(float)
    meta["prev_mood_enc"]   = df["previous_day_mood"].str.lower().map(PREV_MOOD_MAP).fillna(2).astype(float)
    meta["reflection_quality_enc"] = df["reflection_quality"].str.lower().map(QUALITY_MAP).fillna(1).astype(float)
    meta["face_enc"]        = df["face_emotion_hint"].str.lower().map(FACE_MAP).fillna(2).astype(float)
    meta["face_missing"]    = (df["face_emotion_hint"].str.lower() == "none").astype(float)

    # Interaction features
    meta["sleep_stress_ratio"]  = meta["sleep_hours"] / (meta["stress_level"] + 1)
    meta["energy_stress_diff"]  = meta["energy_level"] - meta["stress_level"]
    meta["recovery_need"]       = ((meta["stress_level"] > 6).astype(float) +
                                   (meta["sleep_hours"]  < 6).astype(float))
    meta["is_night"]            = (meta["time_of_day_enc"] >= 4).astype(float)
    meta["is_morning"]          = (meta["time_of_day_enc"] <= 1).astype(float)
    meta["high_stress_low_energy"] = ((meta["stress_level"] > 7) &
                                      (meta["energy_level"] < 3)).astype(float)

    # Ambience one-hot
    if "ambience_type" in df.columns:
        amb = pd.get_dummies(df["ambience_type"].str.lower(), prefix="amb")
        meta = pd.concat([meta, amb], axis=1)

    return meta.fillna(0).astype(float)


# ─────────────────────────────────────────────
# 3. COMBINED FEATURE MATRIX
# ─────────────────────────────────────────────

def build_feature_matrix(df, tfidf=None, fit=False):
    texts = df["journal_text"].fillna("").astype(str)

    if fit:
        tfidf = TfidfVectorizer(
            max_features=300,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            stop_words="english"
        )
        tfidf_matrix = tfidf.fit_transform(texts)
    else:
        tfidf_matrix = tfidf.transform(texts)

    text_feats = extract_text_features(texts)
    meta_feats = engineer_metadata(df)

    combined_dense = pd.concat([text_feats.reset_index(drop=True),
                                meta_feats.reset_index(drop=True)], axis=1)
    combined_sparse = hstack([tfidf_matrix,
                               csr_matrix(combined_dense.values.astype(float))])

    return combined_sparse, tfidf, combined_dense.columns.tolist()


# ─────────────────────────────────────────────
# 4. MAIN MODEL
# ─────────────────────────────────────────────

class ArvyaXModel:
    def __init__(self):
        self.tfidf         = None
        self.state_encoder = LabelEncoder()
        self.state_model   = None
        self.intensity_model = None
        self.feature_cols  = None

    def fit(self, train_df):
        print("🔧 Building features...")
        X, self.tfidf, self.feature_cols = build_feature_matrix(train_df, fit=True)

        # ── Emotional State ──
        y_state = self.state_encoder.fit_transform(
            train_df["emotional_state"].fillna("neutral"))
        self.state_model = GradientBoostingClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.08,
            subsample=0.8, min_samples_leaf=5, random_state=42)
        print("🧠 Training emotional state classifier...")
        self.state_model.fit(X, y_state)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.state_model, X, y_state,
                                    cv=cv, scoring="f1_macro")
        print(f"   State CV F1 (macro): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

        # ── Intensity (ordinal classification) ──
        y_int = train_df["intensity"].fillna(3).astype(int).clip(1, 5)
        self.intensity_model = GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.08,
            subsample=0.8, min_samples_leaf=5, random_state=42)
        print("📊 Training intensity model...")
        self.intensity_model.fit(X, y_int)
        int_scores = cross_val_score(self.intensity_model, X, y_int,
                                     cv=cv, scoring="f1_macro")
        print(f"   Intensity CV F1 (macro): {int_scores.mean():.3f} ± {int_scores.std():.3f}")
        return self

    def predict(self, test_df):
        X_test, _, _ = build_feature_matrix(test_df, tfidf=self.tfidf, fit=False)

        state_probs     = self.state_model.predict_proba(X_test)
        state_preds     = self.state_model.predict(X_test)
        predicted_states = self.state_encoder.inverse_transform(state_preds)

        intensity_probs = self.intensity_model.predict_proba(X_test)
        intensity_preds = self.intensity_model.predict(X_test)

        state_conf      = state_probs.max(axis=1)
        int_conf        = intensity_probs.max(axis=1)
        combined_conf   = (state_conf + int_conf) / 2

        texts        = test_df["journal_text"].fillna("").astype(str)
        is_short     = (texts.str.split().str.len() <= 4).values
        uncertain    = ((combined_conf < 0.45) | is_short).astype(int)

        return {
            "predicted_state":    predicted_states,
            "predicted_intensity": intensity_preds,
            "confidence":         combined_conf.round(3),
            "uncertain_flag":     uncertain,
            "state_probs":        state_probs,
            "intensity_probs":    intensity_probs,
        }

    def save(self, path="models/"):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.tfidf,           f"{path}/tfidf.pkl")
        joblib.dump(self.state_model,     f"{path}/state_model.pkl")
        joblib.dump(self.intensity_model, f"{path}/intensity_model.pkl")
        joblib.dump(self.state_encoder,   f"{path}/state_encoder.pkl")
        print(f"✅ Models saved to {path}/")

    def load(self, path="models/"):
        self.tfidf           = joblib.load(f"{path}/tfidf.pkl")
        self.state_model     = joblib.load(f"{path}/state_model.pkl")
        self.intensity_model = joblib.load(f"{path}/intensity_model.pkl")
        self.state_encoder   = joblib.load(f"{path}/state_encoder.pkl")
        return self


# ─────────────────────────────────────────────
# 5. TEXT-ONLY ABLATION MODEL
# ─────────────────────────────────────────────

class TextOnlyModel:
    def __init__(self):
        self.tfidf         = None
        self.state_encoder = LabelEncoder()
        self.model         = None

    def fit(self, train_df):
        texts = train_df["journal_text"].fillna("").astype(str)
        self.tfidf = TfidfVectorizer(max_features=300, ngram_range=(1,2),
                                     sublinear_tf=True, min_df=2)
        tfidf_matrix = self.tfidf.fit_transform(texts)
        text_feats   = extract_text_features(texts)
        X = hstack([tfidf_matrix,
                    csr_matrix(text_feats.values.astype(float))])
        y = self.state_encoder.fit_transform(
            train_df["emotional_state"].fillna("neutral"))
        self.model = GradientBoostingClassifier(n_estimators=200, random_state=42)
        self.model.fit(X, y)
        cv    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        score = cross_val_score(self.model, X, y, cv=cv,
                                scoring="f1_macro").mean()
        print(f"[Ablation] Text-only CV F1: {score:.3f}")
        return score

    def predict(self, test_df):
        texts = test_df["journal_text"].fillna("").astype(str)
        X     = hstack([self.tfidf.transform(texts),
                        csr_matrix(extract_text_features(texts).values.astype(float))])
        return self.state_encoder.inverse_transform(self.model.predict(X))

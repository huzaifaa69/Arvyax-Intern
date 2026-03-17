# ArvyaX ML Assignment — Emotional Guidance System

**Team ArvyaX · RevoltronX · Submitted by: [Huzaifaa Shaik]**

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python predict.py --train train.xlsx --test test.xlsx
# With ablation study:
python predict.py --train train.xlsx --test test.xlsx --ablation
# Optional Flask API:
python app.py
```

---

## 📁 File Structure

```
arvyax/
├── pipeline.py          # Feature engineering + model training
├── decision_engine.py   # What-to-do + when-to-do logic + messages
├── predict.py           # End-to-end runner → predictions.csv
├── app.py               # Optional Flask API (bonus)
├── requirements.txt
├── README.md
├── ERROR_ANALYSIS.md
└── EDGE_PLAN.md
```

---

## Part 1 & 2 — Emotional State + Intensity Prediction

### Label Space
`calm`, `restless`, `neutral`, `focused`, `mixed`, `overwhelmed` (6 classes)
Intensity: 1–5 ordinal

### Feature Engineering

**Text Features:**
- TF-IDF (300 tokens, 1–2 ngrams, sublinear TF)
- Emotion lexicon scores (6 custom categories aligned to label set)
- Negation detection
- Text length + word count (flags very short entries ≤4 words)
- Contrast word count (`but`, `yet`, `however` → `mixed` signal)
- Punctuation signals (`!`, `?`, `...`)
- Positive/negative polarity word count

**Metadata Features (ordinal-encoded):**
- `sleep_hours`, `energy_level`, `stress_level`, `duration_min`
- `time_of_day` → 0–4 (early_morning → night)
- `previous_day_mood` → 0–4 (overwhelmed → calm/focused)
- `reflection_quality` → 0–2 (conflicted → clear)
- `face_emotion_hint` → 0–4 (tense → calm/happy); `face_missing` flag

**Engineered Interaction Features:**
- `sleep_stress_ratio` = sleep / (stress + 1)
- `energy_stress_diff` = energy − stress
- `recovery_need` = stress>6 + sleep<6
- `high_stress_low_energy` boolean
- `is_night`, `is_morning` boolean flags

### Model: GradientBoostingClassifier

**Why GBT over others?**
- Handles mixed dense/sparse features natively
- Robust to label noise (soft-margin boosting)
- Provides calibrated class probabilities for uncertainty scoring
- Competitive accuracy without deep learning on tabular+text data

**CV Results (5-fold, macro F1):**
- Emotional state: **0.633 ± 0.018**
- Intensity: **0.240 ± 0.025**

### Intensity: Classification vs Regression

We treat intensity as **ordinal classification** (5 discrete classes), not regression.

**Reasoning:**
- Class probabilities → direct confidence scoring
- Preserves order awareness: adjacent-class errors (3 vs 4) are less penalised than (1 vs 5)
- Labels are subjective and noisy — MSE regression falsely implies continuous precision
- Allows the model to express uncertainty across classes (e.g. 40% class 3, 35% class 4)

---

## Part 3 — Decision Engine

A **rule-based engine** layered over model predictions.

### Priority Hierarchy
1. **Safety override**: stress ≥ 8 AND energy ≤ 3 → `box_breathing NOW`
2. **Uncertainty fallback**: confidence < 0.45 or very short text → `pause NOW`
3. **State + intensity rules**: match action to emotional need
4. **Time-of-day filter**: night/evening → suppress stimulating activities

### State → Action Mapping

| State | Intensity | Action | Timing |
|-------|-----------|--------|--------|
| overwhelmed | ≥4 | box_breathing | now |
| overwhelmed | <4 | grounding | within_15_min |
| restless | ≥4 | grounding | now |
| restless | <4 + high energy | movement | within_15_min |
| calm | high energy + morning/afternoon | deep_work | now |
| focused | morning/afternoon | deep_work | now |
| mixed | ≥4 | journaling | now |
| neutral | night/evening | rest | tonight |
| neutral | morning + high energy | deep_work | now |

---

## Part 4 — Uncertainty Modeling

**Confidence Score (0–1):**
```
confidence = (max(state_class_probs) + max(intensity_class_probs)) / 2
```

**Uncertain Flag (0 or 1) — set when ANY of:**
- `confidence < 0.45`
- `word_count ≤ 4` (too vague: "kinda calm...", "ok")
- Missing face emotion hint (`face_emotion_hint == "none"`) with low confidence

**On test set:** 38/120 (31.7%) flagged uncertain → action: `pause` + `now`

---

## Part 5 — Feature Importance (Top 10)

| Feature | Importance | Type |
|---------|-----------|------|
| text_len | 0.0473 | text |
| lex_focused | 0.0295 | text |
| sleep_stress_ratio | 0.0246 | metadata (engineered) |
| duration_min | 0.0205 | metadata |
| lex_neutral | 0.0193 | text |
| "lighter" (tfidf) | 0.0175 | text |
| "drained" (tfidf) | 0.0172 | text |
| word_count | 0.0159 | text |
| prev_mood_enc | 0.0157 | metadata |
| sleep_hours | 0.0148 | metadata |

**Key insight:** Text dominates the top features, but engineered metadata (`sleep_stress_ratio`, `energy_stress_diff`) outperforms raw numeric metadata, confirming that feature engineering adds real signal.

---

## Part 6 — Ablation Study

| Model | CV F1 (macro) |
|-------|--------------|
| Text-only | 0.612 |
| Text + Metadata (full) | 0.633 |
| **Delta** | **+0.021** |

Adding metadata gives a modest but consistent boost. The gain is larger for ambiguous/short-text inputs where metadata context (stress, sleep, energy) disambiguates state.

---

## Requirements

```
scikit-learn>=1.3
pandas>=2.0
numpy>=1.24
scipy>=1.10
joblib>=1.3
openpyxl>=3.1
flask>=3.0
```

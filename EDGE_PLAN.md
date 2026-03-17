# EDGE_PLAN.md — On-Device / Mobile Deployment Strategy

## Overview

ArvyaX targets a wellness mobile app. The ML system must run **fully on-device** — no cloud calls, low latency, privacy-preserving.

---

## Current Model Profile

| Component | Type | Approx Size |
|-----------|------|-------------|
| TF-IDF vectorizer | sklearn | ~0.3 MB |
| GradientBoosting (state) | sklearn | ~4–8 MB |
| GradientBoosting (intensity) | sklearn | ~3–6 MB |
| Decision engine | Python rules | ~5 KB |
| **Total** | | **~8–15 MB** |

This is already within mobile app size budgets (typical ML feature: ≤ 20 MB on-device).

---

## Deployment Approach

### Option A: ONNX Export (Recommended)

Convert sklearn models to ONNX format for cross-platform inference:

```python
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# Convert state model
onnx_model = convert_sklearn(
    model.state_model,
    initial_types=[("input", FloatTensorType([None, n_features]))]
)
with open("state_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())
```

**Benefits:**
- Works on Android (ONNX Runtime Mobile), iOS (Core ML conversion), and React Native
- 2–5x faster inference than pure Python
- Model size: ~3–6 MB after quantization
- Single runtime, multiple platforms

### Option B: TensorFlow Lite (Mobile-native)

Rebuild models in TF/Keras, export to `.tflite`:

```python
# TFLite model: simple MLP over feature vector
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

# Convert
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # quantize
tflite_model = converter.convert()
```

**Model size after int8 quantization:** ~1–2 MB
**Inference latency:** 10–30ms on mid-range phone

### Option C: Current sklearn (Python app / backend)

For a Python mobile backend (Kivy, BeeWare), the current `joblib` models work as-is. This is the simplest path for a demo/prototype.

---

## Feature Extraction on Device

The most compute-heavy part is text feature extraction. On-device approach:

1. **TF-IDF**: Pre-compute the vocabulary offline. On-device, apply the same tokenizer + lookup. The vocabulary (200 tokens) is ~5 KB.

2. **Lexicon scores**: Simple keyword matching — negligible compute.

3. **Metadata features**: Direct numeric operations — ~0.1ms.

**Total feature extraction latency:** < 5ms on any modern mobile CPU.

---

## Latency Budget

| Step | Time (estimate) |
|------|----------------|
| Text tokenization + TF-IDF | 3–8 ms |
| Lexicon feature extraction | 1–2 ms |
| Metadata engineering | < 1 ms |
| Model inference (ONNX) | 5–15 ms |
| Decision engine (rules) | < 1 ms |
| **Total end-to-end** | **~10–25 ms** |

This is well within the 200ms perceived-instant threshold.

---

## Model Size Optimizations

### Quantization
Apply int8 post-training quantization:
- GradientBoosting: float32 → int8 reduces size by ~4x
- Minimal accuracy loss (<1% F1) on this task

### Tree Pruning
Reduce number of estimators in GradientBoosting:
- Current: 200 trees → try 50–100 trees
- Size reduction: ~3–4x
- Latency reduction: ~3x
- Typically loses < 3% F1 on small datasets

### Vocabulary Pruning
Reduce TF-IDF vocabulary from 200 to 100 most important tokens:
- Size reduction: ~50%
- Minimal accuracy impact — top 100 tokens cover >90% of signal

### Distillation (Advanced)
Train a small MLP (2 layers, 64 units) to mimic GradientBoosting:
- Final model: ~0.3 MB
- Latency: < 5ms
- Accuracy: within 2–4% of teacher model

---

## Privacy Design

Running fully on-device means:
- Journal text **never leaves the device**
- No cloud API calls
- User emotional state is not transmitted to any server
- Model updates delivered via OTA (over-the-air) model file update, not via inference logging

---

## Offline Functionality

| Feature | Online | Offline |
|---------|--------|---------|
| Emotional prediction | ✅ | ✅ (on-device) |
| Decision engine | ✅ | ✅ (rules-based) |
| Supportive messages | ✅ | ✅ (local templates) |
| Model updates | ✅ | ❌ (requires sync) |
| Logging/analytics | ✅ | Queued, syncs later |

---

## Tradeoffs Summary

| Approach | Size | Latency | Accuracy | Complexity |
|----------|------|---------|----------|------------|
| sklearn + joblib | 10–15 MB | 50–200ms | Highest | Low |
| ONNX Runtime | 3–6 MB | 10–25ms | ~Same | Medium |
| TFLite int8 | 1–2 MB | 5–15ms | -1–3% | Medium |
| Distilled MLP | 0.3 MB | < 5ms | -3–5% | High |

**Recommended path for production:**
1. Start with ONNX export (fast, no retraining)
2. Ship as update once validated in production
3. Long-term: distilled MLP for flagship feature speed

---

## Handling Edge Cases On-Device

**Very short text ("ok", "fine"):**
- Detect `word_count ≤ 3` before inference
- Set `uncertain_flag = 1` immediately
- Skip model inference, go directly to safe fallback: `pause → now`
- Display: "We're not quite sure — take a moment for yourself"

**Missing metadata:**
- Impute with per-user historical averages (stored locally)
- If no history: use global medians baked into the model
- Set `uncertain_flag = 1` if > 2 fields missing

**Contradictory inputs:**
- Detect conflict: text_sentiment > 0 AND stress > 8 AND sleep < 4
- Set `uncertain_flag = 1`
- Log case for offline model improvement
- Default to physiological signal for safety decisions

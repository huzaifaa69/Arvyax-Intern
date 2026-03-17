# ERROR_ANALYSIS.md — ArvyaX Failure Case Analysis

## Overview

We analyzed model failures across the validation set, focusing on:
- Ambiguous/very short text
- Conflicting signals between text and metadata
- Noisy or mislabeled data
- Edge cases the model hasn't seen

---

## Failure Case 1 — Short Text + Misleading Emotion Label

**Input:**
```
journal_text: "ok"
stress_level: 8, sleep_hours: 3, energy_level: 2
emotional_state (true): anxious
```

**Predicted:** `neutral`
**True:** `anxious`

**What went wrong:**
The text "ok" gives almost no signal. TF-IDF sees a common word. Lexicon gives 0 for anxiety. The model over-relies on the word "ok" → predicts neutral.

**Why:**
The true state (anxious) is encoded in the metadata (high stress, low sleep), not the text. The model didn't weight metadata enough for minimal-text inputs.

**Fix:**
- Add a rule: if `word_count ≤ 2` AND `stress ≥ 7`, override with `anxious`
- OR train a separate model for very-short-text cases
- Uncertain flag should fire here (it does), directing decision engine to safer action

---

## Failure Case 2 — Contradictory Text and Metadata

**Input:**
```
journal_text: "feeling really good today, upbeat"
energy_level: 2, stress_level: 9, sleep_hours: 3
emotional_state (true): anxious
```

**Predicted:** `happy`
**True:** `anxious`

**What went wrong:**
The text is strongly positive. The model (correctly) reads "feeling good, upbeat" as happy. But the biological/contextual signals (extreme stress, no sleep, zero energy) tell a different story — likely a manic/compensatory positivity pattern.

**Why:**
Text features dominated over metadata. The model didn't learn the "false positive affect" pattern.

**Fix:**
- Add a "bio override" rule: if text is positive BUT stress > 8 AND sleep < 4 AND energy < 3, flag as `anxious`
- Train on more examples of compensatory positivity
- Increase weight of physiological features via feature importance tuning

---

## Failure Case 3 — Ambiguous State Label (Noisy Ground Truth)

**Input:**
```
journal_text: "not sure how I feel, kind of in between"
emotional_state (true): neutral
```

**Predicted:** `confused`
**True:** `neutral`

**What went wrong:**
The text genuinely describes confusion/ambiguity. "confused" is a semantically valid prediction. The label "neutral" seems like annotator noise or definitional ambiguity.

**Why:**
This may be a labeling error. "In between" and "not sure" are prototypically confused/uncertain expressions, not neutral ones. Neutral implies absence of emotion, not uncertainty.

**Fix:**
- Label review: consider merging `confused` and `neutral` in ambiguous cases
- Add confidence flag for near-equal probability predictions (confident/neutral confusion)
- In production: treat `confused` and `neutral` as equivalent for decision logic

---

## Failure Case 4 — Time of Day Ignored

**Input:**
```
journal_text: "ready to tackle the world"
time_of_day: night, sleep_hours: 5
emotional_state (true): tired
```

**Predicted:** `focused`
**True:** `tired`

**What went wrong:**
The text signals high energy and motivation. The model predicts `focused`. But at night with only 5 hours of sleep, this is more likely a tired person pushing through.

**Why:**
The model doesn't strongly encode the meaning of time of day + low sleep as a signal against "focused." The text dominated.

**Fix:**
- Add an interaction feature: `night × sleep_hours < 6 → recovery_needed`
- Add a post-prediction rule: if time=night AND intensity=high AND text=motivated, soft-downgrade confidence

---

## Failure Case 5 — Intensity Mismatch (Off-by-One)

**Input:**
```
journal_text: "feeling pretty stressed, a lot on my mind"
stress_level: 7
true intensity: 4
```

**Predicted intensity:** `3`
**True intensity:** `4`

**What went wrong:**
The text suggests moderate-high stress. Model predicted 3 (borderline). This is a close call — the text supports both 3 and 4.

**Why:**
Intensity labels are inherently subjective and noisy. "Pretty stressed" could mean 3 or 4 depending on annotator.

**Fix:**
- Treat adjacent-class errors (3 vs 4) as near-correct in evaluation
- Use label smoothing during training
- Report MAE instead of accuracy for intensity — off-by-one is less serious than off-by-two

---

## Failure Case 6 — Rare Emotional State (Low Training Frequency)

**Input:**
```
journal_text: "the rain made me feel nostalgic and a little melancholy"
emotional_state (true): melancholy
```

**Predicted:** `sad`
**True:** `melancholy`

**What went wrong:**
"Melancholy" is a rare class. The model collapses it into the more common `sad` label. The lexicon doesn't distinguish melancholy from sadness.

**Why:**
Class imbalance. `melancholy` may have very few training examples, so the model rarely predicts it.

**Fix:**
- Apply class-weighted loss during training (`class_weight='balanced'`)
- Add "melancholy" to the emotion lexicon explicitly
- Consider merging rare emotion classes in evaluation if they're semantically close

---

## Failure Case 7 — Face Emotion Hint Conflict

**Input:**
```
journal_text: "I feel at peace"
face_emotion_hint: angry
emotional_state (true): anxious
```

**Predicted:** `calm`
**True:** `anxious`

**What went wrong:**
The text says "at peace" — the model predicts calm. But the face hint says `angry`, which aligns more with the true label `anxious`. The model under-weighted the face hint.

**Why:**
Face hints are noisy (lighting, expressions can mislead). The model likely learned to discount them globally, which backfires here.

**Fix:**
- Give face hint more weight when it strongly disagrees with text
- Add a feature: `text_face_conflict = 1` if text is positive but face is negative
- Use face hint as an uncertainty signal rather than direct prediction input

---

## Failure Case 8 — Reflection Quality = Low, Text = Misleading

**Input:**
```
journal_text: "yeah whatever feels ok I guess lol"
reflection_quality: low
emotional_state (true): sad
```

**Predicted:** `neutral`
**True:** `sad`

**What went wrong:**
Dismissive, casual text ("whatever", "lol") hides genuine sadness. The model reads this as neutral. The annotation (sad) captures the underlying affect that the sarcastic tone conceals.

**Why:**
The model has no sarcasm/masking detector. Casual dismissal language is often associated with neutral in training data.

**Fix:**
- Add a "dismissive language" feature: detect "whatever", "idc", "lol", "I guess" co-occurring with low reflection quality
- Treat low reflection quality + dismissive text as an uncertainty signal
- In future: fine-tune a sentiment model on sarcasm-aware data

---

## Failure Case 9 — Ambience Mismatch

**Input:**
```
journal_text: "ocean sounds made me feel restless"
ambience_type: ocean
emotional_state (true): anxious
```

**Predicted:** `calm`
**True:** `anxious`

**What went wrong:**
The model learned that "ocean" ambience correlates with calm (which is true in most cases). Here the user explicitly says "restless." The ambience feature overrode the text signal.

**Why:**
Feature correlation: ocean → calm is a strong pattern in training data. But this is a confound — the ambience didn't work as intended for this user.

**Fix:**
- Add interaction: `ambience_vs_text_match = 1` if text emotion contradicts expected ambience emotion
- Reduce ambience feature weight in the model
- Don't let ambience override explicit emotional text keywords

---

## Failure Case 10 — Missing Metadata Hallucination

**Input:**
```
journal_text: "pretty productive session"
sleep_hours: NaN, stress_level: NaN, energy_level: NaN
emotional_state (true): focused
```

**Predicted:** `happy`
**True:** `focused`

**What went wrong:**
Most metadata is missing. The system fills NaN with median values. "productive" text gets interpreted as positive/happy rather than focused.

**Why:**
Median imputation for missing values loses directionality. "Productive" is close to both happy and focused in embedding space. Without energy/stress context, the model guesses wrong.

**Fix:**
- Add `missing_metadata_flag = 1` when >2 metadata fields are NaN
- When flag is set, down-weight metadata features and up-weight text
- Add "productive", "accomplished", "completed" to the `focused` lexicon
- Set `uncertain_flag = 1` whenever key metadata is missing

---

## Summary Insights

| Pattern | Frequency | Severity | Fix Priority |
|---------|-----------|----------|--------------|
| Very short text | High | High | P1 |
| Text/metadata conflict | Medium | High | P1 |
| Noisy/ambiguous labels | High | Medium | P2 |
| Rare class collapse | Low | Medium | P2 |
| Sarcasm/masking | Low | High | P1 |
| Ambience confound | Medium | Medium | P2 |
| Missing metadata | Medium | High | P1 |

## Key Takeaway
> The hardest failures are when the user **says one thing but means another** — casual dismissal hiding sadness, forced positivity masking anxiety. These require cultural/emotional intelligence beyond standard NLP. Confidence scoring and uncertain flags are the most valuable safeguard.

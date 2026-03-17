"""
ArvyaX Decision Engine — tuned for actual label set
States: calm, restless, neutral, focused, mixed, overwhelmed
"""

# ── Action catalog ──
ACTIONS = ["box_breathing","journaling","grounding","deep_work","yoga",
           "sound_therapy","light_planning","rest","movement","pause"]

TIMING  = ["now","within_15_min","later_today","tonight","tomorrow_morning"]

def decide(predicted_state, intensity, stress_level, energy_level,
           time_of_day, uncertain=0):
    state    = str(predicted_state).lower().strip()
    time     = str(time_of_day).lower().strip()
    intensity= int(intensity)
    stress   = float(stress_level)  if stress_level  is not None else 5.0
    energy   = float(energy_level)  if energy_level  is not None else 5.0

    # ── SAFETY OVERRIDE ──
    if stress >= 8 and energy <= 3:
        return {"what_to_do": "box_breathing", "when_to_do": "now",
                "rationale": "High stress + low energy: immediate calming needed."}

    # ── UNCERTAIN fallback ──
    if uncertain == 1:
        return {"what_to_do": "pause", "when_to_do": "now",
                "rationale": "Signal ambiguous — a mindful pause helps clarify."}

    # ── OVERWHELMED ──
    if state == "overwhelmed":
        if intensity >= 4:
            action, timing = "box_breathing", "now"
        else:
            action, timing = "grounding", "within_15_min"

    # ── RESTLESS ──
    elif state == "restless":
        if intensity >= 4:
            action, timing = "grounding", "now"
        elif energy >= 6:
            action, timing = "movement", "within_15_min"
        else:
            action, timing = "journaling", "within_15_min"

    # ── CALM ──
    elif state == "calm":
        if energy >= 6:
            action = "deep_work" if time in ("morning","afternoon","early_morning") else "light_planning"
            timing = "now" if time in ("morning","afternoon","early_morning") else "within_15_min"
        else:
            action, timing = "light_planning", "within_15_min"

    # ── FOCUSED ──
    elif state == "focused":
        action = "deep_work" if time in ("morning","afternoon","early_morning") else "light_planning"
        timing = "now" if time in ("morning","afternoon","early_morning") else "tomorrow_morning"

    # ── MIXED ──
    elif state == "mixed":
        if intensity >= 4:
            action, timing = "journaling", "now"
        else:
            action, timing = "pause", "within_15_min"

    # ── NEUTRAL ──
    elif state == "neutral":
        if stress > 6:
            action, timing = "light_planning", "within_15_min"
        elif energy >= 6:
            action = "deep_work" if time in ("morning","afternoon","early_morning") else "rest"
            timing = "now" if time in ("morning","afternoon","early_morning") else "tonight"
        elif time in ("night","evening"):
            action, timing = "rest", "tonight"
        else:
            action, timing = "pause", "now"

    else:
        action, timing = "pause", "within_15_min"

    # ── TIME-OF-DAY OVERRIDES ──
    if time in ("night","evening") and action in ("deep_work","movement"):
        action, timing = "rest", "tonight"
    if time in ("morning","early_morning") and action == "rest" and state not in ("overwhelmed",):
        action, timing = "light_planning", "within_15_min"

    return {"what_to_do": action, "when_to_do": timing,
            "rationale": f"state={state}, intensity={intensity}, stress={stress:.0f}, energy={energy:.0f}, time={time}"}


MESSAGE_TEMPLATES = {
    "box_breathing":  "You seem to be carrying a lot. Let's slow things down — try box breathing to reset your nervous system.",
    "journaling":     "Your thoughts seem tangled or conflicted. Writing them out can bring clarity and perspective.",
    "grounding":      "You seem unsettled. A quick grounding exercise will bring you back to the present moment.",
    "deep_work":      "You're in a great state to focus. Channel this energy into something meaningful — now's the time.",
    "yoga":           "Your body and mind could use some gentle reconnection. A short yoga session will help.",
    "sound_therapy":  "Sometimes sound is the softest healer. Let calming audio carry you somewhere better.",
    "light_planning": "You're in a steady place. A little light planning now sets you up for a smoother day.",
    "rest":           "Your body is asking for a break. Honor that — rest is productive too.",
    "movement":       "Some physical movement could shift your energy. A short walk or stretch can work wonders.",
    "pause":          "Take a breath. You don't have to figure it all out right now — just pause and be present.",
}

def generate_message(state, action, intensity, uncertain=0):
    if uncertain:
        return "It's okay not to have all the answers right now. Take it one moment at a time."
    base = MESSAGE_TEMPLATES.get(action, "Take a moment for yourself.")
    if intensity >= 4:
        base = "It sounds like things are pretty intense right now. " + base
    return base


def apply_decision_engine(df, predictions):
    what_list, when_list, msg_list = [], [], []
    df_reset = df.reset_index(drop=True)
    for i in range(len(df_reset)):
        row    = df_reset.iloc[i]
        result = decide(
            predicted_state = predictions["predicted_state"][i],
            intensity       = int(predictions["predicted_intensity"][i]),
            stress_level    = row.get("stress_level", 5),
            energy_level    = row.get("energy_level", 5),
            time_of_day     = row.get("time_of_day", "morning"),
            uncertain       = int(predictions["uncertain_flag"][i]),
        )
        msg = generate_message(
            state     = predictions["predicted_state"][i],
            action    = result["what_to_do"],
            intensity = int(predictions["predicted_intensity"][i]),
            uncertain = int(predictions["uncertain_flag"][i]),
        )
        what_list.append(result["what_to_do"])
        when_list.append(result["when_to_do"])
        msg_list.append(msg)
    return what_list, when_list, msg_list

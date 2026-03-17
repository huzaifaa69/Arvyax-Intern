"""
ArvyaX Lightweight Conversational Model (SLM)
A small rule + template based conversational model that:
- Understands follow-up questions about predictions
- Explains recommendations in natural language
- Handles clarification requests
- Works fully offline, no external APIs
"""

import re
from decision_engine import generate_message, decide

# ─────────────────────────────────────────────
# INTENT DETECTION
# ─────────────────────────────────────────────

INTENTS = {
    "why_state": [
        r"why (did you|do you) (say|predict|think)",
        r"why (am i|is my state)",
        r"how did you (decide|determine|figure)",
        r"what made you (think|say)",
        r"explain (the|my) (state|prediction|result)",
    ],
    "why_action": [
        r"why (box breathing|journaling|grounding|deep work|rest|movement|pause|yoga|sound)",
        r"why (should i|do i need to)",
        r"what is (box breathing|journaling|grounding|yoga|sound therapy)",
        r"how (do i|to do|does)",
        r"explain (the )?recommendation",
    ],
    "what_is": [
        r"what is (box breathing|grounding|sound therapy|journaling)",
        r"what does (that|this) mean",
        r"i don.t (know|understand) what",
    ],
    "when_clarify": [
        r"when (exactly|should i|do i)",
        r"what does (now|within 15|later|tonight|tomorrow) mean",
        r"how long",
        r"how many minutes",
    ],
    "feeling_bad": [
        r"(i feel|feeling) (really|very|so|extremely)? (bad|terrible|awful|worse|horrible)",
        r"(this isn.t|not) helping",
        r"(i|im) (struggling|suffering|can.t cope)",
    ],
    "thank": [
        r"thank(s| you)",
        r"that.s (helpful|great|good|nice)",
        r"(awesome|perfect|got it|understood|makes sense)",
    ],
    "retry": [
        r"(try again|redo|new|another|different) (reflection|entry|input|session)",
        r"(i want to|let me) (try|write|enter) (again|another)",
        r"reset",
    ],
    "greeting": [
        r"^(hi|hello|hey|good (morning|afternoon|evening|night))[\s!.?]*$",
        r"^(what can you do|help|what are you)[\s?]*$",
    ],
}

def detect_intent(text):
    text = text.lower().strip()
    for intent, patterns in INTENTS.items():
        for pattern in patterns:
            if re.search(pattern, text):
                return intent
    return "unknown"


# ─────────────────────────────────────────────
# EXPLANATION TEMPLATES
# ─────────────────────────────────────────────

STATE_EXPLANATIONS = {
    "calm": "Your reflection used calming language and your physiological signals (sleep, stress, energy) were in a balanced range. That pattern typically indicates a calm emotional state.",
    "restless": "Your text contained signals of unsettledness or racing thoughts, and your stress or energy levels suggested some internal tension — which points to restlessness.",
    "neutral": "Your reflection was relatively balanced with no strong emotional signals either way, and your contextual signals were in the middle range.",
    "focused": "Your language showed clarity and purpose, and your energy-to-stress ratio was positive — a pattern strongly associated with a focused state.",
    "mixed": "Your reflection contained contrasting signals — words suggesting both positive and negative feelings, often with contrast words like 'but' or 'yet'. Combined with your contextual data, this pointed to a mixed emotional state.",
    "overwhelmed": "Your reflection, combined with elevated stress levels and/or low energy and sleep signals, indicated you may be carrying more than feels comfortable right now.",
}

ACTION_EXPLANATIONS = {
    "box_breathing": "Box breathing (inhale 4s → hold 4s → exhale 4s → hold 4s) is a clinically proven technique to activate the parasympathetic nervous system. It directly counters the fight-or-flight response, making it ideal when you're overwhelmed or highly stressed.",
    "journaling": "When your thoughts are mixed or tangled, externalising them on paper reduces cognitive load and helps you identify patterns. It's particularly useful when your emotional state is conflicted or unclear.",
    "grounding": "Grounding (e.g., 5-4-3-2-1 technique: name 5 things you see, 4 you feel, 3 you hear...) anchors you in the present moment and reduces restless or anxious energy.",
    "deep_work": "You're in an optimal cognitive state right now. Deep work — focused, uninterrupted effort — is most productive when your energy is high and stress is low. Use this window.",
    "yoga": "Gentle yoga reconnects body and mind through breath and movement. It's effective when you need to shift energy without overstimulating yourself.",
    "sound_therapy": "Sound therapy (binaural beats, nature sounds, or calming music) works through auditory entrainment — your brain's frequency naturally synchronises with calming audio inputs.",
    "light_planning": "Light planning involves writing 2-3 priorities for the next few hours — not a full to-do list. It gives your mind a gentle structure without adding pressure.",
    "rest": "Rest isn't passive — it's active recovery. Your signals indicate your body and mind need to restore. Fighting that often makes the next day harder.",
    "movement": "Even 5-10 minutes of physical movement releases endorphins and shifts stagnant energy. It's particularly effective for restless states where mental tools haven't yet worked.",
    "pause": "When signals are ambiguous or conflicting, the most useful thing is to stop and observe rather than act. A mindful pause helps you reconnect with what you actually need.",
}

WHEN_EXPLANATIONS = {
    "now": "The recommendation is for right now because your current state would benefit most from immediate action — waiting could allow the emotional pattern to deepen.",
    "within_15_min": "Within the next 15 minutes — give yourself a brief transition period, but don't let the moment pass. Your window of receptiveness is open.",
    "later_today": "You have some buffer. Complete what you're currently doing, then create space for this activity in your afternoon or early evening.",
    "tonight": "Evening or night is the right time for this — it aligns with natural wind-down rhythms and will set you up for better sleep and a stronger tomorrow.",
    "tomorrow_morning": "Your best window for this activity is tomorrow morning when you're fresh. Use tonight to rest and arrive at it with full capacity.",
}


# ─────────────────────────────────────────────
# CONVERSATIONAL MODEL CLASS
# ─────────────────────────────────────────────

class ArvyaXSLM:
    """
    Lightweight Conversational Model for ArvyaX.
    Maintains session context and handles follow-up questions.
    """

    def __init__(self):
        self.context = {}   # stores last prediction result
        self.history = []   # conversation history

    def set_context(self, prediction_result: dict, metadata: dict = None):
        """Call this after each ML prediction to give the SLM context."""
        self.context = {
            "state":     prediction_result.get("predicted_state", "unknown"),
            "intensity": prediction_result.get("predicted_intensity", 3),
            "confidence":prediction_result.get("confidence", 0.5),
            "uncertain": prediction_result.get("uncertain_flag", 0),
            "what":      prediction_result.get("what_to_do", "pause"),
            "when":      prediction_result.get("when_to_do", "now"),
            "message":   prediction_result.get("supportive_message", ""),
            "metadata":  metadata or {},
        }

    def respond(self, user_input: str) -> str:
        """Generate a conversational response to a user message."""
        user_input = user_input.strip()
        self.history.append({"role": "user", "content": user_input})

        intent   = detect_intent(user_input)
        response = self._generate_response(intent, user_input)

        self.history.append({"role": "assistant", "content": response})
        return response

    def _generate_response(self, intent: str, user_input: str) -> str:
        ctx = self.context

        if intent == "greeting":
            return (
                "Hi! I'm ArvyaX, your emotional guidance companion. 🌿\n"
                "Write a short reflection about how you're feeling, fill in your "
                "sleep, stress and energy levels, and I'll help you understand "
                "your emotional state and decide what to do next.\n\n"
                "What's on your mind right now?"
            )

        if not ctx:
            return (
                "I don't have a prediction to explain yet. "
                "Please write a reflection first and hit 'Analyse My State'."
            )

        if intent == "why_state":
            explanation = STATE_EXPLANATIONS.get(
                ctx["state"],
                f"The model detected a pattern consistent with '{ctx['state']}' based on your text and contextual signals."
            )
            conf_pct = int(float(ctx["confidence"]) * 100)
            uncertain_note = (
                " That said, confidence was low — so treat this as a starting point, not a diagnosis."
                if ctx["uncertain"] else ""
            )
            return (
                f"Your state was predicted as **{ctx['state']}** with {conf_pct}% confidence.\n\n"
                f"{explanation}{uncertain_note}"
            )

        if intent == "why_action":
            explanation = ACTION_EXPLANATIONS.get(
                ctx["what"],
                f"{ctx['what'].replace('_',' ')} was chosen as the best-fit activity for your current state."
            )
            return (
                f"I recommended **{ctx['what'].replace('_',' ')}** because:\n\n"
                f"{explanation}\n\n"
                f"Given your state ({ctx['state']}, intensity {ctx['intensity']}/5), "
                f"this is the action most likely to help you shift toward a better place."
            )

        if intent == "what_is":
            # Extract the activity from user input
            for action in ACTION_EXPLANATIONS:
                if action.replace("_", " ") in user_input.lower() or action in user_input.lower():
                    return f"**{action.replace('_',' ').title()}**\n\n{ACTION_EXPLANATIONS[action]}"
            return (
                f"Could you clarify which activity you'd like me to explain? "
                f"I recommended **{ctx['what'].replace('_',' ')}** for you — want me to explain that one?"
            )

        if intent == "when_clarify":
            explanation = WHEN_EXPLANATIONS.get(
                ctx["when"],
                f"'{ctx['when']}' is the suggested timing based on your current state and time of day."
            )
            return f"**When: {ctx['when'].replace('_',' ')}**\n\n{explanation}"

        if intent == "feeling_bad":
            return (
                "I hear you — it sounds like things are tough right now. 💙\n\n"
                f"That's exactly why I suggested {ctx['what'].replace('_',' ')} — "
                f"even a small step can shift the momentum.\n\n"
                "If you're in serious distress, please reach out to someone you trust "
                "or a mental health professional. You don't have to navigate this alone."
            )

        if intent == "thank":
            return (
                "You're welcome. 🌿 Take it one step at a time. "
                "Come back anytime you want to check in with yourself."
            )

        if intent == "retry":
            self.context = {}
            return "Of course! Clear your reflection and write a new one — I'll analyse it fresh."

        # Unknown intent — general contextual response
        if ctx:
            return (
                f"Based on your reflection, you seem **{ctx['state']}** (intensity {ctx['intensity']}/5). "
                f"My suggestion is to try **{ctx['what'].replace('_',' ')}** — {ctx['when'].replace('_',' ')}.\n\n"
                f"{ctx['message']}\n\n"
                "Feel free to ask me *why* I made this recommendation, or *what* the activity involves."
            )

        return (
            "I'm not sure I understood that. Try asking:\n"
            "- 'Why did you predict this state?'\n"
            "- 'Why are you recommending this activity?'\n"
            "- 'What is box breathing?'\n"
            "- 'When exactly should I do this?'"
        )

    def clear(self):
        self.context = {}
        self.history = []


# ─────────────────────────────────────────────
# CLI CHAT DEMO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🌿 ArvyaX Conversational SLM")
    print("=" * 40)
    print("This is a lightweight local conversational model.")
    print("Type 'quit' to exit.\n")

    slm = ArvyaXSLM()

    # Simulate a prediction result for demo
    demo_prediction = {
        "predicted_state":    "restless",
        "predicted_intensity": 4,
        "confidence":         0.72,
        "uncertain_flag":     0,
        "what_to_do":         "grounding",
        "when_to_do":         "now",
        "supportive_message": "It sounds like things are pretty intense right now. You seem unsettled. A quick grounding exercise will bring you back to the present moment.",
    }
    slm.set_context(demo_prediction, metadata={"stress_level": 7, "energy_level": 4})

    print("📋 Demo prediction loaded:")
    print(f"   State: {demo_prediction['predicted_state']} | Action: {demo_prediction['what_to_do']} | When: {demo_prediction['when_to_do']}\n")
    print("Try asking: 'why did you predict this?' or 'what is grounding?'\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in ("quit", "exit", "q"):
                print("ArvyaX: Take care. 🌿")
                break
            if not user_input:
                continue
            response = slm.respond(user_input)
            print(f"\nArvyaX: {response}\n")
        except KeyboardInterrupt:
            print("\nArvyaX: Take care. 🌿")
            break

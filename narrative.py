"""
narrative.py
-------------
OPTIONAL module: turns a flagged user's risk data into one plain-English
sentence using the Anthropic API. Explicitly designed to fail gracefully
-- if there's no API key, no internet, or the `anthropic` package isn't
installed, the rest of CorrelateX must keep working perfectly. This
module is a garnish, not a dependency.

SETUP (only needed if you want this feature)
-----------------------------------------------
1. pip install anthropic --break-system-packages
2. Set an environment variable before launching Streamlit:
       export ANTHROPIC_API_KEY="your-key-here"      (Mac/Linux)
       set ANTHROPIC_API_KEY=your-key-here            (Windows cmd)
3. In the dashboard sidebar, toggle "Enable AI narrative summaries" on.

If you skip all of this, the toggle will simply show a small caption
saying the narrative is unavailable, and every other feature (scores,
reasons, timeline) works exactly the same.

HONESTY NOTE FOR JUDGES
--------------------------
This step does NOT do any detection -- IsolationForest and the fusion
formula in risk_engine.py have already made every decision by the time
this file runs. All this does is take numbers/strings we already
computed and ask an LLM to phrase them as one readable sentence. If a
judge asks "does the AI decide who's risky?" -- no, plain statistics
and a transparent formula do; the LLM only narrates the result.
"""

import os

NARRATIVE_AVAILABLE = False
_client = None

try:
    import anthropic
    _api_key = os.environ.get("ANTHROPIC_API_KEY")
    if _api_key:
        _client = anthropic.Anthropic(api_key=_api_key)
        NARRATIVE_AVAILABLE = True
except ImportError:
    # `anthropic` package not installed -- perfectly fine, feature just
    # stays off. See setup instructions above.
    pass


def generate_narrative(user_id, role, auth_reason, txn_reason,
                        fused_score, time_proximity_bonus, model="claude-sonnet-4-6"):
    """
    Builds a single plain-English sentence summarizing why a user was
    flagged, using ONLY the facts risk_engine.py already computed (no
    new judgment is introduced -- the prompt explicitly forbids adding
    claims beyond the given facts, to avoid the LLM inventing detail
    that wasn't actually in the data).

    Returns None on ANY failure (no key, no package, network error,
    rate limit, etc.) so the caller in app.py can fall back cleanly.
    """
    if not NARRATIVE_AVAILABLE or _client is None:
        return None

    proximity_note = (
        "The suspicious login and suspicious transaction happened close together in time."
        if time_proximity_bonus >= 50 else
        "The suspicious login and suspicious transaction did not happen close together in time."
    )

    prompt = (
        "You are summarizing an insider-threat risk alert for a security analyst. "
        "Using ONLY the facts below, write exactly ONE plain-English sentence "
        "(no more than 30 words) describing why this user was flagged. "
        "Do not invent any detail not given below. Do not use the word 'score'.\n\n"
        f"User: {user_id}, role: {role}\n"
        f"Auth anomaly reason: {auth_reason}\n"
        f"Transaction anomaly reason: {txn_reason}\n"
        f"{proximity_note}\n"
        f"Overall fused risk level (0-100): {fused_score:.0f}\n"
    )

    try:
        response = _client.messages.create(
            model=model,
            max_tokens=120,
            messages=[{"role": "user", "content": prompt}],
        )
        text_blocks = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        summary = " ".join(text_blocks).strip()
        return summary if summary else None
    except Exception:
        # Network error, invalid key, rate limit, etc. -- fail silently,
        # app.py already has a caption explaining the fallback.
        return None


if __name__ == "__main__":
    # Quick manual test: python3 narrative.py
    if not NARRATIVE_AVAILABLE:
        print("Narrative unavailable: set ANTHROPIC_API_KEY and `pip install anthropic` to test this.")
    else:
        example = generate_narrative(
            user_id="U0144", role="IT_admin",
            auth_reason="login from unusual country (France, usual=Singapore); unusual login hour (3:00, usual~8:00)",
            txn_reason="file_export of 2,435MB (user avg=1,296MB) to external_unknown",
            fused_score=99.7, time_proximity_bonus=100.0,
        )
        print(example or "Narrative call failed -- see exception handling above.")

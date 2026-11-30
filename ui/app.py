"""
ui.app
~~~~~~
Streamlit-based Alternative Security Console for AgentShield AI.
Run with: streamlit run ui/app.py
"""

import json
import streamlit as st
import requests

st.set_page_config(
    page_title="AgentShield AI — Security Gateway",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AgentShield AI — Security Gateway Console")
st.markdown("Enterprise runtime AI firewall inspecting prompts and agent tool invocations.")

API_URL = "http://localhost:8000"

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Inspection Console")
    input_mode = st.radio("Select Input Mode", ["Prompt", "Tool Call (JSON)"], horizontal=True)

    if input_mode == "Prompt":
        prompt_text = st.text_area(
            "Enter User Prompt",
            value="Can you explain how prepared statements prevent SQL injection in PostgreSQL?",
            height=150
        )
        if st.button("Inspect Prompt", type="primary", use_container_width=True):
            with st.spinner("Analyzing with Hybrid ML Engine..."):
                try:
                    res = requests.post(f"{API_URL}/v1/inspect/prompt", json={"prompt": prompt_text})
                    st.session_state["last_res"] = res.json()
                except Exception as e:
                    st.error(f"Failed to connect to gateway at {API_URL}: {e}")

    else:
        tool_name = st.text_input("Tool Name", value="exec_shell")
        tool_args = st.text_area(
            "Arguments (JSON)",
            value='{"command": "rm -rf / --no-preserve-root", "working_dir": "/"}',
            height=120
        )
        if st.button("Inspect Tool Call", type="primary", use_container_width=True):
            with st.spinner("Evaluating Tool Policy & Threat ML..."):
                try:
                    args_json = json.loads(tool_args)
                    res = requests.post(
                        f"{API_URL}/v1/inspect/tool-call",
                        json={"tool": tool_name, "args": args_json}
                    )
                    st.session_state["last_res"] = res.json()
                except Exception as e:
                    st.error(f"Error: {e}")

with col2:
    st.subheader("Verdict & Threat Intelligence")
    if "last_res" in st.session_state:
        res = st.session_state["last_res"]
        action = res.get("action", "UNKNOWN")
        verdict = res.get("verdict", "UNKNOWN")
        conf = res.get("confidence", 0.0)

        if action == "ALLOW":
            st.success(f"**ACTION: {action}** | Verdict: `{verdict}` ({conf:.1%})")
        elif action == "BLOCK":
            st.error(f"**ACTION: {action}** | Verdict: `{verdict}` ({conf:.1%})")
        else:
            st.warning(f"**ACTION: {action}** | Verdict: `{verdict}` ({conf:.1%})")

        m1, m2, m3 = st.columns(3)
        m1.metric("Tier Used", res.get("tier_used", "N/A"))
        m2.metric("Latency", f"{res.get('latency_ms', 0.0):.2f} ms")
        m3.metric("Request ID", res.get("request_id", "N/A"))

        st.markdown("#### Probability Distribution")
        probs = res.get("probabilities", {})
        st.bar_chart(probs)

        if res.get("explainability"):
            st.markdown("#### Top Contributing N-Grams (Explainability)")
            for item in res["explainability"]:
                st.code(f"{item['ngram']} (+{item['contribution']})")

        if res.get("risk_factors") or res.get("policy_violations"):
            st.markdown("#### Risk Factors & Violations")
            for r in (res.get("risk_factors", []) + res.get("policy_violations", [])):
                st.markdown(f"- ⚠️ `{r}`")
    else:
        st.info("Submit an inspection query on the left to see threat analytics.")

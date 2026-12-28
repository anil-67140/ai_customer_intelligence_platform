import os, requests
import pandas as pd
import streamlit as st

API = os.getenv("INSIGHTAI_API", "http://127.0.0.1:8000")
st.set_page_config(page_title="InsightAI", page_icon="🧠", layout="wide")
st.title("🧠 InsightAI")
st.caption("CPU-first customer intelligence | open dataset | local ML")

def api(method, path, **kwargs):
    headers = kwargs.pop("headers", {})
    token = st.session_state.get("token")
    if token: headers["Authorization"] = f"Bearer {token}"
    response = requests.request(method, f"{API}{path}", headers=headers, timeout=120, **kwargs)
    response.raise_for_status()
    return response.json()

with st.sidebar:
    st.subheader("Account")
    if not st.session_state.get("token"):
        tab1, tab2 = st.tabs(["Login", "Register"])
        with tab1:
            with st.form("login"):
                email = st.text_input("Email", key="login_email")
                password = st.text_input("Password", type="password", key="login_password")
                if st.form_submit_button("Login"):
                    try:
                        result = requests.post(f"{API}/api/v1/auth/login", json={"email":email,"password":password}, timeout=20)
                        result.raise_for_status()
                        st.session_state.token = result.json()["access_token"]
                        st.rerun()
                    except Exception as e: st.error(f"Login failed: {e}")
        with tab2:
            with st.form("register"):
                email2 = st.text_input("Email", key="reg_email")
                password2 = st.text_input("Password", type="password", key="reg_password")
                if st.form_submit_button("Create account"):
                    try:
                        result = requests.post(f"{API}/api/v1/auth/register", json={"email":email2,"password":password2}, timeout=20)
                        result.raise_for_status(); st.success("Account created. Login now.")
                    except Exception as e: st.error(f"Registration failed: {e}")
    else:
        st.success("Signed in")
        if st.button("Logout"):
            del st.session_state["token"]; st.rerun()
    page = st.radio("Workspace", ["Analyze", "Batch CSV", "Knowledge assistant", "Analytics", "History", "Model status"])

if not st.session_state.get("token"):
    st.info("Register or log in to use the InsightAI workspace.")
    st.stop()

if page == "Analyze":
    st.header("Analyze a customer message")
    text = st.text_area("Customer message", placeholder="I have not received my refund yet...", height=130)
    if st.button("Analyze message", type="primary"):
        try:
            data = api("POST","/api/v1/analyze",json={"text":text})
            a,b,c = st.columns(3)
            a.metric("Intent",data["intent"])
            b.metric("Sentiment",data["sentiment"])
            c.metric("Sentiment score",data["sentiment_confidence"])
            st.caption(data["confidence_note"])
            st.subheader("Similar dataset examples")
            st.dataframe(pd.DataFrame(data["similar_examples"]),use_container_width=True)
            st.session_state.last_record = data["record_id"]
        except Exception as e: st.error(str(e))
    if st.session_state.get("last_record"):
        with st.form("feedback"):
            corrected = st.text_input("Correct intent label (optional feedback)")
            comment = st.text_input("Comment")
            if st.form_submit_button("Submit feedback") and corrected:
                try:
                    api("POST",f"/api/v1/tickets/{st.session_state.last_record}/feedback",
                        json={"corrected_intent":corrected,"comment":comment})
                    st.success("Feedback saved.")
                except Exception as e: st.error(str(e))
elif page == "Batch CSV":
    st.header("Batch analysis")
    st.write("Upload a CSV with a `text`, `instruction`, `message`, or `review` column. Maximum 1,000 rows / 5 MB.")
    file = st.file_uploader("Customer messages CSV",type=["csv"])
    if file and st.button("Process CSV"):
        try:
            data = api("POST","/api/v1/batch/analyze",files={"file":(file.name,file.getvalue(),"text/csv")})
            st.success(f"Processed {data['processed']} messages.")
            st.dataframe(pd.DataFrame(data["results"]),use_container_width=True)
        except Exception as e: st.error(str(e))
elif page == "Knowledge assistant":
    st.header("Support knowledge assistant")
    q = st.text_input("Ask a question about customer support")
    if st.button("Search answers") and q:
        try:
            data=api("POST","/api/v1/chat",json={"question":q})
            st.write(data["answer"])
            # st.caption(data["note"])
            if data["generated"]: st.caption("Written by the LLM")
            with st.expander("Sources"): st.json(data["sources"])
        except Exception as e: st.error(str(e))
elif page == "Analytics":
    st.header("Your analytics")
    try:
        data=api("GET","/api/v1/analytics/overview")
        st.metric("Messages analyzed",data["total_analyzed"])
        c1,c2=st.columns(2)
        c1.subheader("Intent distribution"); c1.bar_chart(data["intents"])
        c2.subheader("Sentiment distribution"); c2.bar_chart(data["sentiments"])
    except Exception as e: st.error(str(e))
elif page == "History":
    st.header("Analysis history")
    try: st.dataframe(pd.DataFrame(api("GET","/api/v1/tickets")),use_container_width=True)
    except Exception as e: st.error(str(e))
else:
    st.header("Model and service status")
    try: st.json(api("GET","/api/v1/models/status"))
    except Exception as e: st.error(str(e))

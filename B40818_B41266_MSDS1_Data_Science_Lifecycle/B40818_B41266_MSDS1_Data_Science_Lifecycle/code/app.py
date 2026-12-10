"""Streamlit prototype - early-warning screen for the District Education Officer.
Run:  streamlit run app.py   (needs the .pkl files and b40818_models.py in the same folder)"""
import joblib, pandas as pd, streamlit as st
import b40818_models  # noqa: F401  (needed to unpickle the statistical model)

st.set_page_config(page_title="Exam-risk screen (DEO)", page_icon="📚", layout="wide")
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

rec_path = BASE_DIR / "B40818_B41266_recommended_model.pkl"
stat_path = BASE_DIR / "B40818_B41266_Stat_model.pkl"

if not rec_path.exists():
    st.error(f"Missing recommended model: {rec_path}")
    st.stop()

if not stat_path.exists():
    st.error(f"Missing statistical model: {stat_path}")
    st.stop()

rec = joblib.load(rec_path)
stat = joblib.load(stat_path)
model, thr, feats = rec["model"], rec["threshold"], rec["features"]

st.title("📚 Exam-risk screening tool – District Education Officer")
st.caption("Flags learners who may score below the pass-risk cut-off (65) so support can start before the exam. "
           "A flag is a prompt for a conversation, never a decision about the learner. Trained on a public dataset; validate on local data first.")

with st.sidebar:
    st.header("Learner details")
    attendance = st.slider("Attendance (%)", 60, 100, 80)
    hours = st.slider("Study hours per week", 1, 44, 20)
    prev = st.slider("Previous exam score", 50, 100, 75)
    tutoring = st.slider("Tutoring sessions per month", 0, 8, 1)
    sleep = st.slider("Sleep hours per night", 4, 10, 7)
    phys = st.slider("Physical activity (hours per week)", 0, 6, 3)
    lvl = ["Low", "Medium", "High"]
    parent = st.selectbox("Parental involvement", lvl, index=1)
    resources = st.selectbox("Access to resources", lvl, index=1)
    motivation = st.selectbox("Motivation level", lvl, index=1)
    income = st.selectbox("Family income", lvl, index=1)
    teacher = st.selectbox("Teacher quality", lvl, index=2)
    peer = st.selectbox("Peer influence", ["Negative", "Neutral", "Positive"], index=1)
    dist = st.selectbox("Distance from home", ["Near", "Moderate", "Far"])
    pedu = st.selectbox("Parental education", ["High School", "College", "Postgraduate"], index=1)
    school = st.selectbox("School type", ["Public", "Private"])
    internet = st.selectbox("Internet access", ["Yes", "No"])
    disab = st.selectbox("Learning disability", ["No", "Yes"])
    extra = st.selectbox("Extracurricular activities", ["Yes", "No"])
    gender = st.selectbox("Gender", ["Female", "Male"])

row = pd.DataFrame([{
    "Hours_Studied": hours, "Attendance": attendance, "Parental_Involvement": parent, "Access_to_Resources": resources,
    "Extracurricular_Activities": extra, "Sleep_Hours": sleep, "Previous_Scores": prev, "Motivation_Level": motivation,
    "Internet_Access": internet, "Tutoring_Sessions": tutoring, "Family_Income": income, "Teacher_Quality": teacher,
    "School_Type": school, "Peer_Influence": peer, "Physical_Activity": phys, "Learning_Disabilities": disab,
    "Parental_Education_Level": pedu, "Distance_from_Home": dist, "Gender": gender}])
row["Total_Effort"] = row.Hours_Studied + row.Tutoring_Sessions
row["At_Risk_Flag"] = int(attendance < 70 and prev < 60)

p = float(model.predict_proba(row[feats])[0, 1])
exp_score = float(stat["model"].predict_score(row[stat["features"]])[0])
lo, hi = stat["model"].score_interval(row[stat["features"]])
flag = p >= thr
band = "HIGH" if p >= 0.7 else ("MEDIUM" if flag else "LOW")

c1, c2, c3 = st.columns(3)
c1.metric("Risk of scoring below 65", f"{p*100:.0f}%")
c2.metric("Risk band", band)
c3.metric("Expected exam score", f"{exp_score:.1f}", f"range {lo[0]:.0f}–{hi[0]:.0f}", delta_color="off")
(st.error if band == "HIGH" else st.warning if band == "MEDIUM" else st.success)(
    {"HIGH": "Flagged: high risk. Arrange support now.", "MEDIUM": "Flagged: watch closely and offer support.",
     "LOW": "Not flagged. Keep monitoring attendance."}[band])

st.subheader("Recommendation panel")
tips = []
if attendance < 70: tips.append("**Attendance below 70%:** meet the learner and family this week; attendance is the strongest driver (+10 points ≈ +2 exam marks).")
elif attendance < 80: tips.append("**Attendance 70–80%:** set a target of 85%+ and check weekly.")
if hours < 15: tips.append("**Low study time (<15 h/week):** agree a weekly study plan; +5 hours ≈ +1.5 marks on average.")
if tutoring == 0: tips.append("**No tutoring:** offer a remedial or peer-tutoring slot (≈ +0.5 marks per session).")
if parent == "Low": tips.append("**Low parental involvement:** invite parents/guardians to a short meeting (≈ −1.9 marks versus High).")
if resources == "Low": tips.append("**Low access to resources:** provide books/lab access via the school library (≈ −2.0 marks versus High).")
if disab == "Yes": tips.append("**Learning disability:** involve the school's special-needs support (≈ −0.8 marks).")
if motivation == "Low": tips.append("**Low motivation:** mentor or counsellor check-in.")
if not tips: tips.append("No specific risk factor stands out. Continue regular monitoring each term.")
for t in tips: st.markdown("- " + t)
st.caption(f"Model: {rec['name']} (decision threshold {thr:.2f}). Expected score and range come from the Gamma GLM (95% prediction interval). "
           "Associations are not proof of cause. Do not use a flag to exclude a learner or label a child.")

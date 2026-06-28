import streamlit as st
import pandas as pd
import requests
import time

st.set_page_config(page_title="Student Grade Analyzer", page_icon="📚", layout="centered")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #87CEEB 0%, #B0E2FF 50%, #E0F4FF 100%);
    min-height: 100vh;
}
#MainMenu, footer, header { visibility: hidden; }

div[data-testid="InputInstructions"] { display: none !important; }

/* All text inputs */
.stTextInput input {
    border: 1.5px solid #5BB8F5 !important;
    border-radius: 8px !important;
    background: #F0F9FF !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    caret-color: #1E90FF !important;
}
.stTextInput input::placeholder {
    color: #aaa !important;
    -webkit-text-fill-color: #aaa !important;
}
.stTextInput input:focus {
    border: 2px solid #1E90FF !important;
    box-shadow: 0 0 0 3px rgba(30,144,255,0.18) !important;
    outline: none !important;
    background: #ffffff !important;
}

/* Labels */
label { font-weight: 600 !important; color: #0A3D6B !important; font-size: 0.95rem !important; }

/* Default all buttons */
.stButton > button {
    font-weight: 700; font-size: 0.97rem;
    border-radius: 10px; padding: 10px 24px;
    width: 100%; letter-spacing: 0.3px;
    border: none !important;
    transition: opacity 0.2s, transform 0.15s;
}
.stButton > button:hover { opacity: 0.9; transform: translateY(-1px); }

/* Enter App button */
.enter-btn .stButton > button {
    background: #4338CA !important;
    color: #ffffff !important;
    box-shadow: 0 4px 14px rgba(67,56,202,0.4) !important;
    font-size: 1.05rem !important;
    padding: 12px 24px !important;
}

/* Analyse button */
.analyse-btn .stButton > button {
    background: #15803D !important;
    color: #ffffff !important;
    box-shadow: 0 4px 14px rgba(21,128,61,0.4) !important;
}

/* Back button */
.back-btn .stButton > button {
    background: #475569 !important;
    color: #ffffff !important;
    box-shadow: 0 3px 10px rgba(71,85,105,0.35) !important;
}

/* Logout button */
.logout-btn .stButton > button {
    background: #DC2626 !important;
    color: #ffffff !important;
    box-shadow: 0 3px 10px rgba(220,38,38,0.4) !important;
    padding: 8px 18px !important;
    font-size: 0.9rem !important;
}

.main-title {
    text-align: center; font-size: 2.3rem; font-weight: 800;
    color: #0A3D6B; letter-spacing: 1px; margin-bottom: 4px;
    text-shadow: 0 2px 8px rgba(30,144,255,0.15);
}
.main-subtitle {
    text-align: center; color: #1E6BBF; font-size: 1rem; margin-bottom: 20px;
}
.section-title {
    font-size: 1.2rem; font-weight: 700; color: #0A3D6B;
    border-left: 5px solid #1E90FF; padding-left: 12px; margin: 16px 0 12px 0;
}
.score-card {
    background: linear-gradient(135deg, #0A3D6B 0%, #1E90FF 100%);
    border-radius: 16px; padding: 28px; text-align: center;
    color: white; box-shadow: 0 8px 32px rgba(30,144,255,0.35); margin-top: 20px;
}
.score-big   { font-size: 3.5rem; font-weight: 900; line-height: 1.1; }
.score-label { font-size: 1rem; opacity: 0.85; margin-top: 6px; }
.grade-badge {
    display: inline-block; margin-top: 14px; padding: 6px 24px;
    border-radius: 50px; font-weight: 700; font-size: 1.05rem;
    background: rgba(255,255,255,0.2); border: 2px solid rgba(255,255,255,0.6);
}
.stProgress > div > div > div {
    background: linear-gradient(90deg, #1E90FF, #0A3D6B) !important;
}
.performance-high { color: #15803D !important; font-weight: 700 !important; }
.performance-low { color: #DC2626 !important; font-weight: 700 !important; }
.celebration-text { font-size: 2rem; text-align: center; margin: 20px 0; animation: pulse 1s infinite; }
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.7; } }
</style>

<script>
function killAll() {
    try {
        window.parent.document.querySelectorAll('input').forEach(function(inp) {
            var isPwd = inp.getAttribute('type') === 'password';
            inp.setAttribute('autocomplete', isPwd ? 'new-password' : 'off');
            inp.setAttribute('autocorrect',  'off');
            inp.setAttribute('autocapitalize','off');
            inp.setAttribute('spellcheck',   'false');
            inp.setAttribute('data-lpignore', 'true');
            inp.setAttribute('data-1p-ignore', 'true');
            inp.setAttribute('data-bwignore', 'true');
            if (!inp.dataset.nameSet) {
                inp.setAttribute('name', '_n' + Math.random().toString(36).slice(2));
                inp.dataset.nameSet = '1';
            }
        });
    } catch(e){}
}
[200, 500, 1000, 2000, 4000].forEach(function(t){ setTimeout(killAll, t); });
</script>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

BACKEND_URL = "http://127.0.0.1:5000"
DEPARTMENTS = ["CSE","IT","ECE","EEE","MECH","CIVIL","AIDS","AIML","CSBS"]


# ═════════════════════════════════════════════════════════════════════════════
#  BACKEND COMMUNICATION FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def check_backend_health():
    """Check if backend API is running"""
    try:
        response = requests.get(f"{BACKEND_URL}/api/health", timeout=2)
        return response.status_code == 200
    except:
        return False


def get_prediction_from_backend(attendance_pct, sits_where, pays_attention, asks_doubts,
                                takes_notes, teacher_interaction, revisits_class_content):
    """
    Call backend API to get ML prediction
    
    Args:
        All behavioral parameters from user input
        
    Returns:
        dict with predicted_marks, performance_level, or error message
    """
    try:
        payload = {
            "attendance_pct": attendance_pct,
            "sits_where": sits_where,
            "pays_attention": pays_attention,
            "asks_doubts": asks_doubts,
            "takes_notes": takes_notes,
            "teacher_interaction": teacher_interaction,
            "revisits_class_content": revisits_class_content
        }
        
        response = requests.post(
            f"{BACKEND_URL}/api/predict",
            json=payload,
            timeout=5
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            return {
                'success': False,
                'error': f'Backend error: {response.status_code}'
            }
    except requests.exceptions.ConnectionError:
        return {
            'success': False,
            'error': '❌ Cannot connect to backend. Make sure backend.py is running on port 5000'
        }
    except Exception as e:
        return {
            'success': False,
            'error': f'Error: {str(e)}'
        }


def get_grade_from_marks(marks_pct):
    """Assign grade based on predicted marks percentage"""
    if marks_pct >= 85:
        return "A+ – Excellent", "🌟"
    elif marks_pct >= 70:
        return "A – Good", "✅"
    elif marks_pct >= 55:
        return "B – Average", "📈"
    elif marks_pct >= 40:
        return "C – Below Average", "⚠️"
    else:
        return "D – Needs Improvement", "🚨"


def get_performance_category(marks_pct):
    """Categorize performance into High/Mid/Low"""
    if marks_pct >= 70:
        return "high"
    elif marks_pct >= 55:
        return "mid"
    else:
        return "low"


# ═════════════════════════════════════════════════════════════════════════════
#  SESSION STATE MANAGEMENT
# ═════════════════════════════════════════════════════════════════════════════

for k, v in [("logged_in", False), ("users", {}), ("current_reg", None), ("records", [])]:
    if k not in st.session_state:
        st.session_state[k] = v


# ═════════════════════════════════════════════════════════════════════════════
#  ENTRY PAGE - LOGIN (UNCHANGED)
# ═════════════════════════════════════════════════════════════════════════════

def entry_page():
    st.markdown('<div class="main-title">Student Grade Analyzer</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-subtitle">Track · Analyze · Improve</div>', unsafe_allow_html=True)
    
    # Check backend status
    if not check_backend_health():
        st.error("""
        ⚠️ **Backend Not Connected**
        
        The backend API is not running. Please:
        1. Open a terminal
        2. Run: `python backend.py`
        3. Wait for "✅ Backend ready!" message
        4. Then refresh this page (F5)
        
        **Backend URL:** http://127.0.0.1:5000
        """)
        return
    
    st.markdown('<p class="section-title">🎓 Enter Your Details to Continue</p>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        name     = st.text_input("Student Name",    placeholder="e.g. Ravi Kumar")
        reg_no   = st.text_input("Register Number", placeholder="e.g. 21CSE001")
        password = st.text_input("Password", placeholder="Create a strong password", type="password")

    with c2:
        dept    = st.selectbox("Department",    DEPARTMENTS)
        year    = st.selectbox("Year of Study", ["I","II","III","IV"])
        section = st.selectbox("Section",       ["A","B","C","D"])

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="enter-btn">', unsafe_allow_html=True)
    if st.button("▶  Enter App"):
        if not name.strip() or not reg_no.strip() or not password.strip():
            st.error("❌ Please fill in Student Name, Register Number, and Password.")
            st.markdown('</div>', unsafe_allow_html=True)
            return
        
        reg_key = reg_no.strip().upper()
        
        # Check if user exists
        if reg_key in st.session_state.users:
            if st.session_state.users[reg_key]["password"] != password:
                st.error("❌ Wrong password. Please try again.")
                st.markdown('</div>', unsafe_allow_html=True)
                return
        else:
            # Create new user
            st.session_state.users[reg_key] = {
                "name": name.strip(),
                "password": password,
                "dept": dept,
                "year": year,
                "section": section,
            }
        
        # Login
        st.session_state.current_reg = reg_key
        st.session_state.logged_in   = True
        st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN APP - ANALYSIS PAGE (ENHANCED WITH CELEBRATIONS)
# ═════════════════════════════════════════════════════════════════════════════

def main_app():
    reg_no    = st.session_state.current_reg
    user_data = st.session_state.users[reg_no]

    # Title + Logout button
    title_col, logout_col = st.columns([5, 1])
    with title_col:
        st.markdown('<div class="main-title">Student Grade Analyzer</div>', unsafe_allow_html=True)
    with logout_col:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="logout-btn">', unsafe_allow_html=True)
        if st.button("Logout", key="logout_top"):
            st.session_state.logged_in   = False
            st.session_state.current_reg = None
            st.session_state.users       = {}
            st.session_state.records     = []
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # User welcome info
    st.markdown(
        f'<p style="text-align:center;color:#0A3D6B;font-weight:600;margin-bottom:4px;">'
        f'Welcome, {user_data["name"]} &nbsp;|&nbsp; {user_data["dept"]}'
        f' &nbsp;·&nbsp; Year {user_data["year"]} &nbsp;·&nbsp; Sec {user_data["section"]}</p>',
        unsafe_allow_html=True)
    st.markdown(
        f'<p style="text-align:center;color:#1E6BBF;font-size:0.9rem;margin-bottom:16px;">'
        f'Logged in with Password: {user_data["password"]}</p>',
        unsafe_allow_html=True)

    # Input section
    st.markdown('<p class="section-title">📊 Student Behavior Analysis</p>', unsafe_allow_html=True)

    attendance_pct = st.slider("Attendance Percentage (%)", 0, 100, 75)

    b1, b2 = st.columns(2)
    with b1:
        sits_where             = st.selectbox("Where does the student sit?", ["Front","Middle","Back"])
        pays_attention         = st.selectbox("Pays Attention",              ["Always","Sometimes","Rarely"])
        asks_doubts            = st.selectbox("Asks Doubts?",                ["Yes","No"])
    with b2:
        takes_notes            = st.selectbox("Takes Notes?",                ["Yes","No"])
        teacher_interaction    = st.selectbox("Teacher Interaction",         ["Often","Rarely","Never"])
        revisits_class_content = st.selectbox("Revisits Class Content",      ["Always","Sometimes","Never"])

    st.markdown("<br>", unsafe_allow_html=True)

    # Action buttons
    analyse_col, back_col = st.columns([4, 1])
    with analyse_col:
        st.markdown('<div class="analyse-btn">', unsafe_allow_html=True)
        analyze = st.button("🔮 Analyse & Predict (ML Model)")
        st.markdown('</div>', unsafe_allow_html=True)
    with back_col:
        st.markdown('<div class="back-btn">', unsafe_allow_html=True)
        if st.button("← Back"):
            st.session_state.logged_in   = False
            st.session_state.current_reg = None
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # ═════════════════════════════════════════════════════════════════════════
    #  PREDICTION LOGIC - WITH SPINNER & CELEBRATIONS
    # ═════════════════════════════════════════════════════════════════════════
    
    if analyze:
        # 🔄 SPINNER - Loading animation
        with st.spinner('⏳ Processing student data...'):
            time.sleep(0.5)  # Brief pause for effect
            prediction_result = get_prediction_from_backend(
                attendance_pct, sits_where, pays_attention, asks_doubts,
                takes_notes, teacher_interaction, revisits_class_content
            )
        
        if prediction_result.get('success'):
            predicted_marks = prediction_result['predicted_marks']
            performance_level = prediction_result['performance_level']
            grade_label, grade_icon = get_grade_from_marks(predicted_marks)
            performance_category = get_performance_category(predicted_marks)
            
            # Display prediction card
            st.markdown(f"""
            <div class="score-card">
                <div style="font-size:1rem;opacity:0.8;margin-bottom:4px">{grade_icon} ML Prediction Score</div>
                <div class="score-big">{predicted_marks}%</div>
                <div class="score-label">
                    {user_data['name']} &nbsp;·&nbsp; {user_data['dept']}
                    &nbsp;·&nbsp; Year {user_data['year']} &nbsp;·&nbsp; Sec {user_data['section']}
                </div>
                <div class="grade-badge">{grade_label}</div>
                <div style="margin-top:20px; font-size:1.1rem;">
                    Performance: <span class="performance-{'high' if performance_level=='High' else 'low'}">
                    {performance_level}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.progress(int(predicted_marks) / 100)

            # ✨ CELEBRATION EFFECTS BASED ON PERFORMANCE
            time.sleep(0.5)  # Slight pause before celebration
            
            if performance_category == "high":
                # 🎉 HIGH PERFORMANCE - BALLOONS!
                st.balloons()
                st.markdown('<div class="celebration-text">🎊 Amazing! Great Job! 🌟</div>', unsafe_allow_html=True)
                st.success("✅ Excellent Performance! Your dedication shows results!")
                
            elif performance_category == "mid":
                # ❄️ MID PERFORMANCE - SNOW!
                st.snow()
                st.markdown('<div class="celebration-text">📈 Good Effort! Keep it up! 💪</div>', unsafe_allow_html=True)
                st.info("📊 Average Performance - There's room for improvement!")
                
            else:  # performance_category == "low"
                # 🎭 LOW PERFORMANCE - CUSTOM EMOJIS
                st.markdown("""
                <div style="text-align: center; margin: 20px 0;">
                    <div style="font-size: 3rem; animation: bounce 1s infinite;">
                        ⚠️ 💭 🚀
                    </div>
                </div>
                <style>
                @keyframes bounce {
                    0%, 100% { transform: translateY(0); }
                    50% { transform: translateY(-20px); }
                }
                </style>
                """, unsafe_allow_html=True)
                st.markdown('<div class="celebration-text">📚 Room for Growth! You can do better! 💡</div>', unsafe_allow_html=True)
                st.warning("⚠️ Low Performance - Focus on attendance and engagement!")

            # Create record for download
            df = pd.DataFrame({
                "Student Name":            [user_data["name"]],
                "Register Number":         [reg_no],
                "Department":              [user_data["dept"]],
                "Year":                    [user_data["year"]],
                "Section":                 [user_data["section"]],
                "attendance_pct":          [attendance_pct],
                "sits_where":              [sits_where],
                "pays_attention":          [pays_attention],
                "asks_doubts":             [asks_doubts],
                "takes_notes":             [takes_notes],
                "teacher_interaction":     [teacher_interaction],
                "revisits_class_content":  [revisits_class_content],
                "ML_predicted_marks_%":    [predicted_marks],
                "performance_level":       [performance_level],
                "grade":                   [grade_label],
            })
            st.session_state.records.append(df)

        else:
            st.error(f"❌ Prediction failed: {prediction_result.get('error')}")

    # Download records
    if st.session_state.records:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-title">📥 Download Records</p>', unsafe_allow_html=True)
        all_df = pd.concat(st.session_state.records, ignore_index=True)
        csv = all_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Predictions CSV",
            data=csv,
            file_name="student_predictions.csv",
            mime="text/csv"
        )


# ═════════════════════════════════════════════════════════════════════════════
#  ROUTER - Show appropriate page
# ═════════════════════════════════════════════════════════════════════════════

if st.session_state.logged_in:
    main_app()
else:
    entry_page()

import os
import PIL.Image
import pandas as pd
from dotenv import load_dotenv
import streamlit as st
import joblib
import google.generativeai as genai
from sqlalchemy import create_engine, text

# --- CONFIGURATION ---
st.set_page_config(page_title="AGRIshield ML based Application", page_icon="🌾", layout="centered")

load_dotenv('api.env')

def get_secret(key):
    val = os.getenv(key)
    if val:
        return val
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return None

API_KEY = get_secret("GEMINI_API_KEY")
DATABASE_URL = get_secret("DATABASE_URL")

if not API_KEY or not DATABASE_URL:
    st.error("GEMINI_API_KEY or DATABASE_URL not found! Set them in secrets.")
    st.stop()

if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

if "sslmode=" not in DATABASE_URL:
    separator = "&" if "?" in DATABASE_URL else "?"
    DATABASE_URL += f"{separator}sslmode=require"

engine = create_engine(
    DATABASE_URL,
    connect_args={"sslmode": "require", "connect_timeout": 15},
    pool_pre_ping=True,
    pool_recycle=300
)

genai.configure(api_key=API_KEY)
llm_model = genai.GenerativeModel('gemini-2.5-flash')

# --- INITIALIZE AND SAFELY AUTO-UPGRADE DATABASE TABLES ---
def init_db():
    try:
        with engine.connect() as conn:
            # Table for text model logs
            conn.execute(text('''
                CREATE TABLE IF NOT EXISTS feedback_logs (
                    id SERIAL PRIMARY KEY,
                    plant TEXT,
                    disease TEXT,
                    predicted_treatment TEXT,
                    verified_treatment TEXT,
                    generated_report TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            '''))
            
            # Table for multimodal image logs
            conn.execute(text('''
                CREATE TABLE IF NOT EXISTS plant_image_logs (
                    id SERIAL PRIMARY KEY,
                    image_name TEXT,
                    plant_species TEXT,
                    detected_deformity TEXT,
                    generated_report TEXT,
                    is_verified BOOLEAN DEFAULT FALSE,
                    verified_label TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            '''))
            conn.commit()
            
            # Safely ensure generated_report column exists in plant_image_logs
            try:
                conn.execute(text("ALTER TABLE plant_image_logs ADD COLUMN generated_report TEXT;"))
                conn.commit()
            except Exception:
                pass  # Column already exists
                
    except Exception as e:
        st.warning(f"Database connection notice: {e}")

init_db()

# --- SESSION STATE INITIALIZATION ---
if 'report_text' not in st.session_state:
    st.session_state.report_text = None
if 'active_mode' not in st.session_state:
    st.session_state.active_mode = "Text"
if 'feedback_submitted' not in st.session_state:
    st.session_state.feedback_submitted = False
if 'active_image' not in st.session_state:
    st.session_state.active_image = None
if 'active_image_name' not in st.session_state:
    st.session_state.active_image_name = "uploaded_sample.jpg"

# --- LOAD LOCAL ML MODELS (FALLBACK SAFE) ---
try:
    model = joblib.load('agri_robot_model.pkl')
    le_plant = joblib.load('plant_encoder.pkl')
    le_disease = joblib.load('disease_encoder.pkl')
    plant_options = joblib.load('plant_options.pkl')
    disease_options = joblib.load('disease_options.pkl')
except FileNotFoundError:
    plant_options, disease_options = [], []

st.title("🛡️ AGRIshield Crop Diagnostic Hub")
st.write("Instant, verified herbal solutions and plant deformity reports.")

# --- MODE SELECTION ---
mode = st.radio("Select Diagnostic Mode:", ["📷 Image-Based Scan (Multimodal)", "📝 Text Selection / Manual Input"])

# =========================================================
# MODE 1: IMAGE-BASED VISION SCANNER
# =========================================================
if mode == "📷 Image-Based Scan (Multimodal)":
    image_source = st.radio("Choose Image Input Method:", ["📁 Upload Image File", "📸 Take Photo with Camera"])
    
    uploaded_file = None
    camera_file = None
    
    if image_source == "📁 Upload Image File":
        uploaded_file = st.file_uploader("Upload Crop Photo (Leaf, Stem, Fruit, or Whole Plant):", type=["jpg", "jpeg", "png"])
    else:
        camera_file = st.camera_input("Take a photo of the plant/deformity:")

    # Language selection dropdown
    report_language = st.selectbox(
        "🌐 Select Language for Output Report:",
        ["English", "Hindi (हिंदी)", "Kannada (ಕನ್ನಡ)", "Tamil (தமிழ்)", "Telugu (తెలుగు)", "Marathi (मराठी)", "Bengali (বাংলা)", "Spanish (Español)"]
    )

    # Capture and persist selected image into session state
    active_file = uploaded_file or camera_file

    if active_file is not None:
        try:
            st.session_state.active_image = PIL.Image.open(active_file)
            st.session_state.active_image_name = getattr(active_file, 'name', 'camera_capture.jpg')
        except Exception as img_err:
            st.error(f"Error loading image: {img_err}")

    # Display image & run diagnostic analysis from session state
    if st.session_state.active_image is not None:
        st.image(st.session_state.active_image, caption="Captured Plant Sample", use_container_width=True)
        
        if st.button("🔬 Scan for Deformities & Herbal Remedy", use_container_width=True):
            st.session_state.feedback_submitted = False
            st.session_state.active_mode = "Image"
            
            with st.spinner(f"Analyzing plant visuals in {report_language} via Gemini Vision..."):
                prompt = f"""
                Act as an expert plant pathologist and organic botanist. Carefully analyze the uploaded crop/plant sample.
                
                IMPORTANT: Generate the ENTIRE diagnostic report strictly in the language: {report_language}.
                
                Provide a condensed, scannable report using Markdown with these exact bullet points:
                * **Identified Crop:** <Species Name>
                * **Detected Deformity / Disease:** <Condition Name>
                * **Diagnosis Summary:** 1 sentence explaining the symptoms or trigger.
                * **Herbal Prescription (100% Organic):** 2 precise bullet points detailing exact organic remedies (e.g., neem oil ratio, buttermilk wash, garlic-chilli extract) and application method.
                * **Prevention Rule:** 1 quick soil or farming tip to prevent recurrence.
                """
                
                try:
                    response = llm_model.generate_content([prompt, st.session_state.active_image])
                    st.session_state.report_text = response.text
                except Exception as e:
                    st.error(f"Image analysis error: {e}")

# =========================================================
# MODE 2: TEXT-BASED INPUT
# =========================================================
else:
    input_method = st.radio("Input Method:", ["Select from Options", "Type Manually"])
    plant_input, disease_input = "", ""

    if input_method == "Select from Options" and plant_options and disease_options:
        plant_input = st.selectbox("Select Plant Name:", plant_options)
        disease_input = st.selectbox("Select Detected Disease:", disease_options)
    else:
        plant_input = st.text_input("Enter Plant Name:")
        disease_input = st.text_input("Enter Detected Disease:")

    if st.button("Generate Herbal Report", use_container_width=True):
        if plant_input and disease_input:
            st.session_state.feedback_submitted = False
            st.session_state.active_mode = "Text"
            st.session_state.active_plant = plant_input
            st.session_state.active_disease = disease_input
            
            with st.spinner("Compiling Herbal Report..."):
                prompt = f"""
                Act as an expert organic agricultural botanist.
                Target Crop: {plant_input}
                Condition/Disease: {disease_input}
                
                Provide a condensed report:
                * **Diagnosis Summary:** 1 sentence.
                * **Herbal Prescription (100% Organic):** 2 concise bullet points.
                * **Prevention Rule:** 1 quick tip.
                """
                response = llm_model.generate_content(prompt)
                st.session_state.report_text = response.text

# =========================================================
# DISPLAY REPORT & LOG TO SUPABASE FLYWHEEL
# =========================================================
if st.session_state.report_text:
    st.markdown("---")
    st.markdown(st.session_state.report_text)
    st.markdown("---")

    if not st.session_state.feedback_submitted:
        st.markdown("### 🔄 Active Learning Feedback")
        is_correct = st.radio("Is this diagnosis accurate?", ["Select...", "Yes", "No"], key="feedback_radio")

        if is_correct == "Yes":
            try:
                with engine.connect() as conn:
                    if st.session_state.active_mode == "Image":
                        conn.execute(text('''
                            INSERT INTO plant_image_logs (image_name, generated_report, is_verified, verified_label)
                            VALUES (:img_name, :report, TRUE, 'Confirmed Correct')
                        '''), {
                            "img_name": st.session_state.active_image_name,
                            "report": st.session_state.report_text
                        })
                    else:
                        conn.execute(text('''
                            INSERT INTO feedback_logs (plant, disease, generated_report)
                            VALUES (:plant, :disease, :report)
                        '''), {
                            "plant": st.session_state.get('active_plant', 'Unknown'),
                            "disease": st.session_state.get('active_disease', 'Unknown'),
                            "report": st.session_state.report_text
                        })
                    conn.commit()
                st.session_state.feedback_submitted = True
                st.rerun()
            except Exception as db_err:
                st.error(f"Database logging error: {db_err}")

        elif is_correct == "No":
            correction = st.text_input("Enter verified correction (Press Enter):")
            if correction:
                try:
                    with engine.connect() as conn:
                        if st.session_state.active_mode == "Image":
                            conn.execute(text('''
                                INSERT INTO plant_image_logs (image_name, generated_report, is_verified, verified_label)
                                VALUES (:img_name, :report, FALSE, :verified)
                            '''), {
                                "img_name": st.session_state.active_image_name,
                                "report": st.session_state.report_text,
                                "verified": correction
                            })
                        else:
                            conn.execute(text('''
                                INSERT INTO feedback_logs (plant, disease, verified_treatment, generated_report)
                                VALUES (:plant, :disease, :verified, :report)
                            '''), {
                                "plant": st.session_state.get('active_plant', 'Unknown'),
                                "disease": st.session_state.get('active_disease', 'Unknown'),
                                "verified": correction,
                                "report": st.session_state.report_text
                            })
                        conn.commit()
                    st.session_state.feedback_submitted = True
                    st.rerun()
                except Exception as db_err:
                    st.error(f"Database error: {db_err}")
    else:
        st.success("✅ Feedback logged to Supabase! Data recorded for future local model re-training.")

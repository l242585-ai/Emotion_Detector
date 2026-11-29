import streamlit as st
import requests
from hero_section import show_hero_section

BACKEND_URL = "http://localhost:8000"

# Strawberry Matcha Color Palette - from UI assets
EMOTION_COLORS = {
    "sadness" : "#6B9AC4",  # Soft blue
    "joy"     : "#FFD93D",  # Golden yellow
    "love"    : "#FF69B4",  # Hot pink
    "anger"   : "#FF6B6B",  # Coral red
    "fear"    : "#9B72AA",  # Lavender purple
    "surprise": "#95E1D3",  # Mint green
}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EmoText - Emotion Detector",
    page_icon="🎭",
    layout="wide",
)

# Initialize session state for screen navigation
if "screen" not in st.session_state:
    st.session_state.screen = "hero"

# ── Screen Router ─────────────────────────────────────────────────────────────
if st.session_state.screen == "hero":
    show_hero_section()
    st.stop()

# ── Main App Styling ──────────────────────────────────────────────────────────
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fredoka+One&family=Nunito:wght@400;600;700;800&display=swap');
    
    /* Same gradient background as hero section */
    .stApp {
        background: linear-gradient(135deg, #FFB6C1 0%, #98D8C8 100%) !important;
    }
    
    /* Fit everything in one screen - critical for single-page requirement */
    .main .block-container {
        padding-top: 1rem !important;
        padding-bottom: 0.5rem !important;
        max-width: 1400px !important;
        padding-left: 3rem !important;
        padding-right: 3rem !important;
    }
    
    /* Hide sidebar */
    [data-testid="stSidebar"] {
        display: none !important;
    }
    
    /* Header - compact and clean */
    .main-header {
        text-align: center;
        margin-bottom: 1rem;
    }
    
    .main-title {
        font-family: 'Fredoka One', cursive;
        font-size: 2.5rem;
        color: #3D2817;
        margin: 0;
        text-shadow: 2px 2px 0px rgba(255, 255, 255, 0.5);
        letter-spacing: 1px;
    }
    
    .main-subtitle {
        font-family: 'Nunito', sans-serif;
        font-size: 1rem;
        color: #5D4037;
        font-weight: 600;
        margin-top: 0.3rem;
    }
    
    /* Model selection cards - white bg with pink outline when selected */
    .model-card {
        background: white;
        border: 2px solid #E0E0E0;
        border-radius: 12px;
        padding: 0.8rem;
        cursor: pointer;
        transition: all 0.3s ease;
        text-align: center;
        height: 100%;
        margin-bottom: 0.5rem;
    }
    
    .model-card:hover {
        border-color: #FFB6C1;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(255, 105, 180, 0.2);
    }
    
    .model-card.selected {
        border: 3px solid #FF69B4 !important;
        background: white !important;
        box-shadow: 0 4px 16px rgba(255, 105, 180, 0.3);
    }
    
    .model-title {
        font-family: 'Nunito', sans-serif;
        font-size: 1.1rem;
        font-weight: 800;
        color: #3D2817;
        margin-bottom: 0.3rem;
    }
    
    .model-desc {
        font-family: 'Nunito', sans-serif;
        font-size: 0.85rem;
        color: #5D4037;
        font-weight: 600;
    }
    
    /* Clickable model cards */
    .stButton > button[key^="model_"] {
        background: white !important;
        border-radius: 12px !important;
        padding: 1.2rem !important;
        width: 100% !important;
        height: auto !important;
        min-height: 100px !important;
        text-align: center !important;
        font-family: 'Nunito', sans-serif !important;
        transition: border 0.2s ease !important;
    }
    
    .stButton > button[key^="model_"] p {
        color: #3D2817 !important;
        font-family: 'Nunito', sans-serif !important;
    }
    
    .stButton > button[key^="model_"] p strong {
        font-size: 1.1rem !important;
        font-weight: 800 !important;
        color: #3D2817 !important;
    }
    
    .stButton > button[key^="model_"]:hover {
        background: white !important;
        transform: none !important;
    }
    
    /* Text area - white box with pink outline and rounded corners */
    .stTextArea textarea {
        font-family: 'Nunito', sans-serif !important;
        font-size: 18px !important;
        border-radius: 12px !important;
        border: 3px solid #FF69B4 !important;
        padding: 1rem !important;
        min-height: 90px !important;
        max-height: 90px !important;
        background: white !important;
        box-shadow: none !important;
        color: #3D2817 !important;
        line-height: 1.6 !important;
    }
    
    .stTextArea textarea:focus {
        border-color: #FF1493 !important;
        box-shadow: none !important;
        outline: none !important;
    }
    
    .stTextArea textarea::placeholder {
        color: #bdc3c7 !important;
        opacity: 1 !important;
    }
    
    /* Button styling - prominent */
    .stButton > button {
        background: linear-gradient(135deg, #FF69B4 0%, #FF1493 100%) !important;
        color: white !important;
        font-family: 'Nunito', sans-serif !important;
        font-size: 1rem !important;
        font-weight: 800 !important;
        padding: 0.75rem 2rem !important;
        border-radius: 50px !important;
        border: none !important;
        box-shadow: 0 6px 24px rgba(255, 20, 147, 0.4) !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
        max-width: 400px !important;
        margin: 0 auto !important;
        display: block !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 32px rgba(255, 20, 147, 0.6) !important;
    }
    
    /* Sample text buttons - full width with complete text */
    .stButton > button[key^="sample_"] {
        background: white !important;
        color: #3D2817 !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        padding: 0.6rem 0.8rem !important;
        border: 2px solid #FFB6C1 !important;
        box-shadow: none !important;
        text-align: left !important;
        line-height: 1.3 !important;
        height: auto !important;
        min-height: 40px !important;
        white-space: normal !important;
        word-wrap: break-word !important;
        display: block !important;
        max-width: 100% !important;
    }
    
    .stButton > button[key^="sample_"]:hover {
        background: #FFB6C1 !important;
        color: white !important;
        border-color: #FF69B4 !important;
        transform: none !important;
        box-shadow: 0 2px 8px rgba(255, 105, 180, 0.3) !important;
    }
    
    /* Result section - balanced prominence */
    .result-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 1.5rem;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.1);
        border: 2px solid rgba(255, 255, 255, 1);
        margin-top: 1rem;
    }
    
    .result-emotion-name {
        font-family: 'Fredoka One', cursive;
        font-size: 2rem;
        margin: 0.5rem 0;
    }
    
    .result-confidence {
        font-family: 'Nunito', sans-serif;
        font-size: 1rem;
        color: #5D4037;
        font-weight: 700;
    }
    
    /* Word highlights - compact */
    .highlight-word {
        padding: 4px 10px;
        border-radius: 8px;
        margin: 3px;
        display: inline-block;
        font-size: 14px;
        font-family: 'Nunito', sans-serif;
        font-weight: 600;
    }
    
    /* Labels */
    label {
        font-family: 'Nunito', sans-serif !important;
        font-weight: 700 !important;
        color: #3D2817 !important;
        font-size: 0.95rem !important;
    }
    
    /* Radio buttons styling for model selection */
    div[data-testid="stRadio"] {
        display: block !important;
    }
    
    div[data-testid="stRadio"] > div {
        display: flex !important;
        gap: 1rem !important;
        justify-content: space-between !important;
    }
    
    div[data-testid="stRadio"] > div > label {
        background: white !important;
        border: 2px solid #E0E0E0 !important;
        border-radius: 12px !important;
        padding: 1.2rem !important;
        cursor: pointer !important;
        transition: border 0.2s ease !important;
        text-align: center !important;
        flex: 1 !important;
        min-height: 100px !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        align-items: center !important;
    }
    
    div[data-testid="stRadio"] > div > label:hover {
        background: white !important;
        border: 2px solid #E0E0E0 !important;
    }
    
    /* Selected state - pink outline */
    div[data-testid="stRadio"] > div > label:has(input:checked) {
        border: 3px solid #FF69B4 !important;
        background: white !important;
    }
    
    /* Hide the actual radio input circle */
    div[data-testid="stRadio"] input[type="radio"] {
        display: none !important;
    }
    
    /* Style the label text */
    div[data-testid="stRadio"] > div > label > div {
        font-family: 'Nunito', sans-serif !important;
        line-height: 1.5 !important;
    }
    
    div[data-testid="stRadio"] > div > label > div > p {
        margin: 0 !important;
        color: #3D2817 !important;
        font-weight: 600 !important;
    }
    
    /* Section headers - compact */
    h3 {
        font-family: 'Nunito', sans-serif !important;
        font-size: 1rem !important;
        font-weight: 800 !important;
        color: #3D2817 !important;
        margin: 0.5rem 0 0.6rem 0 !important;
    }
    
    /* Alert styling */
    .stAlert {
        border-radius: 12px !important;
        font-family: 'Nunito', sans-serif !important;
    }
    
    /* Hide status indicator */
    [data-testid="stStatusWidget"] {
        visibility: hidden !important;
    }
    
    /* Image styling */
    [data-testid="stImage"] img {
        border-radius: 16px;
        max-width: 300px !important;
        width: 100%;
        height: auto;
        display: block;
        margin: 0 auto;
    }
    </style>
""", unsafe_allow_html=True)

# ── Main App (after hero screen) ──────────────────────────────────────────────

# Clean Header - no emojis
st.markdown("""
    <div class="main-header">
        <div class="main-title">EmoText</div>
        <div class="main-subtitle">Discover the emotion in your words</div>
    </div>
""", unsafe_allow_html=True)

# ── Check backend health ──────────────────────────────────────────────────────
@st.cache_data(ttl=10, show_spinner=False)
def get_available_models():
    try:
        r = requests.get(f"{BACKEND_URL}/models", timeout=3)
        if r.status_code == 200:
            models = r.json()["models"]
            return [k for k, v in models.items() if v["loaded"]]
    except Exception:
        pass
    return []

# Get available models from backend
backend_available_models = get_available_models()

# Always show these three models in UI
all_models_to_show = ["baseline", "bilstm", "distilbert"]
available_models = [m for m in all_models_to_show if m in backend_available_models]

if not backend_available_models:
    st.error("Cannot reach the backend. Make sure it is running:\n\n`uvicorn backend.app:app --port 8000 --reload`")
    st.stop()

# ── Sample Texts from Dataset ────────────────────────────────────────────────
# Real examples from the dair-ai/emotion dataset (test split)
# Reorganized for balanced 2-column layout (3 texts per column)
SAMPLE_TEXTS = [
    # Column 1 (shorter texts)
    "i come home and feel so shitty i cant bring myself to do all the work i need to do",
    "i can feel the warmth of the gentle sun",
    "im feeling pretty anxious",
    # Column 2 (longer texts)
    "i feel comfortable here there was a huge niche market waiting to be explored",
    "i decided to lay down in my bed but then i started to feel really violent like i wanted to punch and kick things except i didnt wnat to hurt anything",
    "i feel so damn curious with what this blond doctor plan to do this night"
]

# Initialize session state for text input
if "text_input" not in st.session_state:
    st.session_state.text_input = ""

# Initialize a counter to force widget refresh
if "widget_key_counter" not in st.session_state:
    st.session_state.widget_key_counter = 0

# ── Main Layout: 2-Column (Left: Input & Controls | Right: Results) ───────────

left_col, right_col = st.columns([1, 1], gap="large")

# Check for sample button clicks FIRST (before creating the text area)
sample_clicked = False
for idx, sample_text in enumerate(SAMPLE_TEXTS):
    if f"sample_clicked_{idx}" in st.session_state and st.session_state[f"sample_clicked_{idx}"]:
        st.session_state.text_input = sample_text
        st.session_state.widget_key_counter += 1
        st.session_state[f"sample_clicked_{idx}"] = False
        sample_clicked = True
        # Clear any previous results when selecting a new sample
        if "result_data" in st.session_state:
            del st.session_state.result_data
        break

with left_col:
    # Text Input Section - moved to top
    st.markdown("### Enter your text")
    
    # Use dynamic key based on counter to force widget recreation
    text = st.text_area(
        "Type or paste your text here",
        value=st.session_state.text_input,
        height=90,
        placeholder="Type something like: I feel so happy today!",
        label_visibility="collapsed",
        key=f"text_area_widget_{st.session_state.widget_key_counter}"
    )
    
    # Update session state with current text value only if not from sample click
    if not sample_clicked:
        st.session_state.text_input = text
    
    # Sample Text Buttons - moved after text input with 2-column layout
    st.markdown("### Try sample texts")
    
    # Display sample texts in 2 columns
    sample_col1, sample_col2 = st.columns(2, gap="small")
    
    for idx, sample_text in enumerate(SAMPLE_TEXTS):
        # Alternate between columns
        target_col = sample_col1 if idx % 2 == 0 else sample_col2
        
        with target_col:
            if st.button(sample_text, key=f"sample_{idx}", use_container_width=True):
                st.session_state[f"sample_clicked_{idx}"] = True
                st.rerun()

# Model Selection Section
with left_col:
    st.markdown("### Choose a model")

# Model info - reordered: Baseline, BiLSTM, DistilBERT
model_info = {
    "baseline": {"name": "Baseline", "desc": "TF-IDF + Logistic Regression"},
    "bilstm": {"name": "BiLSTM", "desc": "Bidirectional LSTM"},
    "distilbert": {"name": "DistilBERT", "desc": "Transformer Model"},
}

# Always show these three models in UI
all_models_to_show = ["baseline", "bilstm", "distilbert"]

if "selected_model" not in st.session_state:
    st.session_state.selected_model = available_models[0] if available_models else "baseline"

# Create custom clickable cards using HTML/CSS with st.radio hidden
st.markdown("""
    <style>
    /* Hide the radio button circles */
    div[data-testid="stRadio"] > div {
        display: flex;
        gap: 1rem;
        justify-content: space-between;
    }
    
    div[data-testid="stRadio"] > div > label {
        background: white;
        border: 2px solid #E0E0E0;
        border-radius: 12px;
        padding: 0.8rem;
        cursor: pointer;
        transition: all 0.2s ease;
        text-align: center;
        flex: 1;
        height: 85px;
        min-height: 85px;
        max-height: 85px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }
    
    div[data-testid="stRadio"] > div > label:hover {
        background: white;
    }
    
    /* Selected state - pink outline */
    div[data-testid="stRadio"] > div > label:has(input:checked) {
        border: 3px solid #FF69B4 !important;
        background: white;
    }
    
    /* Hide the actual radio input */
    div[data-testid="stRadio"] input[type="radio"] {
        display: none;
    }
    
    /* Style the label text */
    div[data-testid="stRadio"] > div > label > div {
        font-family: 'Nunito', sans-serif;
        line-height: 1.5;
    }
    
    div[data-testid="stRadio"] > div > label > div > p {
        margin: 0;
        color: #3D2817;
    }
    </style>
""", unsafe_allow_html=True)

with left_col:
    # Create radio with formatted options
    options_display = []
    for model_key in all_models_to_show:
        info = model_info.get(model_key, {"name": model_key.title(), "desc": ""})
        # Using special formatting that we'll parse
        options_display.append(f"{info['name']}|||{info['desc']}")

    selected_option = st.radio(
        "model_selector",
        options=options_display,
        index=all_models_to_show.index(st.session_state.selected_model) if st.session_state.selected_model in all_models_to_show else 0,
        label_visibility="collapsed",
        horizontal=True,
        key="model_radio"
    )

    # Parse selection and update session state
    if selected_option:
        # Extract the model key from the selection
        for idx, opt in enumerate(options_display):
            if opt == selected_option:
                st.session_state.selected_model = all_models_to_show[idx]
                break

        # Use components to inject JavaScript for formatting
        import streamlit.components.v1 as components
        components.html("""
            <script>
            function formatRadioLabels() {
                const labels = window.parent.document.querySelectorAll('div[data-testid="stRadio"] label > div');
                labels.forEach(label => {
                    const text = label.textContent || label.innerText;
                    if (text.includes('|||')) {
                        const parts = text.split('|||');
                        label.innerHTML = `
                            <div style="font-size: 1rem; font-weight: 800; color: #3D2817; margin-bottom: 0.3rem; font-family: 'Nunito', sans-serif; line-height: 1.2;">
                                ${parts[0]}
                            </div>
                            <div style="font-size: 0.75rem; font-weight: 600; color: #5D4037; font-family: 'Nunito', sans-serif; line-height: 1.3;">
                                ${parts[1]}
                            </div>
                        `;
                    }
                });
            }
            
            // Run immediately and also after a short delay
            formatRadioLabels();
            setTimeout(formatRadioLabels, 100);
            setTimeout(formatRadioLabels, 500);
            </script>
        """, height=0)
    
    # Detect Button - moved here to be AFTER radio buttons in left column
    st.markdown('<div style="margin-top: 0.8rem;">', unsafe_allow_html=True)
    predict_btn = st.button("Detect Emotion", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Right Column - Results Section
with right_col:
    st.markdown("### Result")
    
    if "result_data" in st.session_state:
        # Display results - image on left, text box on right
        result = st.session_state.result_data
        emotion = result["emotion"]
        confidence = result["confidence"]
        
        # Emotion character image from backend
        emotion_image_url = f"{BACKEND_URL}/assets/{emotion}.jpg"
        
        try:
            # Try to fetch the image to verify it exists
            import requests
            response = requests.head(emotion_image_url, timeout=2)
            image_exists = response.status_code == 200
        except:
            image_exists = False
        
        # Create two columns for image and text
        result_img_col, result_text_col = st.columns([1, 1], gap="medium")
        
        with result_img_col:
            if image_exists:
                st.image(emotion_image_url, use_container_width=True)
        
        with result_text_col:
            # Result text in white box - same dimensions as image
            st.markdown(f"""
                <div style="
                    background: rgba(255, 255, 255, 0.95);
                    border-radius: 16px;
                    padding: 2rem 1.5rem;
                    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
                    border: 2px solid rgba(255, 255, 255, 1);
                    text-align: center;
                    display: flex;
                    flex-direction: column;
                    justify-content: center;
                    max-width: 300px;
                    width: 100%;
                    height: 300px;
                    margin: 0 auto;
                ">
                    <div class="result-emotion-name" style="
                        color: {EMOTION_COLORS.get(emotion, '#333')};
                        margin-bottom: 1rem;
                        font-family: 'Fredoka One', cursive;
                        font-size: 2.5rem;
                    ">
                        {emotion.capitalize()}
                    </div>
                    <div class="result-confidence" style="
                        font-family: 'Nunito', sans-serif;
                        font-size: 1.1rem;
                        color: #5D4037;
                        font-weight: 700;
                    ">
                        Confidence: {confidence*100:.1f}%
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        # Word Highlights Section (if available from /predict/explain endpoint)
        if "highlights" in result and result["highlights"]:
            st.markdown("### Word Importance")
            
            # Color mapping for highlight categories
            # Using opacity for moderate - simpler and more reliable than lightening
            base_color = EMOTION_COLORS.get(emotion, '#FF69B4')
            
            highlight_colors = {
                "strong_positive": base_color,  # Full emotion color
                "moderate_positive": base_color + "BB",  # 73% opacity for visibility
                "negative": "#E0E0E0",  # Gray for contradictory words
                "neutral": "#F5F5F5",   # Very light gray for neutral
            }
            
            # Build HTML for highlighted words - single line
            words_html_parts = []
            
            for item in result["highlights"]:
                word = item["word"]
                color_key = item["color"]
                score = item["score"]
                bg_color = highlight_colors.get(color_key, "#F5F5F5")
                
                # Text color: white for strong positive, dark for others
                text_color = "white" if color_key == "strong_positive" else "#3D2817"
                
                words_html_parts.append(
                    f'<span style="background-color: {bg_color}; color: {text_color}; '
                    f'padding: 6px 12px; border-radius: 8px; margin: 4px; '
                    f'display: inline-block; font-family: \'Nunito\', sans-serif; '
                    f'font-weight: 600; font-size: 15px; box-shadow: 0 1px 3px rgba(0,0,0,0.1);" '
                    f'title="Score: {score:.3f}">{word}</span>'
                )
            
            highlighted_html = (
                '<div style="line-height: 2.5; text-align: left; padding: 1rem; '
                'background: rgba(255,255,255,0.95); border-radius: 12px; '
                'box-shadow: 0 2px 8px rgba(0,0,0,0.1);">'
                + ''.join(words_html_parts) +
                '</div>'
            )
            
            st.markdown(highlighted_html, unsafe_allow_html=True)
            
            # Legend with color examples
            st.markdown(f"""
                <div style="margin-top: 1rem; padding: 0.8rem; background: rgba(255,255,255,0.85); border-radius: 8px; font-family: 'Nunito', sans-serif; font-size: 0.85rem;">
                    <strong style="color: #3D2817;">Legend:</strong>&nbsp;&nbsp;
                    <span style="background: {highlight_colors['strong_positive']}; color: white; padding: 4px 10px; border-radius: 6px; margin: 0 4px; display: inline-block; font-weight: 600;">Strong</span>
                    <span style="background: {highlight_colors['moderate_positive']}; color: #3D2817; padding: 4px 10px; border-radius: 6px; margin: 0 4px; display: inline-block; font-weight: 600;">Moderate</span>
                    <span style="background: {highlight_colors['neutral']}; color: #3D2817; padding: 4px 10px; border-radius: 6px; margin: 0 4px; display: inline-block; font-weight: 600;">Neutral</span>
                    <span style="background: {highlight_colors['negative']}; color: #3D2817; padding: 4px 10px; border-radius: 6px; margin: 0 4px; display: inline-block; font-weight: 600;">Contradictory</span>
                </div>
            """, unsafe_allow_html=True)
    else:
        # Placeholder when no results yet
        st.markdown("""
            <div style="text-align: center; padding: 3rem 1rem; color: #3D2817;">
                <p style="font-family: 'Nunito', sans-serif; font-size: 1.3rem; font-weight: 700;">
                    Your emotion result will appear here
                </p>
            </div>
        """, unsafe_allow_html=True)

# ── Prediction Logic ──────────────────────────────────────────────────────────
if predict_btn:
    # Use session state text to ensure we have the most recent value
    current_text = st.session_state.text_input
    
    if not current_text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Analyzing..."):
            try:
                model_choice = st.session_state.selected_model
                
                # Try explain endpoint first
                r = requests.post(
                    f"{BACKEND_URL}/predict/explain",
                    json={"text": current_text, "model": model_choice},
                    timeout=15,
                )
                if r.status_code != 200:
                    # Fall back to plain predict
                    r = requests.post(
                        f"{BACKEND_URL}/predict",
                        json={"text": current_text, "model": model_choice},
                        timeout=15,
                    )
                r.raise_for_status()
                result = r.json()
                
                # Store result in session state
                st.session_state.result_data = result
                st.rerun()
                
            except requests.exceptions.ConnectionError:
                st.error("Backend is not reachable. Start it with `uvicorn backend.app:app --port 8000 --reload`")
            except Exception as e:
                st.error(f"Request failed: {e}")

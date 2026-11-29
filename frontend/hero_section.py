import streamlit as st
from pathlib import Path

def show_hero_section():
    """Display the welcome/hero section with full-screen background"""
    
    # Custom CSS for kawaii-themed full-screen design
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fredoka+One&family=Nunito:wght@400;600;700;800&display=swap');
        
        /* Full-screen gradient background - Fixed */
        .stApp {
            background: linear-gradient(135deg, #FFB6C1 0%, #98D8C8 100%) !important;
        }
        
        /* Remove dark theme overlay */
        .main {
            background: transparent !important;
        }
        
        @keyframes float {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-20px); }
        }
        
        /* Container adjustments - centered with top spacing */
        .block-container {
            padding-top: 3rem !important;
            padding-bottom: 3rem !important;
            max-width: 1200px !important;
            display: flex !important;
            align-items: center !important;
            min-height: 100vh !important;
        }
        
        /* Main content wrapper */
        .main .block-container > div {
            width: 100%;
        }
        
        /* Column equalizer - equal heights */
        [data-testid="column"] {
            display: flex !important;
            align-items: stretch !important;
        }
        
        /* Right side content container */
        .hero-text-content {
            display: flex;
            flex-direction: column;
            justify-content: center;
            width: 100%;
            height: 100%;
        }
        
        /* Left side image container - match height */
        .hero-image-content {
            display: flex;
            align-items: center;
            justify-content: center;
            width: 100%;
            height: 100%;
        }
        
        /* Image wrapper to control size */
        [data-testid="stImage"] {
            max-height: 500px !important;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        
        [data-testid="stImage"] img {
            max-height: 500px !important;
            width: auto !important;
            object-fit: contain;
        }
        
        /* Title - Smaller and more balanced */
        .hero-title {
            font-family: 'Fredoka One', cursive !important;
            font-size: 80px !important;
            color: #3D2817 !important;
            margin: 0 0 0.5rem 0 !important;
            text-shadow: 4px 4px 0px rgba(255, 255, 255, 0.5) !important;
            letter-spacing: 2px !important;
            position: relative;
            display: inline-block;
        }
        
        /* Target h1 inside hero-title directly to override Streamlit defaults */
        .title-wrapper h1,
        .hero-title h1 {
            font-family: 'Fredoka One', cursive !important;
            font-size: 80px !important;
            color: #3D2817 !important;
            margin: 0 !important;
            padding: 0 !important;
            font-weight: 400 !important;
        }
        
        .title-wrapper {
            position: relative;
            display: inline-block;
        }
        
        @keyframes sparkle {
            0%, 100% { transform: scale(1) rotate(0deg); }
            50% { transform: scale(1.2) rotate(15deg); }
        }
        
        @keyframes pulse {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.1); }
        }
        
        /* Tagline - Smaller and cleaner */
        .hero-tagline {
            font-family: 'Nunito', sans-serif;
            font-size: 26px !important;
            color: #5D4037;
            margin-bottom: 2rem;
            font-weight: 600;
        }
        
        /* Description card - Compact and balanced */
        .hero-description {
            font-family: 'Nunito', sans-serif;
            font-size: 18px;
            color: #5D4037;
            margin: 0;
            padding: 2rem;
            line-height: 1.6;
            background: rgba(255, 255, 255, 0.9);
            border-radius: 20px;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.08);
            border: 2px solid rgba(255, 255, 255, 1);
        }
        
        .hero-description p {
            margin: 0.8rem 0;
            color: #5D4037;
        }
        
        .hero-description strong {
            color: #FF1493;
            font-weight: 800;
        }
        
        .welcome-header {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 20px;
            margin-bottom: 0.8rem;
            color: #3D2817;
            font-weight: 700;
        }
        
        .welcome-header::before {
            content: '💕';
            font-size: 22px;
        }
        
        /* Button container */
        .button-container {
            margin-top: 1.5rem;
            padding: 0;
            display: flex;
            justify-content: center;
        }
        
        /* CTA Button - Smaller and proportional */
        .stButton > button {
            background: linear-gradient(135deg, #FF69B4 0%, #FF1493 100%) !important;
            color: white !important;
            font-family: 'Nunito', sans-serif !important;
            font-size: 20px !important;
            font-weight: 800 !important;
            padding: 0.9rem 2.5rem !important;
            border-radius: 50px !important;
            border: none !important;
            box-shadow: 0 6px 24px rgba(255, 20, 147, 0.35) !important;
            transition: all 0.3s ease !important;
            position: relative;
            width: auto !important;
            display: inline-block !important;
            letter-spacing: 0.5px !important;
        }
        
        .stButton {
            display: flex;
            justify-content: center;
        }
        
        .stButton > button:hover {
            transform: translateY(-3px) !important;
            box-shadow: 0 8px 32px rgba(255, 20, 147, 0.5) !important;
        }
        
        /* Image styling - contained and rounded */
        [data-testid="stImage"] {
            border-radius: 20px;
            overflow: hidden;
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.15);
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Two-column layout: Image on left, text on right
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown('<div class="hero-image-content">', unsafe_allow_html=True)
        # Hero Image
        image_path = Path(__file__).parent.parent / "UI-assets" / "3girls.jpg"
        if image_path.exists():
            st.image(str(image_path), width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="hero-text-content">', unsafe_allow_html=True)
        
        # Title with decorative wrapper
        st.markdown('<div class="title-wrapper"><h1 class="hero-title">EmoText</h1></div>', unsafe_allow_html=True)
        st.markdown('<p class="hero-tagline">Discover the emotion in your words</p>', unsafe_allow_html=True)
        
        # Welcome message with button inside
        st.markdown("""
            <div class="hero-description">
                <div class="welcome-header"><strong>Welcome to EmoText!</strong></div>
                <p>Our AI-powered emotion detector analyzes your text and reveals the hidden emotions within. Whether it's <strong>joy</strong>, <strong>sadness</strong>, <strong>love</strong>, <strong>anger</strong>, <strong>fear</strong>, or <strong>surprise</strong> – we'll help you understand the feelings behind every word. ❤️</p>
        """, unsafe_allow_html=True)
        
        # CTA Button inside the description card
        st.markdown('<div class="button-container">', unsafe_allow_html=True)
        if st.button("Try it now!", type="primary", width="content"):
            st.session_state.screen = "main"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)  # Close hero-description
        
        st.markdown('</div>', unsafe_allow_html=True)  # Close hero-text-content

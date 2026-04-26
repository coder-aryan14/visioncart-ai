# --- FIX FOR PYTHON 3.13+ ---
import sys
try:
    import cgi
except ImportError:
    from types import ModuleType
    import html
    cgi = ModuleType("cgi")
    cgi.escape = html.escape
    sys.modules["cgi"] = cgi

import streamlit as st
import torch
from PIL import Image
import numpy as np
import pickle
import os
from app.model import get_unet_model
from app.clip_extractor import ClipSearchEngine
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import transforms
from googletrans import Translator
import analytics  # Ensure analytics.py is in the same folder

# --- 1. PAGE CONFIG & STYLES ---
st.set_page_config(page_title="VisionCart AI", layout="wide", page_icon="🛒")

translator = Translator()

# Custom CSS for Dark Theme & UI Elements
st.markdown("""
    <style>
    .stApp { background: radial-gradient(circle at 50% 50%, #0f172a 0%, #020617 100%) !important; }
    [data-testid="stSidebar"] { background-color: rgba(15, 23, 42, 0.7) !important; backdrop-filter: blur(25px); }
    .team-row { display: flex; align-items: center; gap: 15px; margin-bottom: 15px; }
    .avatar-circle {
        width: 35px; height: 35px; border-radius: 50%;
        background: rgba(255, 255, 255, 0.1); border: 1px solid #00d4ff;
        display: flex; align-items: center; justify-content: center;
        color: #00d4ff; font-weight: bold; flex-shrink: 0; font-size: 14px;
    }
    .info-card { padding: 12px; border-radius: 10px; margin-bottom: 12px; border: 1px solid rgba(255,255,255,0.1); font-size: 14px; }
    .blue-card { border-left: 4px solid #00d4ff; background: rgba(0, 212, 255, 0.1); }
    .green-card { border-left: 4px solid #00ff7f; background: rgba(0, 255, 127, 0.1); }
    .price-tag { background: rgba(0, 212, 255, 0.2); color: #00d4ff; padding: 4px 10px; border-radius: 5px; font-weight: bold; margin-bottom: 8px; border: 1px solid #00d4ff44; text-align: center; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. ASSET LOADING & SESSION STATE ---
@st.cache_resource
def load_assets():
    engine = ClipSearchEngine()
    with open("models/clip_features_index.pkl", "rb") as f:
        data = pickle.load(f)
    
    # Generate Mock Prices if not already in index
    if "prices" not in data:
        np.random.seed(42)
        data["prices"] = np.random.randint(499, 5001, size=len(data["names"]))
    return engine, data

engine, index = load_assets()

# Initialize Recently Viewed History in Session State
if 'history' not in st.session_state:
    st.session_state.history = []

# --- 3. SIDEBAR (History & Project Info) ---
with st.sidebar:
    st.markdown("### 🛒 **VisionCart AI**")
    st.markdown(f'<div class="info-card blue-card"><b>Dataset:</b> {len(index["names"])} Items</div>', unsafe_allow_html=True)
    
    # 🕒 RECENTLY VIEWED SECTION
    st.markdown("---")
    st.markdown("### 🕒 **Recently Viewed**")
    if not st.session_state.history:
        st.caption("No recent items yet.")
    else:
        h_cols = st.columns(2)
        for i, item in enumerate(st.session_state.history[:4]): # Show last 4
            with h_cols[i % 2]:
                h_path = os.path.join("data/images_compressed", item["name"])
                if os.path.exists(h_path):
                    st.image(Image.open(h_path), use_container_width=True)
                    st.caption(f"₹{item['price']}")

    # 💰 BUDGET FILTER
    st.markdown("---")
    st.markdown("### 💰 **Budget Filter**")
    price_range = st.slider("Select Price Range (₹)", 500, 5000, (500, 5000), step=100)

    # TEAM INFO
    st.markdown("---")
    st.markdown("### **Project Team**")
    team = [("SR", "Shriya Rane"), ("AK", "Aryan Khedulkar"), ("AS", "Anshul Shembekar"), ("RN", "Raj Nakoriya")]
    for init, name in team:
        st.markdown(f'<div class="team-row"><div class="avatar-circle">{init}</div><div style="color:white; font-size:13px;">{name}</div></div>', unsafe_allow_html=True)

# --- 4. MAIN INTERFACE (TABS) ---
st.markdown("<h1 style='text-align:center; color:white;'>VisionCart AI: Multi-Modal Search</h1>", unsafe_allow_html=True)

search_tab, analytics_tab = st.tabs(["🔍 Intelligent Search", "📊 AI Analytics Dashboard"])

# --- TAB 1: SEARCH LOGIC ---
with search_tab:
    with st.container():
        st.markdown('<div style="background:rgba(255,255,255,0.05); padding:20px; border-radius:15px; border: 1px solid rgba(255,255,255,0.1);">', unsafe_allow_html=True)
        search_mode = st.radio("Search Mode:", ["Text Search", "Image Search"], horizontal=True, key="mode")
        
        query_vector = None 
        if search_mode == "Text Search":
            query_text = st.text_input("🔍 Search (English/Hindi/Hinglish)...", placeholder="e.g. 'kali jeans' or 'brown formal shoes'", key="t_input")
            if query_text:
                with st.spinner("Processing Multilingual Query..."):
                    try:
                        res = translator.translate(query_text, dest='en')
                        final_q = res.text
                        st.caption(f"AI Context: _{final_q}_")
                        query_vector = engine.get_text_features(final_q)
                    except:
                        query_vector = engine.get_text_features(query_text)
        else:
            up_file = st.file_uploader("Upload Product Image", type=["jpg", "png", "jpeg"], key="i_input")
            if up_file:
                q_img = Image.open(up_file).convert("RGB")
                query_vector = engine.get_image_features(q_img)
        st.markdown('</div>', unsafe_allow_html=True)

    # --- 5. RESULTS & FILTERING ---
    if query_vector is not None:
        st.write("---")
        sims = cosine_similarity([query_vector], index["features"])[0]
        sorted_indices = np.argsort(sims)[::-1]
        
        # Apply Price Range Filter
        valid_indices = [idx for idx in sorted_indices if price_range[0] <= index["prices"][idx] <= price_range[1]]
        
        THRESHOLD = 0.28 
        
        if not valid_indices or sims[valid_indices[0]] < THRESHOLD:
            st.error(f"🚫 No matches found in range ₹{price_range[0]} - ₹{price_range[1]}.")
        else:
            # Update History with the absolute top match (even if hidden by price filter, it was the 'intent')
            top_item = {"name": index["names"][valid_indices[0]], "price": index["prices"][valid_indices[0]]}
            if top_item not in st.session_state.history:
                st.session_state.history.insert(0, top_item)
                st.session_state.history = st.session_state.history[:4]

            st.markdown(f"### 🎯 **Top Matches Found**")
            cols = st.columns(3)
            display_count = 0
            for idx in valid_indices:
                score = sims[idx]
                price = index["prices"][idx]
                if display_count < 3 and score >= THRESHOLD:
                    with cols[display_count]:
                        m_path = os.path.join("data/images_compressed", index["names"][idx])
                        st.markdown(f'<div class="price-tag">₹{price}</div>', unsafe_allow_html=True)
                        if os.path.exists(m_path):
                            st.image(Image.open(m_path), use_container_width=True)
                            if st.button(f"Add to Cart", key=f"b_{idx}"):
                                st.toast(f"Item added to cart! 🛒", icon="✅")
                        display_count += 1

            # --- 6. SMART PAIRINGS (STEERING) ---
            st.write("---")
            st.markdown("### 👔 **Complete the Look (Smart Pairings)**")
            with st.spinner("Finding complementary items..."):
                pair_text = "contrasting pants, trousers, matching shoes, belts, accessories"
                pair_vec = engine.get_text_features(pair_text)
                steer_vec = (query_vector * 0.4) + (pair_vec * 0.6)
                r_sims = cosine_similarity([steer_vec], index["features"])[0]
                r_indices = np.argsort(r_sims)[::-1]
                
                recs = []
                for ridx in r_indices:
                    # Filter: Not in top results + fits budget
                    if ridx not in sorted_indices[:20] and price_range[0] <= index["prices"][ridx] <= price_range[1]:
                        recs.append(ridx)
                    if len(recs) == 3: break
            
            r_cols = st.columns(3)
            for i, idx in enumerate(recs):
                with r_cols[i]:
                    m_path = os.path.join("data/images_compressed", index["names"][idx])
                    price = index["prices"][idx]
                    st.markdown(f'<div class="price-tag">₹{price}</div>', unsafe_allow_html=True)
                    st.markdown('<div style="background:rgba(255,193,7,0.1); text-align:center; color:#ffd700; border-radius:5px; padding:5px; font-size:12px;">⭐ Styled Pairing</div>', unsafe_allow_html=True)
                    if os.path.exists(m_path):
                        st.image(Image.open(m_path), use_container_width=True)
                        if st.button("Add to Cart", key=f"r_{idx}"):
                            st.toast("Outfit added! ✨", icon="✅")

# --- TAB 2: ANALYTICS ---
with analytics_tab:
    st.markdown("### 📊 **AI Intelligence Dashboard**")
    
    # 1. Heatmap
    st.markdown("#### **Semantic Latent Space Cluster**")
    st.caption("Visualizing 5756 items in a 2D space using t-SNE algorithm.")
    # Pass query_vector if it exists to highlight it
    fig_h = analytics.generate_semantic_heatmap(index, query_vector if 'query_vector' in locals() else None)
    st.plotly_chart(fig_h, use_container_width=True)
    
    st.markdown("---")
    
    # 2. ResilioGate Stats
    st.markdown("#### **ResilioGate Performance Monitor**")
    c1, c2 = st.columns(2)
    stats = analytics.get_gateway_stats()
    c1.metric("Avg Latency", f"{stats['Processing Time (s)'].mean():.3f}s", "-0.008s")
    c2.metric("Gateway Throughput", f"{len(stats)} Req/sec", "Optimal")
    
    fig_p = analytics.generate_gateway_performance_chart()
    st.plotly_chart(fig_p, use_container_width=True)
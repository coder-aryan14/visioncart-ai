# analytics.py - Backend for Visual Search Dashboard
import plotly.express as px
import pandas as pd
from sklearn.manifold import TSNE
import numpy as np
import streamlit as st
import time

@st.cache_resource
def get_tsne_embeddings(features, n_components=2):
    """
    Reduces 512-D CLIP features to 2-D for visualization using t-SNE.
    """
    with st.spinner("Calculating semantic clusters (t-SNE)... this may take a moment."):
        # FIX: n_iter ko max_iter se replace kiya ya default rehne diya
        tsne = TSNE(n_components=n_components, random_state=42, perplexity=30, max_iter=1000)
        embeddings_2d = tsne.fit_transform(features)
    return embeddings_2d

def generate_semantic_heatmap(index, query_vector=None):
    """
    Creates an interactive semantic cluster map.
    """
    embeddings_2d = get_tsne_embeddings(index["features"])
    
    df = pd.DataFrame(embeddings_2d, columns=['X', 'Y'])
    df['Item Name'] = index["names"]
    
    def categorize_item(name):
        name_lower = name.lower()
        if 'shirt' in name_lower: return 'Shirts'
        if 'shoe' in name_lower: return 'Shoes'
        if 'pant' in name_lower or 'jeans' in name_lower or 'trouser' in name_lower: return 'Pants'
        return 'Other'
    
    df['Category'] = df['Item Name'].apply(categorize_item)
    
    # Generate the plot
    fig = px.scatter(df, x='X', y='Y', color='Category', hover_name='Item Name', 
                     title="CLIP Latent Space Visualization (Semantic Clusters)",
                     color_discrete_map={'Shirts': '#00d4ff', 'Shoes': '#ffd700', 'Pants': '#00ff7f', 'Other': '#888'},
                     opacity=0.7)

    # Agar query_vector hai, toh use alag se highlight karne ka logic simplified rakhte hain
    if query_vector is not None:
        st.info("💡 Tip: Current query is being processed in the shared latent space.")

    fig.update_layout(template="plotly_dark", dragmode='pan')
    return fig

# --- Gateway Simulation (Same as before) ---
@st.cache_data
def get_gateway_stats():
    np.random.seed(42)
    requests = np.arange(1, 101)
    processing_time = 0.05 + 0.1 * np.exp(-(requests - 50)**2 / (2 * 10**2)) + np.random.normal(0, 0.01, 100)
    return pd.DataFrame({'Request ID': requests, 'Processing Time (s)': processing_time})

def generate_gateway_performance_chart():
    df = get_gateway_stats()
    fig = px.line(df, x='Request ID', y='Processing Time (s)', title="ResilioGate Performance", line_shape='spline')
    fig.update_layout(template="plotly_dark")
    fig.update_traces(line_color='#00d4ff')
    return fig
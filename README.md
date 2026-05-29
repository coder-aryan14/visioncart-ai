# 🛒 VisionCart AI: Multi-Modal Intelligent E-Commerce Search Engine

## Overview

VisionCart AI is an AI-powered multimodal product search engine designed to improve visual product discovery in e-commerce platforms. The system combines Computer Vision, Deep Learning, and Information Retrieval techniques to allow users to search products using both images and natural language queries.

The project leverages OpenAI CLIP embeddings, U-Net image segmentation, semantic similarity search, and multilingual query understanding to deliver highly relevant product recommendations from a large-scale fashion dataset.

---

## Problem Statement

Traditional e-commerce search systems rely heavily on keyword matching, often failing to understand visual attributes such as style, texture, color combinations, and overall product appearance.

VisionCart AI addresses this limitation by enabling:

* Image-to-Image Search
* Text-to-Image Search
* Multilingual Product Queries
* Semantic Product Recommendations
* Visual Similarity Retrieval

---

## Key Features

### Multi-Modal Search

Search products using:

* Product Images
* Natural Language Queries
* Hinglish Queries

Examples:

* "Black oversized hoodie"
* "Blue rang ki jeans"
* Upload a fashion image directly

---

### U-Net Based Product Segmentation

A U-Net segmentation pipeline removes irrelevant background information before feature extraction.

Benefits:

* Reduced visual noise
* Improved retrieval quality
* Better feature representation

---

### CLIP Semantic Retrieval

OpenAI CLIP (ViT-B/32) is used to map images and text into a shared semantic embedding space.

This allows:

* Image ↔ Image matching
* Text ↔ Image matching
* Cross-modal retrieval

---

### Intelligent Recommendations

A semantic steering engine generates complementary fashion recommendations using vector arithmetic.

Examples:

* Shirt → Matching Jeans
* Hoodie → Matching Sneakers
* Jacket → Coordinated Outfit Suggestions

---

### AI Analytics Dashboard

Interactive t-SNE visualization projects high-dimensional embeddings into a 2D latent space.

Benefits:

* Embedding inspection
* Cluster analysis
* Feature distribution monitoring

---

### Real-Time Filtering

Supports:

* Budget Filtering
* Product Exploration
* Recently Viewed History
* Personalized Search Experience

---

## Dataset

* 5,750+ Fashion Product Images
* Multiple Categories
* Product Metadata Integration
* Image Compression Pipeline

---

## System Architecture

User Query
↓
Image/Text Input
↓
U-Net Segmentation
↓
CLIP Feature Extraction
↓
512-D Embedding Generation
↓
Similarity Matching
↓
Recommendation Engine
↓
Search Results

---

## Tech Stack

### AI / Machine Learning

* PyTorch
* OpenAI CLIP
* U-Net
* OpenCV
* NumPy
* Scikit-Learn

### Retrieval & Analytics

* FAISS
* t-SNE
* Plotly

### Frontend

* Streamlit

### Middleware

* Google Translate API
* Custom Search Engine Pipeline

---

## Performance Metrics

| Metric                | Result            |
| --------------------- | ----------------- |
| Dataset Size          | 5,750+ Products   |
| Search Latency        | < 0.1s            |
| Retrieval Type        | Multi-Modal       |
| Embedding Dimension   | 512               |
| Recommendation Engine | Semantic Steering |

---

## Research Contribution

This project was developed as part of a research initiative:

"Design a Smart Optimized Search Engine for E-Commerce Using U-Net Based Image Segmentation"

The work focuses on improving image-based product retrieval through segmentation-driven feature extraction and similarity matching techniques.

---

## Future Improvements

* Voice Search Integration
* Virtual Try-On System
* FAISS/Milvus Vector Database Migration
* Mobile Application Support
* Personalized Recommendation Engine
* Large Scale Product Indexing

---

## Team

* Shriya Rane
* Aryan Khedulkar
* Anshul Shembekar
* Raj Nakoriya

---

## Author

Aryan Khedulkar

Aspiring AI/ML Engineer | Computer Vision | Deep Learning

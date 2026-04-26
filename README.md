# 🛒 VisionCart AI: Multi-Modal Intelligent E-commerce Engine

**VisionCart AI** is a next-generation intelligent search engine that leverages **OpenAI's CLIP (Contrastive Language-Image Pre-training)** architecture to enable seamless semantic retrieval through natural language (English/Hinglish) and image-based queries.

---

### 🚀 Key Features

* **Multi-Modal Search:** Users can search for products using natural language descriptions or by uploading product photos.
* **Hinglish Support:** Integrated translation middleware that handles regional and mixed-language queries like *"Lal formal shirt"* or *"Blue rang ki jeans"*.
* **Semantic Steering:** A "Complete the Look" recommendation engine that uses **Vector Arithmetic** to suggest complementary fashion items.
* **AI Analytics Dashboard:** An interactive **t-SNE visualization** that projects 5,750+ items from a 512-D latent space into a 2D cluster map to monitor AI behavior.
* **ResilioGate Integration:** An adaptive API gateway that monitors system health, ensuring a low latency of **< 0.1s** and high throughput for real-time requests.
* **Dynamic Filtering:** Real-time budget-based results using metadata-aware price filtering.
* **Recently Viewed:** A personalized session history tracker powered by Streamlit state management.

---

### 🏗️ System Architecture & Workflow

The system operates on a dual-encoder architecture where images and text are mapped into a unified vector space.

1. **Data Ingestion:** Images are processed through a Vision Transformer (ViT), and text is processed through a Transformer-based Text Encoder.
2. **Semantic Alignment:** CLIP minimizes the distance between related image-text pairs, allowing the system to "understand" visual concepts from text.
3. **Recommendation Logic:** To suggest pairings, we calculate a "Steering Vector":
   $$V_{steer} = (0.4 \times V_{query}) + (0.6 \times V_{pairing\_target})$$
4. **Resiliency:** The **ResilioGate** layer acts as a performance buffer, tracking API latency and system load during high-concurrency searches.

---

### 🔬 Methodology & Core Logic

#### 1. Image Segmentation (U-Net)
For optimized search, we use a **U-Net architecture** for background removal and object segmentation. This ensures the CLIP extractor focuses only on the product features, reducing noise from the background.


#### 2. Dimensionality Reduction (t-SNE)
Since CLIP vectors are 512-dimensional, they are impossible to visualize directly. We use **t-SNE (t-Distributed Stochastic Neighbor Embedding)** to compress these into 2D coordinates while preserving the local structure of the data.


#### 3. Cross-Lingual Translation
We implement a **Translation Middleware** that detects non-English tokens and converts them into English before embedding. This allows the model to perform "Zero-Shot" retrieval for Hinglish queries.

---

### 🛠️ Tech Stack

* **AI Model:** OpenAI CLIP (ViT-B/32) & PyTorch
* **Frontend:** Streamlit (Custom Dark Glassmorphism UI)
* **Analytics:** Plotly, Scikit-Learn (t-SNE)
* **Middleware:** Googletrans API & NumPy
* **System Gateway:** ResilioGate Performance Monitoring

---

### 📂 Repository Structure

```text
VisionCart-AI/
├── app/                # Feature extraction & Core AI logic
├── data/               # Product Dataset (Compressed Images)
├── models/             # Pre-computed Feature Index (.pkl)
├── main.py             # Streamlit Application & Search Logic
├── analytics.py        # Dashboard & Visualization Logic
└── requirements.txt    # Project Dependencies


📊 Performance Metrics
Search Latency: Average 0.074s per request.

Retrieval Accuracy: High semantic relevance across 5,750+ unique items.

Throughput: Capable of handling 100 Req/sec via ResilioGate optimization.

Clustering Quality: Clear category separation in the latent space.

🔮 Future Roadmap
Voice Search Integration: Adding STT (Speech-to-Text) for hands-free shopping.

Virtual Try-On: Implementing GANs for realistic garment overlay on user photos.

Vector Database Migration: Moving from Pickle to FAISS/Milvus for million-scale product indexing.

👥 Team Members
Shriya Rane — Lead Developer (AI Integration & Logic)

Aryan Khedulkar — Backend & Data Engineer

Anshul Shembekar — System Architecture & Documentation

Raj Nakoriya — UI/UX Design & Testing
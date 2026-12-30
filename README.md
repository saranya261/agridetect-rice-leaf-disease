<div align="center">

# 🌾 AgriDetect AI
### *An intelligent field companion for early rice leaf disease detection & smart farming.*

[![Live App](https://img.shields.io/badge/LIVE_DEMO-agridetect--rice--leaf--disease-10b981?style=for-the-badge&logo=render&logoColor=white)](https://agridetect-rice-leaf-disease.onrender.com)
[![Model](https://img.shields.io/badge/MODEL-MobileNetV3-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![AI Chat](https://img.shields.io/badge/LLM-Llama_3.3_70B_(Groq)-000000?style=for-the-badge)](https://groq.com/)
[![DB](https://img.shields.io/badge/DATABASE-MongoDB_Atlas-47A248?style=for-the-badge&logo=mongodb&logoColor=white)](https://www.mongodb.com/atlas)

[Explore Live Demo](https://agridetect-rice-leaf-disease.onrender.com) · [Features](#-what-makes-it-different) · [Architecture](#-how-it-works) · [Run Locally](#-quick-start)

</div>

---

## 💡 Why AgriDetect AI?

Rice feeds over half the world, yet farmers lose a huge portion of their yield to preventable leaf diseases simply because expert advice arrives too late. **AgriDetect AI** turns any smartphone camera into an instant crop doctor—combining computer vision, real-time weather intelligence, market insights, and a multilingual AI assistant in one lightweight web app.

---

## ✨ What Makes It Different

| Capability | What It Does |
| :--- | :--- |
| **🔬 8-Class Disease Vision** | Detects 7 major rice leaf diseases + healthy crops using a fine-tuned **MobileNetV3** model with confidence scoring. |
| **🛡️ Pre-Scan Image Guard** | Automatically rejects blurry, dark, overexposed, or non-plant photos *before* running the model so farmers never get misleading results. |
| **🗣️ Multilingual AI Doctor** | Context-aware chatbot powered by **Groq (`llama-3.3-70b-versatile`)** that knows the detected disease and responds in the farmer's preferred language. |
| **🌦️ 7-Day Field Weather** | Live temperature, humidity, UV index, wind speed, rain probability, and a 7-day forecast via **OpenWeatherMap**. |
| **📈 Mandi & MSP Tracker** | Government MSP benchmarks, variety price cards (Basmati, Sona Masuri, Raw, Boiled, Organic), and a searchable mandi table. |
| **☁️ Zero-Bloat Cloud Boot** | The `.keras` model is hosted on **GitHub Releases (`v1.0`)** and auto-downloaded on startup—keeping the repository clean and fast to deploy. |

---

## 🧠 How It Works

```text
  [ Farmer Uploads Leaf Photo ]
               │
               ▼
  ┌────────────────────────────┐
  │  Smart Image Validation    │  ──► Rejects blurry / dark / non-leaf photos
  │  (Size, Blur, Brightness)  │
  └────────────┬───────────────┘
               │ Valid Leaf
               ▼
  ┌────────────────────────────┐
  │  MobileNetV3 Inference     │  ──► Predicts Disease + Confidence %
  │  (Auto-loaded from Release)│
  └────────────┬───────────────┘
               │
      ┌────────┴────────────────┐
      ▼                         ▼
[ MongoDB Atlas ]       [ Groq AI Assistant ]
Saves Scan History      Answers follow-up questions
& Personal Stats        in the user's language

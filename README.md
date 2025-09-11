# 🚀 Smart Issue Reporting App

An AI-powered reporting system built with [Gradio](https://gradio.app) and deployed on [Hugging Face Spaces](https://huggingface.co/spaces).

This demo showcases:
- 🖼️ **Image captioning** for uploaded photos  
- 📝 **Text & audio input** for detailed reports  
- 🤖 **AI classification** of issues using `transformers`  
- 📍 **Geocoding** to map reports to locations  
- 🔎 **Duplicate detection** with `faiss` embeddings  
- 📊 **Interactive dashboards** with `pandas` + `plotly`  
- 📱 **SMS & Email notifications** (simulated)  
- 🏷️ **QR code + tracking link** for each submitted ticket  

---

## 🎯 Demo
👉 Try it live here:  
**[Live Space](https://huggingface.co/spaces/Nishanth619619/CivicSight-demo)**

*(It may take a few seconds to load the first time)*

---

## 📸 Screenshot
![App Screenshot](https://placehold.co/800x400?text=Demo+Screenshot)

---

## 🛠️ Tech Stack
- [Gradio](https://gradio.app) – UI framework  
- [Transformers](https://huggingface.co/transformers/) – NLP models  
- [Sentence-Transformers](https://www.sbert.net/) – embeddings  
- [FAISS](https://faiss.ai/) – similarity search  
- [Torch](https://pytorch.org/) – model backend  
- [Pillow](https://pillow.readthedocs.io/) – image handling  
- [Plotly](https://plotly.com/python/) – data visualization  

---

## ⚡ Running Locally
Clone the repo and install dependencies:
```bash
git clone https://huggingface.co/spaces/<your-username>/<space-name>
cd <space-name>
pip install -r requirements.txt
python app.py

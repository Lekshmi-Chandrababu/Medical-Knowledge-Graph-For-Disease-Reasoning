# 🩺 Medical Visual-Textual Knowledge Graph for Disease Reasoning

> An AI-powered web application that transforms chest X-ray images into an interactive medical knowledge graph for explainable disease reasoning.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-Web%20Framework-black)
![Knowledge Graph](https://img.shields.io/badge/Knowledge-Graph-green)
![RDFLib](https://img.shields.io/badge/RDFLib-Turtle-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📚 Table of Contents

- [📌 Overview](#-overview)
- [📌 Project Demo](#v-project-demo)
- [✨ Features](#-features)
- [🏗 System Workflow](#-system-workflow)
- [📂 Project Structure](#-project-structure)
- [⚙ Technologies Used](#-technologies-used)
- [🚀 Installation](#-installation)
- [🔑 API Key Configuration](#-api-key-configuration)
- [📸 Application Screenshots](#-application-screenshots)
  - [Home Page](#home-page)
  - [Features Page](#features-page)
  - [Pipeline](#pipeline)
  - [Dashboard](#dashboard)
  - [Login](#login)
  - [Single Analysis](#single-analysis)
  - [AI Generated Output](#ai-generated-output)
  - [Knowledge Graph](#knowledge-graph)
  - [New Analysis](#new-analysis)
  - [Analysis History](#analysis-history)
  - [Temporal Analysis](#temporal-analysis)
  - [Temporal Analysis Output](#temporal-analysis-output)
  - [PDF Report](#pdf-report)
- [🎯 Future Enhancements](#-future-enhancements)
- [👩‍💻 Author](#-author)
- [📜 License](#-license)

# 📌 Overview

Medical diagnosis often relies on interpreting radiology images and understanding relationships between clinical findings.

This project introduces an AI-powered Medical Visual-Textual Knowledge Graph that converts chest X-ray images into structured medical knowledge and enables explainable disease reasoning.

The system combines computer vision, large language models, RDF knowledge graphs, and graph visualization into an interactive web application.

Instead of producing only a diagnosis, the application explains **how the diagnosis is derived** through extracted medical entities and their relationships.

---

# 🎥 Project Demo

[![Watch the Demo](https://img.shields.io/badge/▶-Watch%20Demo-red?style=for-the-badge)](https://youtu.be/qMRK4eyeTfc)

# ✨ Features

- 🩻 Upload chest X-ray images
- 🤖 Automatic image caption generation using Vision Language Models
- 🧠 Medical triplet extraction using GPT
- 🌐 RDF Knowledge Graph construction
- 📊 Interactive graph visualization
- 💬 Natural language disease reasoning
- 📄 Download analysis reports as PDF
- 📜 Analysis history tracking
- 📈 Temporal disease progression comparison
- 🎨 Modern responsive Flask interface

---

# 🏗️ System Workflow

```text
Chest X-ray Image
        │
        ▼
Image Caption Generation
        │
        ▼
Medical Triplet Extraction
        │
        ▼
Knowledge Graph Construction
        │
        ▼
Graph Visualization
        │
        ▼
Disease Reasoning
        │
        ▼
PDF Report Generation
```

---

# 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Backend development |
| Flask | Web framework |
| Hugging Face VLM | Image caption generation |
| OpenRouter GPT | Medical triplet extraction & reasoning |
| RDFLib | RDF Knowledge Graph generation |
| Vis.js Network | Interactive graph visualization |
| SQLite | User authentication & history |
| HTML5 | Frontend |
| CSS3 | Styling |
| JavaScript | Client-side interactions |

---

# 📂 Project Structure

```text
Medical-Knowledge-Graph/
│
├── app.py
├── requirements.txt
├── database.db
├── scripts/
│   ├── step1_image_caption.py
│   ├── step2_triplet_extraction.py
│   ├── step3_build_graph.py
│   └── step4_query_graph.py
│
├── templates/
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   ├── pipeline.html
│   ├── about.html
│   ├── features.html
│   └── welcome.html
│
├── uploads/
├── outputs/
├── assets/
└── README.md
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

Move into the project directory

```bash
cd YOUR_REPOSITORY
```

Create a virtual environment

```bash
python -m venv venv
```

Activate it

### Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open

```
http://127.0.0.1:5000
```

---

# 🔑 API Configuration

This project uses OpenRouter for medical reasoning.

Replace the placeholder API key in:

```
scripts/step2_triplet_extraction.py
```

and

```
scripts/step4_query_graph.py
```

```python
OPENROUTER_API_KEY = "YOUR_OPENROUTER_API_KEY"
```

---

# 📷 Application Screenshots

## Home Page

![Home](assets/1_home_page.png)

---

## Features Page

![Features](assets/2_features.png)

---

## Pipeline

![Pipeline](assets/3.0_pipeline.png)

---

## Dashboard

![Dashboard](assets/3.1_dashboard.png)

---

## Login

![Login](assets/4_signIn.png)

---

## Image Upload

![Upload](assets/5.0_singleAnalysis.png)

---

## Generated Caption & Triplets

![Triplets](assets/6.0_output_singleAnalysis.png)

---

## Knowledge Graph

![Graph](assets/6.3_graph.png)

---

## Temporal Analysis

![Temporal](assets/9.0_temporalAnalysis.png)

---

## Disease Progression Report

![Report](assets/10.4.png)

---

## PDF Report

![PDF](assets/11_pdf.png)

---

# 🚀 Future Enhancements

- Multi-disease reasoning
- Medical ontology integration (SNOMED CT)
- Neo4j graph database support
- Explainable AI visualization
- Doctor dashboard
- Cloud deployment
- DICOM image support
- Multi-modal report generation

---

# 👩‍💻 Author

**Lekshmi Chandrababu**

Master of Computer Applications

Cochin University College of Engineering Kuttanad

GitHub:
https://github.com/Lekshmi-Chandrababu

---

# 📜 License

This project is developed for academic and research purposes.

---

⭐ If you found this project useful, consider giving it a Star!
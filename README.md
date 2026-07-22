# 🧠 Smart Document Analyst

> A privacy-first, multi-agent AI pipeline for classifying documents, extracting structured data, generating local-LLM summaries, and validating results with a human in the loop.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-Educational-blue.svg)](#-license)
[![GitHub](https://img.shields.io/badge/GitHub-salma--abarkane-181717?logo=github)](https://github.com/salma-abarkane)

Smart Document Analyst turns unstructured text into an auditable analysis through a coordinated set of specialist agents. It combines a PyTorch classifier, TF-IDF features, category-aware extraction, local inference with Ollama, deterministic fallback logic, and an explicit approval checkpoint before a report is produced.

**Supported documents:** CV · Invoice · Report

---

# 🎥 Live Demo

Watch the complete project demonstration on YouTube.

▶️ **Demo Video:** https://youtu.be/DtmOitgr61c

This demonstration showcases the complete end-to-end workflow of the Smart Document Analyst system, including:

- Multi-Agent document orchestration
- Deep Learning document classification
- Structured information extraction
- AI-generated document summarization
- Human-in-the-Loop validation
- Final report generation

> **Tip:** If GitHub does not display the embedded video, simply click the YouTube link above to watch the full demonstration.

---

## ✨ Highlights

- **Multi-agent orchestration** — separates coordination, classification, extraction, and summarization into focused components.
- **Deep-learning classification** — applies a PyTorch feed-forward network to TF-IDF document representations.
- **Structured information extraction** — identifies category-specific fields alongside dates, amounts, email addresses, and keywords.
- **Private local summarization** — uses `phi3:latest` through Ollama, keeping inference on the local machine.
- **Resilient fallback path** — switches to rule-based summarization when the local LLM is unavailable or returns an error.
- **Human-in-the-loop control** — requires review and approval before accepting an analysis.
- **Traceable execution** — records timestamped agent activity as JSON for inspection and debugging.
- **Reproducible evaluation** — persists accuracy, a confusion matrix, and a per-class classification report.
- **CLI workflow** — supports document analysis, model training, log inspection, and report generation from one interface.

---

## 🏗️ System Architecture

`OrchestratorAgent` owns the workflow state and coordinates three specialist agents from ingestion to approval.

```text
                         ┌─────────────────────┐
                         │    Document Text    │
                         └──────────┬──────────┘
                                    ↓
                         ┌─────────────────────┐
                         │  OrchestratorAgent  │
                         └──────────┬──────────┘
                                    ↓
                         ┌─────────────────────┐
                         │   ClassifierAgent   │
                         │  CV · Invoice ·     │
                         │       Report        │
                         └──────────┬──────────┘
                                    ↓
                         ┌─────────────────────┐
                         │   ExtractionAgent   │
                         │  Structured Fields  │
                         └──────────┬──────────┘
                                    ↓
                         ┌─────────────────────┐
                         │    SummaryAgent     │
                         │ Ollama / Rule-based │
                         └──────────┬──────────┘
                                    ↓
                         ┌─────────────────────┐
                         │   Human Approval    │
                         └──────────┬──────────┘
                                    ↓
                         ┌─────────────────────┐
                         │    Final Report     │
                         └─────────────────────┘
```

### Agent responsibilities

| Agent | Responsibility |
|---|---|
| `OrchestratorAgent` | Coordinates the pipeline, maintains state, and enforces the approval checkpoint. |
| `ClassifierAgent` | Loads the trained PyTorch artifacts and predicts the document category and confidence. |
| `ExtractionAgent` | Extracts structured, category-aware information from the source text. |
| `SummaryAgent` | Requests a local Ollama summary and invokes the rule-based fallback when needed. |

For detailed tool contracts and agent behavior, see [`ARCHITECTURE.md`](smart_document_analyst/ARCHITECTURE.md).

---

## 🧬 Classification Model

Documents are converted into sparse TF-IDF vectors using unigrams and bigrams. Those features are passed to a fully connected PyTorch network trained with cross-entropy loss, Adam optimization, learning-rate scheduling, and early stopping.

```text
TF-IDF Features (up to 1,000)
              ↓
          Dense(256)
              ↓
             ReLU
              ↓
         Dropout(0.3)
              ↓
          Dense(128)
              ↓
             ReLU
              ↓
         Dropout(0.3)
              ↓
   Output Layer (3 classes)
              ↓
      CV · Invoice · Report
```

---

## 📊 Model Performance

The training pipeline evaluates the best checkpoint on a held-out test split. No hard-coded benchmark figures are reported in this README; results are generated from the current dataset and saved with the model artifacts.

- **Accuracy** measures overall classification correctness.
- **Confusion matrix** exposes class-level error patterns across CV, invoice, and report predictions.
- **Classification report** records precision, recall, and F1-score for each class, together with aggregate metrics.
- **Evaluation artifact** is written to `smart_document_analyst/model/evaluation_results.json` after training.

This keeps performance claims reproducible and tied to the exact dataset and training run.

---

# 📸 Application Preview

## Main Menu

![Main Menu](assets/menu.png)

## Document Analysis

![Document Analysis](assets/analysis.png)

## Human Approval

![Human Approval](assets/approval.png)

---

## 🗂️ Project Structure

```text
smart_document_analyst-main/
├── assets/
│   ├── analysis.png
│   ├── approval.png
│   └── menu.png
├── smart_document_analyst/
│   ├── app/
│   │   ├── agents.py
│   │   ├── logger.py
│   │   ├── main.py
│   │   └── tools.py
│   ├── data/
│   │   └── dataset.csv
│   ├── logs/
│   │   ├── agent_logs.json
│   │   ├── edge_case_agent_logs.json
│   │   └── edge_case_results.json
│   ├── model/
│   │   ├── document_classifier.pt
│   │   ├── document_classifier_label_encoder.pkl
│   │   ├── document_classifier_vectorizer.pkl
│   │   ├── evaluation_results.json
│   │   └── train_model.py
│   ├── tests/
│   │   └── run_edge_case_checks.py
│   ├── ARCHITECTURE.md
│   ├── EDGE_CASES.md
│   ├── final_report.txt
│   └── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or later
- [Ollama](https://ollama.com/) for local LLM summarization

### 1. Clone the repository

```bash
git clone https://github.com/salma-abarkane/smart_document_analyst.git
cd smart_document_analyst
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r smart_document_analyst/requirements.txt
```

### 4. Prepare the local LLM

```bash
ollama pull phi3:latest
ollama serve
```

The application remains usable without Ollama by falling back to deterministic, rule-based summaries.

### 5. Run the application

```bash
cd smart_document_analyst
python app/main.py
```

---

## 🏋️ Training the Classifier

From the inner project directory:

```bash
cd smart_document_analyst
python model/train_model.py
```

Training produces the following versioned artifacts:

```text
model/document_classifier.pt
model/document_classifier_vectorizer.pkl
model/document_classifier_label_encoder.pkl
model/evaluation_results.json
```

The model can also be retrained interactively through option `2` in the CLI.

---

## 💻 CLI Workflow

```text
1. Analyze a document
2. Train the model
3. View logs
4. Generate final report
5. Exit
```

Choose **Analyze a document**, paste the source text, and submit an empty line twice. The orchestrator returns a predicted category, confidence score, extracted fields, and summary for review. Approved analyses remain available to the report generator.

---

## 🛡️ Reliability & Observability

- Validates empty document input and missing model artifacts.
- Handles classification, extraction, summarization, and file I/O failures.
- Falls back gracefully when the Ollama API is unavailable.
- Logs agent, action, timestamp, status, and contextual details as JSON.
- Includes edge-case checks for invalid and unexpected inputs.
- Prevents an unreviewed result from silently becoming an accepted report.

---

## 🧰 Technology Stack

| Layer | Technology |
|---|---|
| Application | Python CLI |
| Deep learning | PyTorch |
| Feature engineering | TF-IDF, scikit-learn |
| Local LLM | Ollama with `phi3:latest` |
| Architecture | Multi-agent system |
| Governance | Human-in-the-loop validation |
| Observability | Structured JSON logging |

---

## 📄 License

This repository is an educational project. Its source code and artifacts are provided for learning, demonstration, and portfolio purposes.

---

## 👩‍💻 Author

**Salma Abarkane**  
AI & Machine Learning Engineer

[LinkedIn](https://linkedin.com/in/salma-abarkane) · [GitHub](https://github.com/salma-abarkane)

<!-- README updated -->

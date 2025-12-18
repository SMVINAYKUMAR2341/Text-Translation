# Assisto AI Translation System

A production-grade Neural Machine Translation (NMT) system designed for high-quality **English to Hebrew** translation. This project leverages the **MarianMT** architecture (Helsinki-NLP), fine-tuned on a custom dataset to provide accurate, context-aware translations with a modern web interface.

## 🚀 Features

- **Neural Translation**: State-of-the-art Transformer-based model (MarianMT).
- **GPU Acceleration**: Optimized for CUDA-enabled GPUs with FP16 mixed precision.
- **Modern UI**: Dark-themed Streamlit interface with real-time feedback.
- **Smart Reporting**: Generate downloadable reports in **JSON** (Analytics) and **TXT/DOCX** (Clean Translation).
- **Analytics**: Tracks confidence scores, inference time, and sentence counts.
- **Constrained Decoding**: Beam search with length penalties and n-gram repetition prevention.

## 📂 Folder Structure

```text
translation-system/
├── data/                           # Dataset storage (train.csv, val.csv, test.csv)
├── models/                         # Saved model checkpoints and fine-tuned weights
├── src/                            # Source code for the application
│   ├── app.py                      # Main Streamlit web application entry point
│   ├── evaluate.py                 # Script to evaluate model performance (BLEU score)
│   ├── generate_parallel_data.py   # Data augmentation and synthetic data generation
│   ├── model.py                    # Neural network architecture and dataset class
│   ├── prepare_dataset.py          # Data cleaning and train/val/test splitting
│   ├── reports.py                  # Report generation logic (PDF, DOCX, JSON)
│   ├── train.py                    # Training pipeline with mixed precision & gradient accumulation
│   ├── translate.py                # Inference engine for generating translations
│   └── translation_history.json    # Local storage for translation logs
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

## 🛠️ Installation & Setup

1.  **Prerequisites**:
    - Python 3.8 or higher
    - CUDA-capable GPU (recommended for training)

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Application**:
    ```bash
    streamlit run src/app.py
    ```
    The web interface will open in your browser at `http://localhost:8501`.

## 🧠 Model Training

The model was trained using a fine-tuning approach on the **Helsinki-NLP/opus-mt-en-he** base model.

### Training Configuration
- **Architecture**: MarianMT (Transformer Encoder-Decoder)
- **Optimization**: AdamW Optimizer with Linear Learning Rate Schedule
- **Precision**: FP16 Mixed Precision (via `torch.cuda.amp`)
- **Batch Size**: 4 (with Gradient Accumulation steps = 4, effective batch size = 16)
- **Learning Rate**: 5e-5
- **Epochs**: 3
- **Max Sequence Length**: 128 tokens

### How to Train
To retrain or fine-tune the model on new data:

1.  **Prepare Data**: Place your raw data in `data/` and run:
    ```bash
    python src/prepare_dataset.py
    ```
2.  **Start Training**:
    ```bash
    python src/train.py
    ```
    This script handles data loading, tokenization, and the training loop with progress bars.

## 📊 Evaluation & Results

The system includes an evaluation script to measure translation quality using the **BLEU** (Bilingual Evaluation Understudy) metric.

To evaluate the current model:
```bash
python src/evaluate.py
```

**Key Metrics Tracked:**
- **BLEU Score**: Measures n-gram overlap with reference translations.
- **Inference Time**: Latency per sentence.
- **Confidence Score**: Model's internal probability for the generated sequence.

## 📝 Reports & Downloads

The application allows users to download translation results in multiple formats:
- **Text Report (TXT/DOCX)**: Contains the original English text and the Hebrew translation.
- **Analytics Report (JSON)**: Detailed JSON file containing metadata, model configuration, and performance metrics.

## ☁️ Deployment (Streamlit Cloud)

This project is ready for deployment on **Streamlit Community Cloud**.

1.  **Push to GitHub**:
    - Create a new repository on GitHub.
    - Push this entire project folder to the repository.
    - *Note: If your fine-tuned model in `models/` is larger than 100MB, you may need to use Git LFS or exclude it (the app will automatically fall back to the base model).*

2.  **Deploy**:
    - Go to [share.streamlit.io](https://share.streamlit.io/).
    - Connect your GitHub account.
    - Click **"New app"**.
    - Select your repository, branch (e.g., `main`), and set the **Main file path** to:
        ```text
        src/app.py
        ```
    - Click **"Deploy"**.

The app will install dependencies from `requirements.txt` and launch automatically.

---


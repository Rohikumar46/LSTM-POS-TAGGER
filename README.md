# BiLSTM POS Tagger  
### Bidirectional LSTM Part-of-Speech Tagger in PyTorch

This repository implements a Bidirectional LSTM-based Part-of-Speech (POS) tagger using PyTorch.

---

## Setup Instructions

### 1. Create Virtual Environment
```bash
python -m venv venv
```

### 2. Activate Virtual Environment
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
**Required packages:** PyTorch, NumPy, and other dependencies specified in `requirements.txt`

---

## Quick Start

### 1. Train the Model
```bash
python train.py <train.conllu path> <model_path to save the model>
```
Example: `python train.py dataset/train.conllu models`

### 2. Evaluate on Test Set
```bash
python eval.py <test.conllu path> <model_path to load>
```
Example: `python eval.py dataset/test.conllu models`
- Output: `out_eval.txt` (saved in current directory)
- Shows test accuracy and first 20 sentence predictions

### 3. Interactive Inference
```bash
python infer.py <model_path to load>
```
Example: `python infer.py models`
- Enter sentences interactively to get POS tags
- Type `quit` or `exit` to stop

---

## Project Structure

```
├── train.py          # Training script
├── eval.py           # Evaluation script
├── infer.py          # Interactive inference
├── dataset/          # Training and test data
│   ├── train.conllu
│   └── test.conllu
├── models/           # Saved model folder
│   └── model.pth
├── out_train.txt     # Training results
└── out_eval.txt      # Evaluation results
```

---

## Arguments

### train.py
```bash
python train.py <dataset_path> <model_folder>
```
- **dataset_path**: Path to training dataset (CoNLL-U format)
- **model_folder**: Folder to save the trained model

### eval.py
```bash
python eval.py <dataset_path> <model_folder>
```
- **dataset_path**: Path to test dataset (CoNLL-U format)
- **model_folder**: Folder containing the trained model

### infer.py
```bash
python infer.py <model_folder>
```
- **model_folder**: Folder containing the trained model

---

## Model Architecture

```
Word → Embedding → BiLSTM → Linear → Softmax → POS Tag
```

1. **Embedding Layer**: Converts words to dense vectors
2. **Bidirectional LSTM**: Captures context from both directions
3. **Linear Layer**: Projects to POS tag space
4. **Softmax**: Outputs probability distribution

---

## Dataset

The model uses the **Universal Dependencies (UD) English-EWT dataset**.

Official Repository:  
https://github.com/UniversalDependencies/UD_English-EWT

### Required Files

Download:

- `en_ewt-ud-train.conllu`
- `en_ewt-ud-test.conllu`

---

## Pipeline Flow

```
CoNLL-U Dataset (train.conllu/test.conllu)
↓
Data Loading & Sentence Parsing
↓
Vocabulary Construction (word2idx, tag2idx)
↓
Tokenization & Word-to-Index Mapping
↓
Sequence Padding (for batch processing)
↓
DataLoader Creation (batching)
↓
Model Training/Evaluation Loop
  ├── Embedding Layer (word vectors)
  ├── Bidirectional LSTM (forward + backward context)
  ├── Linear Projection (hidden → tag space)
  └── Softmax + CrossEntropyLoss
↓
Prediction & Token-Level Accuracy Calculation
↓
Model Saving (train.py) / Loading (eval.py/infer.py)
↓
Output Generation (predictions, accuracy metrics)
```

---

## Training Configuration

| Component | Setting |
|-----------|----------|
| Loss Function | CrossEntropyLoss (padding ignored) |
| Optimizer | Adam |
| Batch Size | 32 |
| Epochs | 5 |
| Device | CPU / GPU (if available) |

---

## Results

| Metric | Value |
|--------|--------|
| Training Accuracy | ~99% |
| Test Accuracy | ~92–93% |

The model demonstrates strong contextual learning and reasonable generalization performance for a plain BiLSTM architecture.

---

## Future Improvements

- Add Dropout for regularization  
- Implement BiLSTM + CRF architecture  
- Hyperparameter tuning  

---

## Conclusion

This project demonstrates a complete implementation of a **BiLSTM-based neural sequence labeling model** for POS tagging.  

It serves as a strong baseline for structured NLP tasks and can be extended with advanced sequence modeling techniques.
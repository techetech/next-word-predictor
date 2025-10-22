# Next Word Prediction with LSTM (LSTM RNN)

This repository implements a next-word prediction model trained on Shakespeare's "Hamlet" using LSTM/GRU recurrent neural networks. It includes data preprocessing, model training (with early stopping), and a Streamlit app for live next-word prediction.

## Repository structure

- `app.py` — Streamlit application that loads the saved model and tokenizer to predict the next word from an input sequence.
- `experiemnts.ipynb` — Jupyter notebook that contains the full experimental workflow: data download/preprocessing, tokenizer creation, sequence generation, model definitions (LSTM & GRU), training with EarlyStopping, evaluation, and saving artifacts.
- `hamlet.txt` — Raw text of Shakespeare's Hamlet (generated in the notebook).
- `tokenizer.pickle` — Saved Keras `Tokenizer` used to convert text to integer sequences.
- `next_word_lstm.h5` — Saved model (HDF5) produced by training. If you encounter deserialization issues, prefer saving and loading the `.keras` format.
- `next_word_lstm_model_with_early_stopping.h5` — Alternate model file present in the folder.
- `requirements.txt` — (Optional) list of Python packages. If missing, see the Recommended Environment section below.

---

## Quickstart (Windows - PowerShell)

1. Clone or open this folder in your terminal and create a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install required packages:

```powershell
pip install -r requirements.txt
# If requirements.txt is not present, install minimal dependencies:
pip install streamlit tensorflow numpy nltk scikit-learn
```

3. Run the Streamlit app from the project folder:

```powershell
cd "D:\LSTM RNN"
streamlit run app.py
```

Make sure `tokenizer.pickle` and a model file (`next_word_lstm.h5` or `next_word_lstm.keras`) are present in the same folder as `app.py`.

---

## Notes on model files and compatibility

- HDF5 (`.h5`) models can sometimes fail to load if the TensorFlow/Keras versions used for saving and loading differ. If you see an error like:

```
ValueError: Unrecognized keyword arguments passed to LSTM: {'time_major': False}
```

this indicates a version mismatch. Recommended fixes:

- Re-open `experiemnts.ipynb` in the training environment and re-save the model with the modern Keras format:

```python
model.save('next_word_lstm.keras')
```

Then update `app.py` to load that file instead:

```python
model = load_model('next_word_lstm.keras')
```

- Alternatively, run the app with the same TensorFlow version used for training. Use `pip` to install the matching version.

---

## How the app works

- `experiemnts.ipynb` tokenizes the `hamlet.txt` text and creates n-gram sequences.
- Sequences are padded to the same length; inputs are `x` and outputs are one-hot encoded `y` for the next word.
- The notebook defines both LSTM and GRU variants and trains with `EarlyStopping` to prevent overfitting.
- After training, the tokenizer and model are saved. `app.py` loads them and exposes a small Streamlit UI where users can enter a phrase and get a predicted next word.

## Troubleshooting

- Model load errors: see the Model compatibility section above.
- Missing `tokenizer.pickle` or model file: re-run the notebook training cells to regenerate them.
- If you get errors related to NLTK corpora (when running notebook): run the following in Python once:

```python
import nltk
nltk.download('gutenberg')
```

- If Streamlit can't find `app.py` or displays import errors, ensure you're in the correct working directory and the virtual environment is activated.

---

## Reproducing training (short guide)

1. Open `experiemnts.ipynb` in Jupyter or VS Code Notebook.
2. Run cells top-to-bottom. Key steps:
   - Download Hamlet from NLTK and save `hamlet.txt`
   - Tokenize and create `input_sequences`
   - Pad sequences to `max_sequence_len`
   - Convert labels to categorical (`to_categorical`) using `total_words`
   - Build model (Embedding + LSTM/GRU + Dense softmax)
   - Compile with `categorical_crossentropy` and optimizer `adam`
   - Train with `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`
   - Save model and tokenizer

Recommended to save in the modern `.keras` format:

```python
model.save('next_word_lstm.keras')
```

---

## Recommended environment

- Python 3.8+ (3.8, 3.9, 3.10 commonly used with TF 2.x)
- TensorFlow 2.x (match the training environment if possible)

Minimal packages:

- tensorflow
- numpy
- streamlit
- nltk
- scikit-learn

---

## Example usage

Open Streamlit in your browser and type a sequence (e.g., "To be or not to") and click "Predict Next Word" to see the model's prediction.

---

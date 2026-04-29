**Project**
- **Description:** A small NLP assignment demonstrating preprocessing (tokenization, stopword removal, stemming, lemmatization), vectorization (TF‑IDF, Bag-of-Words), and classification (Logistic Regression, Multinomial Naive Bayes) on a subset of the 20 Newsgroups dataset.

**Files**
- **Script:** [ASS_NLP.py](ASS_NLP.py) — main script with CLI to run preprocessing, training, evaluation, and optional saving/plotting.
- **Plot notebook:** [ASS_NLP_plots.ipynb](ASS_NLP_plots.ipynb) — displays the generated confusion-matrix and can regenerate it interactively.
- **Output image:** `outputs/confusion_matrix.png` — generated when running with `--plot-path`.

**Requirements**
- Python 3.8+ (3.12 tested)
- Packages: `scikit-learn`, `nltk`, `joblib`, `matplotlib`, `seaborn`

**Setup (recommended)**
- Create and activate a virtual environment in the project root:

```bash
python3 -m venv venv
source venv/bin/activate
```

- Install dependencies:

```bash
pip install scikit-learn nltk joblib matplotlib seaborn
```

- NLTK data: `ASS_NLP.py` will attempt to download missing NLTK resources automatically (punkt, stopwords, wordnet, punkt_tab). If you prefer to fetch them manually run:

```python
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt_tab')"
```

**Usage / Examples**
- Run with default options (stemming + TF‑IDF + Logistic Regression):

```bash
python ASS_NLP.py
```

- Save a trained model and vectorizer:

```bash
python ASS_NLP.py --save saved_model.joblib
```

- Save confusion-matrix PNG (creates `outputs/` if needed):

```bash
python ASS_NLP.py --plot-path outputs/confusion_matrix.png
```

- Use lemmatization with BoW and Naive Bayes:

```bash
python ASS_NLP.py --preprocess lemma --vectorizer bow --model nb --plot-path outputs/cm_nb.png
```

- Optionally specify a custom set of 20newsgroups categories:

```bash
python ASS_NLP.py --categories comp.graphics sci.med
```

**Notebook**
- Open and run [ASS_NLP_plots.ipynb](ASS_NLP_plots.ipynb) to view the saved PNG and to regenerate the confusion-matrix inside a notebook.

**Notes & Troubleshooting**
- If you see NLTK LookupError for tokenizers, run the NLTK download commands above or ensure your environment can access the internet for downloads.
- If running inside a different virtualenv, use the appropriate Python executable, e.g.: `/path/to/venv/bin/python ASS_NLP.py`.

**Next steps (suggested)**
- Add saving of evaluation metrics (CSV/JSON) — I can add this if you want.
- Add interactive notebook widgets to change preprocessing options.

---
Created to accompany `ASS_NLP.py` for the NLP assignment.

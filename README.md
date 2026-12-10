# AIML Progress: From Data Analysis to Computer Vision

End-to-end AI/ML work built through the AI/ML program at Xplore IT Corp (XIC). The repo covers the full pipeline: statistics, EDA and preprocessing, supervised and unsupervised learning, and deep learning (ANN, CNN, NLP, RNN). I'm now working on computer vision. Every notebook is hands-on and reproducible.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-ff6f00)
![YOLO](https://img.shields.io/badge/Ultralytics-YOLO-00bcd4)
![Status](https://img.shields.io/badge/Status-Actively%20updated-brightgreen)

> **Open to entry-level roles** in full-stack development (React, Next.js, Node.js) and AI/ML. I build the interface and the intelligence behind it. [Portfolio](https://sudharsank.vercel.app/) | [GitHub](https://github.com/Sudharsank05) | sudharsanpoy@gmail.com

---

## What this repo demonstrates

| Skill | Evidence in this repo |
|---|---|
| Data cleaning and EDA | Null handling (mean/median/mode), duplicate checks, outlier treatment, encoding, visual analysis on real Kaggle datasets |
| Statistics | Sampling methods, z-score, chi-square and ANOVA hypothesis tests |
| Feature engineering | Label and ordinal encoding, feature scaling, PCA for dimensionality reduction |
| Supervised learning | Linear and logistic regression, decision trees, random forest, SVM, Naive Bayes, boosting, hyperparameter tuning, model deployment with pickle |
| Unsupervised learning | K-means, hierarchical clustering, DBSCAN, PCA, and a Spotify song suggester built on track features |
| Deep learning | ANN for binary and multi-class tasks, CNNs with transfer learning (DenseNet121) and YOLO classification, NLP pipelines and embeddings, RNN family (SimpleRNN, LSTM, BiLSTM, GRU) |
| Model serving | Gradio apps for the NLP and RNN projects |
| Engineering practice | Organised folder structure, clean Git history, large data and model files kept out of version control |

---

## Highlighted work

### Food image classification (CNN, transfer learning, YOLO)
An 11-class food image classifier comparing three approaches: a custom CNN baseline, transfer learning with DenseNet121, and YOLO26 classification, with a side-by-side model comparison.
**Stack:** TensorFlow/Keras, Ultralytics YOLO
**Result:** `[add best accuracy here]`

### Tweet emotion detection (RNN family + Gradio)
Trains and compares SimpleRNN, LSTM, Bidirectional LSTM and GRU on tweet text, saves the best model, and serves it through a Gradio UI.
**Stack:** TensorFlow/Keras, scikit-learn, Gradio
**Result:** `[add best model and accuracy here]`

### Movie review sentiment (NLP)
Text pipeline covering tokenization, stemming/lemmatization, stop-word and emoji handling, with a Gradio front end. Includes a word embeddings experiment (gensim) on food data.
**Stack:** NLTK, spaCy, gensim, scikit-learn, Gradio

### Melanoma and multiclass image classification (CNN)
CNNs for melanoma (skin lesion) detection and a multiclass image project, plus a weather transfer-learning exercise.
**Stack:** TensorFlow/Keras

### Spotify Song Suggester (unsupervised learning)
Recommends similar tracks from audio features using clustering and similarity on a ~19 MB Spotify track dataset, with saved artifacts for fast lookups.
**Stack:** pandas, scikit-learn, PCA

### Customer and bank segmentation (unsupervised learning)
Mall customer clustering with K-means, hierarchical clustering and DBSCAN, and a PCA-based analysis on bank data.

---

## Learning roadmap

| Stage | Topics | Status |
|---|---|---|
| Python and statistics | Python, sampling, z-score, chi-square, ANOVA | Done |
| EDA and preprocessing | Null handling, duplicates, encoding, scaling | Done |
| Machine learning | Regression, classification, ensembles, tuning | Done |
| Unsupervised learning | Clustering, PCA, song suggester project | Done |
| Deep learning | ANN, CNN, NLP, RNN | Done |
| Computer vision | OpenCV, feature matching, image processing | In progress |
| GenAI and Transformers | Transformers, LLM applications | Upcoming |
| MLOps | Packaging and deploying models | Upcoming |

---

## Repo layout

```
AIML-progress/
├── python.ipynb                 # Python fundamentals
├── requirements.txt             # Python dependencies
├── supervised-learning/         # Statistics, EDA, regression, classification, tuning
│   ├── Materials/               # Class notebooks for this module
│   └── artifacts/               # Training logs and outputs
├── unsupervised-learning/       # Clustering, PCA, Spotify song suggester
│   ├── Materials/
│   └── artifacts/
├── deep-learning/
│   ├── ANN/                     # Feed-forward networks
│   ├── CNN/                     # Image classification, transfer learning, YOLO
│   ├── NLP/                     # Text preprocessing, embeddings, movie review project
│   └── RNN/                     # SimpleRNN, LSTM, BiLSTM, GRU, tweet emotion project
└── Computer-Vision/             # Current module
    └── Materials/
```

Each module keeps its own `Materials/` folder with the course notebooks, next to the assignments and projects built on them.

---

## Datasets

Large datasets are intentionally **not committed**. This keeps the repo fast to clone and follows standard ML practice. Small CSVs are tracked, and larger files (including image archives) go in a git-ignored `datasets/` folder.

| Dataset | Used for | Source |
|---|---|---|
| Hotel bookings | EDA and preprocessing | [Kaggle](https://www.kaggle.com/datasets/kundanbedmutha/hotel-booking-reservation) |
| Airline Satisfaction | Classification | [Kaggle](https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k) |
| Amazon Sale Report | EDA and ANN practice | See notebook |
| Heart attack prediction, loan approval, insurance, Titanic | ML classification and regression | Small CSVs, see notebooks |
| Spotify track dataset | Unsupervised learning | [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) |
| Facial expressions (FER2013) | CNN experiments | [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) |
| Melanoma | CNN | [Kaggle](https://www.kaggle.com/datasets/hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images) |
| Food-11 images | CNN, transfer learning, YOLO | [kaggle](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions) |
| Movie reviews, tweet emotions | NLP and RNN | [Kaggle](https://www.kaggle.com/competitions/nlp-getting-started) |

**Download a dataset:**

```bash
pip install kaggle
kaggle datasets download -d <owner>/<dataset-name> -p datasets --unzip
```

or inside a notebook:

```python
import kagglehub
path = kagglehub.dataset_download("<owner>/<dataset-name>")
```

---

## Run it locally

```bash
git clone https://github.com/Sudharsank05/AIML-progress.git
cd AIML-progress

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook
```

Download the datasets a notebook needs first (see above). Some notebooks were run on Google Colab, so file paths may need adjusting when you run them locally.

---

## Tech stack

**Languages and tools:** Python, Jupyter, Git/GitHub
**Data and ML:** NumPy, pandas, SciPy, statsmodels, scikit-learn, XGBoost, CatBoost, imbalanced-learn
**Deep learning:** TensorFlow, Keras, Ultralytics YOLO
**NLP:** NLTK, spaCy, gensim
**Computer vision:** OpenCV, scikit-image
**Visualization and apps:** Matplotlib, Seaborn, Gradio

---

## About me

I'm **Sudharsan K**, a B.E. Computer Science and Engineering graduate (P. A. College of Engineering and Technology, Pollachi; CGPA 8.3) and a frontend-focused full-stack developer. I work with React, Next.js and Node.js, and I'm adding machine learning and deep learning so I can ship products that are both well built and intelligent.

- Portfolio: [sudharsank.vercel.app](https://sudharsank.vercel.app/)
- GitHub: [Sudharsank05](https://github.com/Sudharsank05)
- Email: sudharsanpoy@gmail.com

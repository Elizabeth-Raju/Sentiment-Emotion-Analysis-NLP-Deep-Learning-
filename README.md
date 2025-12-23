# NLP + Deep Learning Sentiment / Emotion Analysis (BiLSTM)

## Project Objective
Build an NLP pipeline to classify **sentiment/emotions** from text using:
- Text preprocessing (tokenization, stopwords, stemming, lemmatization)
- Feature extraction (Bag of Words, TF-IDF)
- Deep Learning model (BiLSTM/RNN) for text classification
- Model evaluation and comparison (Accuracy, Macro F1-score)


## What the Notebook Does

### 1) Loading & Preprocessing
- Cleans text (lowercase, remove URLs, punctuation, extra spaces)
- Tokenizes text into words
- Removes stopwords
- Applies stemming (optional) and lemmatization (default)

### 2) Feature Extraction
- Bag of Words (BoW) using `CountVectorizer`
- TF-IDF using `TfidfVectorizer`

### 3) Model Development
**Classical baselines:**
- Naive Bayes (`MultinomialNB`)
- Linear SVM (`LinearSVC`)

**Deep Learning:**
- BiLSTM model with `Embedding` + `BiLSTM` + Dense layers

### 4) Model Evaluation & Comparison
- Evaluates models using:
  - Accuracy
  - Macro F1-score
- Displays a comparison table including the BiLSTM results


## Output / Deliverables
Running the notebook produces:
- Preprocessing examples (raw vs processed text)
- BoW & TF-IDF feature shapes
- Training/validation loss curve for BiLSTM
- Classification report (Accuracy + Macro F1)
- Final model comparison table

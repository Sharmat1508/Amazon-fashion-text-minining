# Amazon Fashion Text Mining 

This project analyzes Amazon Fashion product reviews using **NLP + Machine Learning** to uncover:
1) **similar reviews**,  
2) **common review themes (clusters)**, and  
3) **sentiment (positive vs negative)** for business insights.

---

## Project Goals
- Measure **semantic similarity** between customer reviews using **TF-IDF + cosine similarity**.
- Group reviews into **themes** using **clustering**.
- Build **sentiment classifiers** to identify unhappy customers and improve product decisions.
- Compare **traditional ML vs Deep Learning** performance.

---

## Dataset
- Source: Amazon Fashion Reviews dataset  
- Fields used (typical): `rating`, `reviewText` / cleaned text  
- Sentiment label used:
  - **Positive (1)** → rating **4 or 5**
  - **Negative (0)** → rating **1 or 2**
  - **Neutral (3)** → dropped (to keep labels clear)

---

## Workflow
### 1) Text Preprocessing
- Lowercasing
- Removing punctuation/special characters
- Stopword removal
- Creating `clean_text` for modeling

### 2) Similarity Analysis (TF-IDF + Cosine Similarity)
- Built TF-IDF vectors for reviews
- Computed cosine similarity matrix
- Identified **top similar review pairs**
- Visualized similarity using a **heatmap**

**Key takeaway:** Many short reviews like “perfect”, “great”, “nice product” show high similarity and create visible pockets in the heatmap.

---

## 3) Document Clustering
To discover common themes in reviews, we used **TF-IDF features** and clustering.

### K-Means Clustering
- Sampled **5,000 reviews** for efficiency
- Used **Elbow Method** to select optimal **k**
- Interpreted clusters using **top TF-IDF terms**
- Visualized clusters in **2D** using **TruncatedSVD**

**Common themes found:**
- Fit & size (fit, size, shoe, small, true)
- Comfort & material (soft, comfortable, fabric, cotton)
- Quality & value (quality, price, value, great)

### Agglomerative (Hierarchical) Clustering
- Applied on a subset (ex: **500 reviews**) for visualization
- Used linkage method (ex: `ward`)
- Visualized cluster groupings in 2D projection

---

## 4) Sentiment Classification (Traditional ML)
Models trained using **TF-IDF features**:
- Logistic Regression
- Multinomial Naive Bayes
- Linear SVM

Metrics reported:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

**Result:** Traditional ML models performed strongly (best model: **Linear SVM**), showing reliable separation of positive vs negative reviews even with class imbalance.

---

## 5) Deep Learning Extension (1D CNN)
As an optional extension, a **1D CNN** was trained on tokenized sequences:
- Tokenizer + padded sequences (max length set)
- Embedding + Conv1D + GlobalMaxPooling + Dense layers
- EarlyStopping used to reduce overfitting risk

**Result:** CNN achieved competitive performance but was slightly lower than the best traditional ML model.

---

## Business Insights (Why this matters)
This analysis can help teams:
- Automatically **flag negative reviews** for fast customer support follow-up
- Detect recurring issues like **sizing problems** or **poor material quality**
- Track changes in sentiment over time after product updates
- Prioritize improvements based on dominant complaint themes

---

## Files
- `AmazonFashionReviews.ipynb` → Full notebook (cleaning, similarity, clustering, ML + CNN)

---

## How to Run
### Option 1: Google Colab (recommended)
1. Upload `AmazonFashionReviews.ipynb` to Colab
2. Run cells top-to-bottom

### Option 2: Local (Jupyter)
Install dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn tensorflow

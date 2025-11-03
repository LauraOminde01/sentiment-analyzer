#  IMDb Movie Review Sentiment Analyzer

An interactive Streamlit web app that predicts whether a movie review is **positive** or **negative** using machine learning (Logistic Regression).  
This project demonstrates text preprocessing, sentiment classification, and data visualization.

---

##  Project Overview
The IMDb Sentiment Analyzer helps users instantly determine the sentiment of any movie review.  
It is built using a pre-trained ML model trained on the **IMDb Movie Reviews Dataset**.

---

##  Business Context
In the film industry, understanding audience feedback is essential for improving movie quality, marketing strategies, and audience targeting.  
This app provides insights into:
- How audiences feel about a particular movie or show.  
- The balance between positive and negative reviews.  
- The most common words associated with each sentiment.

---

## Problem Statement
Analyzing thousands of reviews manually is time-consuming and prone to human bias.  
This project automates the process by applying Natural Language Processing (NLP) techniques to classify reviews as **positive** or **negative**.

---

## How to Solve the Problem

To address the challenge of manually analyzing large amounts of textual data, we use **Natural Language Processing (NLP)** and **Machine Learning (ML)**.  
The process follows these main steps:

###  Data Collection
- Use the publicly available **IMDb Movie Reviews Dataset** with 50,000 labeled reviews (positive or negative).

###  Data Cleaning and Preprocessing
- Remove HTML tags, punctuation, and special characters.  
- Convert text to lowercase.  
- Remove stopwords and extra spaces.  
- Use **TF-IDF Vectorization** to convert text into numerical form for model training.

###  Exploratory Data Analysis (EDA)
- Visualize the sentiment distribution (positive vs. negative).  
- Create word clouds for both sentiments.  
- Detect class imbalance or noise in the dataset.

### Model Building
- Split the dataset into training and testing sets.  
- Train a **Logistic Regression** classifier using TF-IDF features.  
- Optimize model hyperparameters for better accuracy.

###  Model Evaluation
- Measure performance using:
  - Accuracy  
  - Precision  
  - Recall  
  - F1-score  
  - Confusion Matrix  
- Choose the model that balances precision and recall effectively.

###  Deployment with Streamlit
- Create an **interactive Streamlit web app** that allows users to:
  - Enter custom movie reviews.  
  - View instant predictions (positive/negative).  
  - Explore dataset insights and word clouds.

###  Business Impact
- Enables studios and marketers to **understand public sentiment** quickly.  
- Helps improve **marketing and production decisions**.  
- Reduces time and cost spent on manual review analysis.

---

##  Objectives
- Build a machine learning model that predicts review sentiment.  
- Create an interactive Streamlit app for real-time analysis.  
- Visualize sentiment distribution and key words from reviews.  
- Allow users to input custom reviews and get instant feedback.

---

##  Tech Stack
- **Frontend:** Streamlit  
- **Backend:** Python  
- **Libraries:** pandas, scikit-learn, seaborn, matplotlib, wordcloud  
- **Model:** Logistic Regression (TF-IDF Vectorizer)

---



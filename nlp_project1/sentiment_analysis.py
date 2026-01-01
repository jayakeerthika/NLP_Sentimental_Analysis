# Sentiment Analysis for Student Mental Health Dataset
# This script performs sentiment analysis to detect mental health risk indicators

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns

# Try to import NLTK for sentiment analysis
try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('stopwords', quiet=True)
    from nltk.corpus import stopwords
    NLTK_AVAILABLE = True
except ImportError:
    print("NLTK not installed. Install with: pip install nltk")
    NLTK_AVAILABLE = False

# Try to import TextBlob for additional sentiment analysis
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    print("TextBlob not installed. Install with: pip install textblob")
    TEXTBLOB_AVAILABLE = False


def load_data(filepath):
    """Load and display basic info about the dataset"""
    df = pd.read_csv(filepath)
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nColumns:\n{df.columns.tolist()}")
    print(f"\nFirst few rows:\n{df.head()}")
    return df


def preprocess_data(df):
    """Preprocess the data for sentiment analysis"""
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)
    
    # Handle missing values
    print(f"\nMissing values before:\n{df.isnull().sum()}")
    df['Age'].fillna(df['Age'].median(), inplace=True)
    
    # Create text column by combining relevant survey responses
    df['text'] = (
        df['What is your course?'].astype(str) + " " +
        df['Your current year of Study'].astype(str) + " " +
        df['Marital status'].astype(str) + " " +
        df['Do you have Depression?'].astype(str) + " " +
        df['Do you have Anxiety?'].astype(str) + " " +
        df['Do you have Panic attack?'].astype(str)
    )
    
    # Create risk label based on mental health indicators
    df['risk'] = ((df['Do you have Depression?'] == 'Yes') | 
                  (df['Do you have Anxiety?'] == 'Yes') | 
                  (df['Do you have Panic attack?'] == 'Yes')).astype(int)
    
    df['risk_label'] = df['risk'].map({0: 'Low Risk', 1: 'High Risk'})
    
    print(f"\nRisk distribution:\n{df['risk_label'].value_counts()}")
    
    return df


def clean_text(text):
    """Clean text for analysis"""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def perform_vader_sentiment(df):
    """Perform VADER sentiment analysis"""
    if not NLTK_AVAILABLE:
        print("VADER sentiment analysis skipped (NLTK not available)")
        return df
    
    print("\n" + "=" * 60)
    print("VADER SENTIMENT ANALYSIS")
    print("=" * 60)
    
    sia = SentimentIntensityAnalyzer()
    
    # Calculate sentiment scores
    df['vader_scores'] = df['text'].apply(lambda x: sia.polarity_scores(str(x)))
    df['vader_compound'] = df['vader_scores'].apply(lambda x: x['compound'])
    df['vader_pos'] = df['vader_scores'].apply(lambda x: x['pos'])
    df['vader_neg'] = df['vader_scores'].apply(lambda x: x['neg'])
    df['vader_neu'] = df['vader_scores'].apply(lambda x: x['neu'])
    
    # Classify sentiment
    df['vader_sentiment'] = df['vader_compound'].apply(
        lambda x: 'Positive' if x >= 0.05 else ('Negative' if x <= -0.05 else 'Neutral')
    )
    
    print(f"\nVADER Sentiment Distribution:\n{df['vader_sentiment'].value_counts()}")
    print(f"\nAverage compound score: {df['vader_compound'].mean():.4f}")
    print(f"Average positive score: {df['vader_pos'].mean():.4f}")
    print(f"Average negative score: {df['vader_neg'].mean():.4f}")
    
    return df


def perform_textblob_sentiment(df):
    """Perform TextBlob sentiment analysis"""
    if not TEXTBLOB_AVAILABLE:
        print("TextBlob sentiment analysis skipped (TextBlob not available)")
        return df
    
    print("\n" + "=" * 60)
    print("TEXTBLOB SENTIMENT ANALYSIS")
    print("=" * 60)
    
    df['textblob_polarity'] = df['text'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
    df['textblob_subjectivity'] = df['text'].apply(lambda x: TextBlob(str(x)).sentiment.subjectivity)
    
    df['textblob_sentiment'] = df['textblob_polarity'].apply(
        lambda x: 'Positive' if x > 0 else ('Negative' if x < 0 else 'Neutral')
    )
    
    print(f"\nTextBlob Sentiment Distribution:\n{df['textblob_sentiment'].value_counts()}")
    print(f"\nAverage polarity: {df['textblob_polarity'].mean():.4f}")
    print(f"Average subjectivity: {df['textblob_subjectivity'].mean():.4f}")
    
    return df


def train_classification_model(df):
    """Train a classification model for mental health risk prediction"""
    print("\n" + "=" * 60)
    print("MACHINE LEARNING CLASSIFICATION")
    print("=" * 60)
    
    # Prepare text features
    df['clean_text'] = df['text'].apply(clean_text)
    
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
    X = vectorizer.fit_transform(df['clean_text'])
    y = df['risk']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")
    
    # Train Logistic Regression
    print("\n--- Logistic Regression ---")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    
    print(f"Accuracy: {accuracy_score(y_test, lr_pred):.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, lr_pred)}")
    
    # Train Random Forest
    print("\n--- Random Forest ---")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    
    print(f"Accuracy: {accuracy_score(y_test, rf_pred):.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, rf_pred)}")
    
    return vectorizer, lr_model, rf_model


def analyze_sentiment_by_group(df):
    """Analyze sentiment patterns by different groups"""
    print("\n" + "=" * 60)
    print("SENTIMENT ANALYSIS BY GROUP")
    print("=" * 60)
    
    # By Gender
    print("\n--- By Gender ---")
    gender_stats = df.groupby('Choose your gender').agg({
        'risk': 'mean',
    }).round(3)
    print(gender_stats)
    
    # By Year of Study
    print("\n--- By Year of Study ---")
    year_stats = df.groupby('Your current year of Study').agg({
        'risk': 'mean',
    }).round(3)
    print(year_stats)
    
    # By CGPA
    print("\n--- By CGPA ---")
    cgpa_stats = df.groupby('What is your CGPA?').agg({
        'risk': 'mean',
    }).round(3)
    print(cgpa_stats)


def visualize_results(df):
    """Create visualizations for the sentiment analysis"""
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Risk Distribution
    ax1 = axes[0, 0]
    risk_counts = df['risk_label'].value_counts()
    colors = ['#2ecc71', '#e74c3c']
    ax1.pie(risk_counts, labels=risk_counts.index, autopct='%1.1f%%', colors=colors, startangle=90)
    ax1.set_title('Mental Health Risk Distribution', fontsize=12, fontweight='bold')
    
    # 2. Mental Health Issues Distribution
    ax2 = axes[0, 1]
    mental_health_cols = ['Do you have Depression?', 'Do you have Anxiety?', 'Do you have Panic attack?']
    counts = [df[col].value_counts().get('Yes', 0) for col in mental_health_cols]
    labels = ['Depression', 'Anxiety', 'Panic Attack']
    bars = ax2.bar(labels, counts, color=['#3498db', '#9b59b6', '#e67e22'])
    ax2.set_title('Mental Health Issues Count', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Count')
    for bar, count in zip(bars, counts):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                str(count), ha='center', va='bottom', fontweight='bold')
    
    # 3. Risk by Gender
    ax3 = axes[1, 0]
    gender_risk = df.groupby(['Choose your gender', 'risk_label']).size().unstack(fill_value=0)
    gender_risk.plot(kind='bar', ax=ax3, color=['#2ecc71', '#e74c3c'])
    ax3.set_title('Risk Distribution by Gender', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Gender')
    ax3.set_ylabel('Count')
    ax3.legend(title='Risk Level')
    ax3.tick_params(axis='x', rotation=0)
    
    # 4. Risk by Year of Study
    ax4 = axes[1, 1]
    year_risk = df.groupby('Your current year of Study')['risk'].mean()
    year_risk.plot(kind='bar', ax=ax4, color='#3498db')
    ax4.set_title('Average Risk Score by Year of Study', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Year of Study')
    ax4.set_ylabel('Average Risk Score')
    ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('sentiment_analysis_results.png', dpi=300, bbox_inches='tight')
    print("Visualization saved as 'sentiment_analysis_results.png'")
    plt.show()


def main():
    """Main function to run the complete sentiment analysis"""
    print("\n" + "=" * 60)
    print("STUDENT MENTAL HEALTH SENTIMENT ANALYSIS")
    print("=" * 60)
    
    # Load data
    df = load_data("Student Mental health.csv")
    
    # Preprocess data
    df = preprocess_data(df)
    
    # Perform VADER sentiment analysis
    df = perform_vader_sentiment(df)
    
    # Perform TextBlob sentiment analysis
    df = perform_textblob_sentiment(df)
    
    # Train classification models
    vectorizer, lr_model, rf_model = train_classification_model(df)
    
    # Analyze sentiment by groups
    analyze_sentiment_by_group(df)
    
    # Visualize results
    visualize_results(df)
    
    # Save results
    output_cols = ['Choose your gender', 'Age', 'What is your course?', 
                   'Your current year of Study', 'risk', 'risk_label']
    
    if NLTK_AVAILABLE:
        output_cols.extend(['vader_compound', 'vader_sentiment'])
    if TEXTBLOB_AVAILABLE:
        output_cols.extend(['textblob_polarity', 'textblob_sentiment'])
    
    df[output_cols].to_csv('sentiment_analysis_output.csv', index=False)
    print("\n" + "=" * 60)
    print("Results saved to 'sentiment_analysis_output.csv'")
    print("=" * 60)
    
    return df


if __name__ == "__main__":
    df = main()

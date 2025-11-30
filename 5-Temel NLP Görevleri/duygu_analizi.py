"""
 Duygu analizi: Amazon veriseti kullanılacak
 Amazon veriseti içindeki yorumların pozitif mi yoksa negatif mi oldfuğunu bulacağız
 binary classification
"""

# imports
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
 
nltk.download("vader_lexicon") # sentiment analiz için olan gerekli dataset
nltk.download("stopwords") #stopwords
nltk.download("punkt")
nltk.download("wordnet")
nltk.download("omw-1.4")


# veriseti yükle
df=pd.read_csv("amazon.csv")

# text cleaning and preprocessing
lemmatizer=WordNetLemmatizer()
def clean_preprocess(text):
    # tokenize
    tokens=word_tokenize(text.lower())
    
    #stopwords
    filtered_tokens= [token for token in tokens if token not in stopwords.words("english")]
    
    # lemmatizetion
    lemmetized_tokens=[lemmatizer.lemmatize(token) for (token) in filtered_tokens]
    
    # join
    processed_text=" ".join(lemmetized_tokens)
    
    return processed_text

df["reviewText2"]=df["reviewText"].apply(clean_preprocess)

#sentiment analaysis
analizer=SentimentIntensityAnalyzer()

def get_sentiment(text):
    score=analizer.polarity_scores(text)
    
    sentiment=1 if score["pos"]>0 else 0
    
    return sentiment

df["sentiment"]=df["reviewText2"].apply(get_sentiment)

# evaliation
from sklearn.metrics import confusion_matrix,classification_report

cm=confusion_matrix(df["Positive"],df["sentiment"])
print (f"Confusion matrix : {cm}" )

"""
                           0     1
Confusion matrix : 0 - [[ 1131  3636]
                   1 - [  576 14657]]
"""

cr=classification_report(df["Positive"],df["sentiment"])
print (f"Classification Report : {cr}" )

"""
Classification Report :               precision    recall  f1-score   support

                                       0       0.66      0.24      0.35      4767
                                       1       0.80      0.96      0.87     15233
                            
                                accuracy                           0.79     20000
                               macro avg       0.73      0.60      0.61     20000
                            weighted avg       0.77      0.79      0.75     20000
"""
    


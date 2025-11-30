"""
Spam sms veri seti (spam/ham) Binary Classification problemi with decision Tree
"""

# import libraries
import pandas as pd


# veriseti yükle
data=pd.read_csv("spam.csv", encoding="latin1")
data.drop(['Unnamed: 2','Unnamed: 3','Unnamed: 4'], axis=1, inplace=True)
data.columns=["label","text"]

# EDA: Keşifsel veri analizi : missing value
print(data.isna().sum())
"""
label    0
text     0
"""


# %% Text cleaning & preprocessing
import nltk
nltk.download("stopwords") # stopwords dataset
nltk.download("wordnet") # lemma (kelime kökü) bulmak için gereken dataset
nltk.download("omw-1.4") # wordnet'e ait farklı dillerin kelime anlamlarını içeren bir veriseti

import re
from nltk.corpus import stopwords  # stopwords
from nltk.stem import WordNetLemmatizer # lemmatization için

english_stopwords=stopwords.words("english")

text=list(data.text)

lemmetizer=WordNetLemmatizer()
corpus=[]

for i in range(len(text)):

    # özel karakterler kaldır. 
    r= re.sub("[^a-zA-Z]", " ", text[i])

    # küçük harfe çevir
    r=r.lower()

    # tokenization
    r=r.split()

    # stop words
    r=[word for word in r if word not in english_stopwords]

    # lemitazion
    r=[lemmetizer.lemmatize(word) for word in r]
    
    r=" ".join(r)
    
    corpus.append(r)
    
    
data["text2"]=corpus

# %% 

x=data["text2"]
y=data["label"] # target data

from sklearn.model_selection import train_test_split
xtrain,xtest, ytrain,ytest = train_test_split(x,y, test_size=0.2,random_state=42)

#feature extraction: bag of words

from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer()

x_train_cv=cv.fit_transform(xtrain)

# classifier training : model train & evaluation

from sklearn.tree import DecisionTreeClassifier

dt=DecisionTreeClassifier()

dt.fit(x_train_cv, ytrain) # eğitim

x_test_cv=cv.transform(xtest)


# %% prediction

prediction= dt.predict(x_test_cv)

from sklearn.metrics import confusion_matrix

cm=confusion_matrix(ytest,prediction)

accuracy=100 * (sum(sum(cm)) - cm[1,0] - cm[0,1]) /sum(sum(cm))

print (f"Başarım : {accuracy}")

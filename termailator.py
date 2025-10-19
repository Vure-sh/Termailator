import numpy as np
import pandas as pd
import matplotlib as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
#model
from sklearn.naive_bayes import MultinomialNB
#evaluation
from sklearn.metrics import accuracy_score, classification_report

#dataframe
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])

#print(df.head())

#train-test split
X_train , X_test , y_train , y_test = train_test_split(
    
    df["message"], df['label'] , test_size=0.2 , random_state=42
                                                       
                                                       )

#text vectorization .... duh
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

#this should work ig..... no one knows
model = MultinomialNB()
model.fit(X_train_tfidf,y_train)

#Evaluation!!!
#test = model.predict(X_test_tfidf)
#print(f"Accuracy {accuracy_score(y_test, test)}")
#print(classification_report(y_test,test))

def guess(msg):
    #vectorize
    vect = vectorizer.transform([msg])
    pred = model.predict(vect)[0]
    print(f"uhhhh its {pred} ig ??? yeah just maybe ")

guess("You have won 999 E_kittens from discord , click the link below to claim ! ")

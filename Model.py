import pandas as pandas
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
import joblib
dataframe = pandas.read_csv("miniSentences.csv")
sentence_df = dataframe['sentence']
tags_df = dataframe['Tag']
tags=["ENG", "FIL", "CS", "OTH"]

x_train, x_test, y_train, y_test=train_test_split(sentence_df,tags_df,test_size=0.9,random_state=67) #No random state yet, i'm tryna see smth

count_vectorizer = CountVectorizer(ngram_range=(1,3))

char_vectorizer = CountVectorizer(analyzer="char", ngram_range=(2,3)) #d, e are valid sounds as well, so I'm not sure to make it 1-3...

union = FeatureUnion([("Words", count_vectorizer),("chars", char_vectorizer)])

ngrams_train = union.fit_transform(x_train)
ngrams_test = union.transform(x_test)

model=ComplementNB()
model.fit(ngrams_train,y_train)

accuracy=model.score(ngrams_test,y_test)

print(accuracy)

joblib.dump(model, 'model.pkl')

import pandas as pandas
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
import joblib
dataframe = pandas.read_csv("MiniSentences.csv")
sentence_df = dataframe['sentence']
tags_df = dataframe['Tag']

x_temp, x_test, y_temp, y_test = train_test_split(sentence_df, tags_df, test_size=0.15, random_state=67) #No random state yet, i'm tryna see smth
x_train, x_val, y_train, y_val = train_test_split( x_temp, y_temp, test_size=0.15/0.85, random_state=67)

count_vectorizer = CountVectorizer(ngram_range=(1,3))

char_vectorizer = CountVectorizer(analyzer="char", ngram_range=(2,3)) #d, e are valid sounds as well, so I'm not sure to make it 1-3...

union = FeatureUnion([("Words", count_vectorizer),("chars", char_vectorizer)])

ngrams_train = union.fit_transform(x_train)
ngrams_val = union.transform(x_val)
ngrams_test = union.transform(x_test)

model=ComplementNB()
model.fit(ngrams_train,y_train)

val_accuracy = model.score(ngrams_val,y_val)
accuracy=model.score(ngrams_test,y_test)

print(accuracy)

joblib.dump(model, 'model.pkl')

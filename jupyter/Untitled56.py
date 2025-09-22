#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import re
import nltk
import string


# In[1]:


import pickle


# In[4]:


stopwords.words('english')


# In[3]:


df = pd.read_csv('C://hemil//programming_sentiment//train_E6oV3lV.csv')
df.head()


# In[4]:


df['text_lower']  = df['tweet'].str.lower()
df['text_lower'].head()


# In[5]:


df['text_punct'] = df['tweet'].str.replace('[^\w\s]','')
df['text_punct'].head()


# In[3]:


from nltk.corpus import stopwords
STOPWORDS = set(stopwords.words('english'))


# In[7]:


def stopwords(text):
    return " ".join([word for word in str(text).split() if word not in STOPWORDS])
# Applying the stopwords to 'text_punct' and store into 'text_stop'
df["text_stop"] = df["text_punct"].apply(stopwords)
df["text_stop"].head()


# In[8]:


from collections import Counter
cnt = Counter()
for text in df["text_stop"].values:
    for word in text.split():
        cnt[word] += 1
        
cnt.most_common(10)


# In[9]:


freq = set([w for (w, wc) in cnt.most_common(10)])


# In[10]:


def freqwords(text):
    return " ".join([word for word in str(text).split() if word not 
in freq])
# Passing the function freqwords
df["text_common"] = df["text_stop"].apply(freqwords)
df["text_common"].head()


# In[11]:


freq = pd.Series(' '.join(df['text_common']).split()).value_counts()[-10:] # 10 rare words
freq = list(freq.index)
df['text_rare'] = df['text_common'].apply(lambda x: " ".join(x for x in x.split() if x not in freq))
df['text_rare'].head()


# In[12]:


from textblob import TextBlob
df['text_rare'][:5].apply(lambda x: str(TextBlob(x).correct()))


# In[13]:


def emoji(string):
    emoji_pattern = re.compile("["
                           u"\U0001F600-\U0001F64F"  # emoticons
                           u"\U0001F300-\U0001F5FF"  # symbols & pictographs
                           u"\U0001F680-\U0001F6FF"  # transport & map symbols
                           u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
                           u"\U00002702-\U000027B0"
                           u"\U000024C2-\U0001F251"
                           "]+", flags=re.UNICODE)
    return emoji_pattern.sub(r'', string)
emoji("")
#passing the emoji function to 'text_rare'
df['text_rare'] = df['text_rare'].apply(emoji)


# In[14]:


from emot.emo_unicode import UNICODE_EMO, EMOTICONS
# Function for removing emoticons
def remove_emoticons(text):
    emoticon_pattern = re.compile(u'(' + u'|'.join(k for k in EMOTICONS) + u')')
    return emoticon_pattern.sub(r'', text)
remove_emoticons("")
# applying remove_emoticons to 'text_rare'
df['text_rare'] = df['text_rare'].apply(remove_emoticons)


# In[15]:


from emot.emo_unicode import UNICODE_EMO, EMOTICONS
# Converting emojis to words
def convert_emojis(text):
    for emot in UNICODE_EMO:
        text = text.replace(emot, "_".join(UNICODE_EMO[emot].replace(",","").replace(":","").split()))
        return text


# In[16]:


def convert_emoticons(text):
    for emot in EMOTICONS:
        text = re.sub(u'('+emot+')', "_".join(EMOTICONS[emot].replace(",","").split()), text)
        return text
# Example
text = "Hello :-) :-)"
convert_emoticons(text)
text1 = "Hilarious 😂"
convert_emojis(text1)
# Passing both functions to 'text_rare'
df['text_rare'] = df['text_rare'].apply(convert_emoticons)
df['text_rare'] = df['text_rare'].apply(convert_emojis)


# In[17]:


def remove_urls(text):
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    return url_pattern.sub(r'', text)
# Examples
text = "This is my website, https://www.abc.com"
remove_urls(text)
#Passing the function to 'text_rare'
df['text_rare'] = df['text_rare'].apply(remove_urls)


# In[18]:


def tokenization(text):
    text = re.split('\W+', text)
    return text
# Passing the function to 'text_rare' and store into'text_token'
df['text_token'] = df['text_rare'].apply(lambda x: tokenization(x.lower()))
df[['text_token']].head()


# In[19]:


from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer


# In[20]:


lemmatizer = WordNetLemmatizer()


# In[21]:


wordnet_map = {"N":wordnet.NOUN, "V":wordnet.VERB, "J":wordnet.ADJ, "R":wordnet.ADV} 


# In[22]:


def lemmatize_words(text):
    pos_tagged_text = nltk.pos_tag(text.split())
    return " ".join([lemmatizer.lemmatize(word, wordnet_map.get(pos[0], wordnet.NOUN)) for word, pos in pos_tagged_text])


# In[23]:


df["text_lemma"] = df["text_rare"].apply(lemmatize_words)


# In[88]:


df.head()


# In[30]:


from sklearn.pipeline import Pipeline


# In[31]:


from sklearn.feature_extraction.text import CountVectorizer


# In[28]:


from sklearn.feature_extraction.text import TfidfTransformer


# In[32]:


from sklearn.naive_bayes import MultinomialNB


# In[33]:


pipeline=Pipeline([
    ('bow',CountVectorizer()),
    ('tfidf',TfidfTransformer()),
    ('classifier',MultinomialNB())
])


# In[34]:


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(df['text_lemma'], df['label'], test_size=0.3, random_state=42)


# In[35]:


pipeline.fit(X_train,y_train)


# In[37]:


predictions=pipeline.predict(X_test)
print(len(predictions))


# In[39]:


filename = 'C://hemil//programming_sentiment//jupyter//demo.sav'
pickle.dump(pipeline, open(filename, 'wb'))


# In[41]:


loaded_model = pickle.load(open(filename, 'rb'))


# In[43]:


loaded_model.predict(X_test)


# In[57]:


from sklearn.metrics import classification_report,confusion_matrix


# In[32]:


print(confusion_matrix(y_test,predictions))
print('\n')
print(classification_report(y_test,predictions))


# In[57]:


df['tweet'].count()


# In[44]:


from sklearn.svm import SVC


# In[45]:


from sklearn.linear_model import SGDClassifier


# In[46]:


from sklearn.model_selection import GridSearchCV


# In[47]:


param_grid={'C':[0.1,1,10,100,1000], 'gamma':[1,0.1,0.01,0.001,0.0001]}


# In[48]:


grid=GridSearchCV(SVC(),param_grid,verbose=3)


# In[52]:


pipeline1=Pipeline([
    ('bow',CountVectorizer()),
    ('tfidf',TfidfTransformer()),
    ('classifier',GridSearchCV(SVC(),param_grid={'C':[0.001,0.1,10,100,1000], 'gamma':[5,1,0.1,0.01,0.001,0.0001]},verbose=3))
])


# In[53]:


X_train2, X_test2, y_train2, y_test2 = train_test_split(df['text_lemma'], df['label'], test_size=0.3, random_state=42)


# In[54]:


pipeline1.fit(X_train2,y_train2)


# In[55]:


predictions2=pipeline1.predict(X_test2)


# In[59]:


filename = 'C://hemil//programming_sentiment//jupyter//demo2_svm.sav'
pickle.dump(pipeline1, open(filename, 'wb'))


# In[60]:


loaded_model2 = pickle.load(open(filename, 'rb'))


# In[61]:


loaded_model2.predict(X_test)


# In[75]:





# In[58]:


print(confusion_matrix(y_test2,predictions2))
print('\n')
print(classification_report(y_test2,predictions2))


# In[77]:


from sklearn.ensemble import RandomForestClassifier


# In[80]:


pipeline2=Pipeline([
    ('bow',CountVectorizer()),
    ('tfidf',TfidfTransformer()),
    ('classifier',RandomForestClassifier(n_estimators=200))
])
    


# In[81]:


pipeline2.fit(X_train,y_train)


# In[83]:


predictions3=pipeline2.predict(X_test)


# In[84]:


print(confusion_matrix(y_test,predictions3))
print('\n')
print(classification_report(y_test,predictions3))


# In[85]:


filename = 'C://hemil//programming_sentiment//jupyter//demo3_random.sav'
pickle.dump(pipeline2, open(filename, 'wb'))


# In[86]:


loaded_model3 = pickle.load(open(filename, 'rb'))


# In[87]:


loaded_model3.predict(X_test)


# In[ ]:





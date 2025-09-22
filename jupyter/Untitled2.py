#!/usr/bin/env python
# coding: utf-8

# In[54]:


import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# In[55]:


tweets=pd.read_csv('C://hemil//programming_sentiment//train_E6oV3lV.csv')


# In[56]:


tweets.head()


# In[57]:


tweets.groupby('label').describe()


# In[58]:


tweets['length']=tweets['tweet'].apply(len)


# In[59]:


tweets.head()


# In[60]:


tweets['length'].plot.hist(bins=50)


# In[61]:


tweets['length'].describe()


# In[62]:


import string


# In[63]:


from nltk.corpus import stopwords


# In[64]:


#stopwords.words('english')
def text_process(mess):
    nonpunc=[char for char in mess if char not in string.punctuation]
    nonpunc=''.join(nonpunc)
    return [word for word in nonpunc.split() if word.lower() not in stopwords.words('english')]


# In[65]:


string.punctuation


# In[66]:


tweets['tweet'].apply(text_process)


# In[67]:


from sklearn.feature_extraction.text import CountVectorizer


# In[68]:


bow_transformer=CountVectorizer(analyzer=text_process).fit(tweets['tweet'])


# In[69]:


bow=bow_transformer.transform(tweets['tweet'])


# In[70]:


from sklearn.feature_extraction.text import TfidfTransformer


# In[72]:


tfidf_transformer=TfidfTransformer().fit(bow)


# In[74]:


tfidf=tfidf_transformer.transform(bow)


# In[76]:


from sklearn.naive_bayes import MultinomialNB


# In[78]:


from sklearn.model_selection import train_test_split


# In[80]:


X_train, X_test, y_train, y_test = train_test_split(tweets['tweet'],tweets['label'], test_size=0.3, random_state=42)


# In[82]:


from sklearn.pipeline import Pipeline


# In[83]:


pipeline=Pipeline([
    ('bow',CountVectorizer(analyzer=text_process)),
    ('tfidf',TfidfTransformer()),
    ('classifier',MultinomialNB())
])


# In[85]:


pipeline.fit(X_train,y_train)


# In[87]:


predictions=pipeline.predict(X_test)


# In[89]:


from sklearn.metrics import classification_report,confusion_matrix


# In[90]:


print(confusion_matrix(y_test,predictions))
print('\n')
print(classification_report(y_test,predictions))


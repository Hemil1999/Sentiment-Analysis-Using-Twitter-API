import numpy as np
import pandas as pd
import re
import nltk
import string
import pickle
import os

#df=pd.read_csv('C:/hemil/final year project/result.csv',names=['datetime','tweet'])
   
def func_model(X_test):

    loaded_model = pickle.load(open('C:/hemil/programming_sentiment/jupyter/demo2_svm.sav', 'rb'))
    predictions=loaded_model.predict(X_test)
    print('\n')
    print(predictions)


#os.remove("C:/hemil/final year project/result.csv")
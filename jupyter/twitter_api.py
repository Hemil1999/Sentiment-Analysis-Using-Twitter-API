import tweepy
import pandas as pd
import csv
from datetime import datetime, timedelta
from tweepy import OAuthHandler
acc_token = 'XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX'
acc_secret = 'XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX'
cons_key = 'XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX'
cons_secret = 'XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX'

def authentication(cons_key, cons_secret, acc_token, acc_secret):
    auth = tweepy.OAuthHandler(cons_key, cons_secret)
    auth.set_access_token(acc_token, acc_secret)
    api = tweepy.API(auth)
    return api
   






API = authentication(cons_key, cons_secret, acc_token, acc_secret)

print(API)

csvFile = open('C://hemil//final year project//result.csv', 'a')

#Use csv writer
csvWriter = csv.writer(csvFile)

def search_tweets(keyword, total_tweets):
    today_datetime = datetime.today().now()
    yesterday_datetime = today_datetime - timedelta(days=1)
    today_date = today_datetime.strftime('%Y-%m-%d')
    yesterday_date = yesterday_datetime.strftime('%Y-%m-%d')
    api = authentication(cons_key,cons_secret,acc_token,acc_secret)
    
    search_result = tweepy.Cursor(api.search,
                                  q=keyword,
                                  since=yesterday_date,
                                  result_type='popular',
                                  lang='en').items(total_tweets)
    return search_result



search=search_tweets("good news",100)


for tweet in search:
    csvWriter.writerow([tweet.created_at, tweet.text.encode('utf-8')])
    print(tweet.text)
csvFile.close()



import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
# data_path = './dist/electronics/categories/computers/u5i5/profile.csv'
# data_path = './dist/electronics/categories/camera/u5i5/profile.csv'
data_path = './dist/cellphone/u5i5/profile.csv'
# data_path = './dist/toys/u5i5/profile.csv'

df = pd.read_csv(data_path)

df['reviewID'] = df['reviewerID'].map(str) + '-' + df['asin'].map(str)

reviews = df.groupby('reviewID')['sentence'].apply(list)
reviews = reviews.reset_index()
reviews['review'] = reviews['sentence'].apply(lambda x: ' . '.join(x))


def compute_similarity(corpus):
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(X, X)
    return np.mean([scores[(0,y)] for y in range(1, len(scores)-1)])




reviews['user'] = reviews['reviewID'].apply(lambda x: x.split('-')[0])
reviews['item'] = reviews['reviewID'].apply(lambda x: x.split('-')[1])

result = defaultdict(list)
for idx, tup in tqdm(enumerate(reviews.itertuples())):
    if idx == 1000:
        break
    reviewer, item = tup[1].split('-')
    current_review = tup[3]
    current_user_reviews = reviews[(reviews['user']==reviewer)&(reviews['item']!=item)]['review'].tolist()
    current_item_reviews = reviews[(reviews['user']!=reviewer)&(reviews['item']==item)]['review'].tolist()
    if len(current_user_reviews) > 1:
        result[(reviewer, item)].append(compute_similarity([current_review] + current_user_reviews))
        for current_item_review in current_item_reviews:
            result[(reviewer, item)].append(compute_similarity([current_item_review] + current_user_reviews))

similarity_by_same_user = np.mean([x[0] for x in result.values()])
similarity_by_other_users = np.mean(sum([x[1:] for x in result.values()], []))

similarity_by_same_user

similarity_by_other_users



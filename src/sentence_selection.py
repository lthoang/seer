from util import *
from defs import *
from efm import EfmOutputParser
from mter import MterOutputParser
from uflp_ext import Company, Customer, Facility, FacilityTypeDemand, solve_uflp_ext
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from itertools import chain
from tqdm import tqdm
import os
import csv
import argparse
import pandas as pd
import numpy as np
import multiprocessing as mp

SENTENCE_SELECTION_OUTPUT_HEADER = ['user', 'item', 'selected sentences', 'ground truth', 'source reviews', 'source', 'demand', 'ground truth aspects']


def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data/', help='Input directory')
  parser.add_argument('-o', '--out', type=str, default='dist', help='Ouput directory')
  parser.add_argument('-n', '--num_sentences', type=int, default=5, help='Number of sentences to select')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  parser.add_argument('-mter', '--mter_dir', type=str, default='data/mter_result')
  return parser.parse_args()

def export_select_sentences(writer, train, test, user, item, index2aspect, aspects, aspectCounts, aspectVectorByUser, reviewerOfReview, n_sentences):
  aspect2count = {aspect:count for aspect, count in zip(aspects, aspectCounts)}
  userAspectVector = aspectVectorByUser[user]
  demands = getDemands(userAspectVector, index2aspect, aspect2count, n_sentences)
  aspect2demand = {facility.type: facility.demand for facility in demands}
  facilities, customers = getFacilitiesAndCustomers(item, train, aspect2demand)
  companies = getCompanies(user, aspectVectorByUser, reviewerOfReview, facilities)
  costs = getCosts(facilities)

  selectedFacilities, selectedCompanies = solve_uflp_ext(companies, facilities, customers, demands, costs)

  selectedSentences = ' . '.join([facilities[i].content for i in range(len(facilities)) if i in selectedFacilities])
  sources = ', '.join([str(facilities[i].name) for i in range(len(facilities)) if i in selectedFacilities])
  sourceReviews = ', '.join([companies[i].name for i in range(len(companies)) if i in selectedCompanies])
  aspectDemands = ', '.join(['{}={}'.format(aspect, demand) for aspect, demand in aspect2demand.items()])
  groundTruth = ' . '.join(test[(test['reviewerID'] == user) & (test['asin'] == item)]['sentence'].tolist())
  groundTruthAspects = ', '.join(test[(test['reviewerID'] == user) & (test['asin'] == item)]['aspect'].tolist())

  result = {'user': user, 'item': item, 'selected sentences': selectedSentences, 'ground truth': groundTruth, 'source reviews': sourceReviews, 'source': sources, 'demand': aspectDemands, 'ground truth aspects': groundTruthAspects}
  writer.writerow(result)
  print('Done export for user %s item %s' % (user, item), 'result', result)

def getCompanies(user, aspectVectorByUser, reviewerOfReview, facilities):
  companies = []
  userAspectVector = aspectVectorByUser[user].reshape(1, -1)
  reviews = set()
  for facility in facilities:
    review = facility.company
    if review not in reviews:
      reviews.add(review)
      reviewerAspectVector = aspectVectorByUser[reviewerOfReview[review]].reshape(1, -1)
      score = cosine_similarity(userAspectVector, reviewerAspectVector).sum()
      cost = 1 - score
      companies.append(Company(review, cost))
  return companies

def getDemands(userAspectVector, index2aspect, aspect2count, n_sentences, N=5):
  demands = []
  aspectVec = []
  total = sum(aspect2count.values())
  count = 0
  for i in (-userAspectVector).argsort():
    if index2aspect[i] not in aspect2count:
      continue
    aspectCount = aspect2count[index2aspect[i]]
    t = (-np.log((N + 2 - userAspectVector[i]) / (N + userAspectVector[i])))
    # print(t)
    demand = round(t * (n_sentences / total))
    if demand > 0:
      if demand > aspectCount:
        demand = aspectCount
    else:
      demand = 1
    if aspectCount > 0:
      demands.append(FacilityTypeDemand(index2aspect[i], demand))
      count += 1
    if count >= n_sentences:
      break
  return demands

def getCosts(facilities):
  corpus = [facility.content for facility in facilities]
  vectorizer = TfidfVectorizer()
  X = vectorizer.fit_transform(corpus)
  similarities = cosine_similarity(X,X)
  costs = similarities.max() - similarities
  return costs

def getFacilitiesAndCustomers(item, train, aspect2demand):
  facilities = []
  customers = []
  candidates = train[(train['asin'] == item) & (train['aspect'].isin(list(aspect2demand.keys())))]
  for idx, row in candidates.iterrows():
    if row['aspect'] in aspect2demand:
      facilities.append(Facility(row['index'], row['aspect'], row['reviewID'], row['sentence']))
      customers.append(Customer(row['index'], row['aspect'], row['reviewID'], row['sentence']))
  return facilities, customers

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  train = pd.read_csv(os.path.join(args.indir, TRAIN_FILENAME))
  test = pd.read_csv(os.path.join(args.indir, TEST_FILENAME))

  efm_parser = EfmOutputParser(args.indir, args.efm_dir)
  aspect2index = efm_parser.aspect2index
  index2aspect = {v:k for k,v in aspect2index.items()}
  aspectVectorByUser = efm_parser.get_predicted_user_aspect_vec()

  train = train.reset_index()
  train['reviewID'] = train['reviewerID'].map(str) + '-' + train['asin'].map(str) + '-' + train['unixReviewTime'].map(str)
  itemAspectCount = train.groupby(['asin','aspect']).size().reset_index(name='count')
  itemAspect = itemAspectCount.groupby(['asin'])['aspect'].apply(list).reset_index()
  itemAspect['count'] = itemAspect['asin'].map(itemAspectCount.groupby(['asin'])['count'].apply(list))
  itemAspect['total'] = itemAspect['count'].apply(lambda x: sum(x))
  # itemAspect = itemAspect.set_index('asin')

  target = test.groupby(['reviewerID', 'asin'])['reviewerID', 'asin'].nunique().drop(columns=['reviewerID', 'asin']).reset_index()
  print('Map item with other reviewers')
  otherReviews = train.groupby(['asin'])['reviewID'].unique().apply(list)
  target['otherReviews'] = target['asin'].map(otherReviews)
  reviewerOfReview = train.groupby(['reviewID'])['reviewerID'].unique().apply(lambda x: x[0])
  print('Map available aspects of items')
  target['aspects'] = target['asin'].map(lambda x: list(chain(*itemAspect[itemAspect['asin'] == x]['aspect'].tolist())))
  print('Map aspect counts of available aspects')
  target['aspectCounts'] = target['asin'].map(lambda x: list(chain(*itemAspect[itemAspect['asin'] == x]['count'].tolist())))

  with open(os.path.join(args.out, SENTENCE_SELECTION_OUTPUT_FILENAME), 'w') as f:
    writer = csv.DictWriter(f, fieldnames=SENTENCE_SELECTION_OUTPUT_HEADER)
    writer.writeheader()
    for user, item, aspects, aspectCounts in tqdm(zip(target['reviewerID'], target['asin'], target['aspects'], target['aspectCounts'])):
      try:
        export_select_sentences(writer, train, test, user, item, index2aspect, aspects, aspectCounts, aspectVectorByUser, reviewerOfReview, args.num_sentences)
      except Exception:
        exc_type, exc_value, exc_traceback = sys.exc_info()
        print("*** print_tb:")
        traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
        print( "*** print_exception:")
        traceback.print_exception(exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)
  print('Done')

if __name__ == '__main__':
  main(parse_arguments())
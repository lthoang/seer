from util import *
from defs import *
from bleu import compute_bleu
from rouge import rouge
from efm import EFMEvaluator
from mter import MTEREvaluator
from metrics import pairs_coherence
from random_seed import set_random_seed
from uflp_ext import Company, Customer, Facility, FacilityTypeDemand, solve_uflp_ext
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from itertools import chain, combinations, permutations
from tqdm import tqdm
from summa import summarizer
import os
import csv
import sys
import time
import argparse
import traceback
import pandas as pd
import numpy as np
import multiprocessing as mp

SENTENCE_SELECTION_OUTPUT_HEADER = [
  'user',
  'item',
  'gt sentences',
  'gt coherence cosine',
  'gt coherence jaccard',
  'gt aspects',
  'demand',
  'selected',
  'coherence cosine',
  'coherence jaccard',
  'aspects',
  'aspect coverage',
  'bleu',
  'geo_mean',
  'n-gram precisions',
  'bleu_full',
  "rouge_1/f_score",
  "rouge_1/r_score",
  "rouge_1/p_score",
  "rouge_2/f_score",
  "rouge_2/r_score",
  "rouge_2/p_score",
  "rouge_l/f_score",
  "rouge_l/r_score",
  "rouge_l/p_score",
  'pos_aspects',
  'pos_opinions',
  'source',
  'n_reviews',
  'n_sentences',
  'n_aspects',
  'selected companies',
  'selected facilities',
  'n_companies',
  'n_facilities',
  'opening costs',
  'serving costs',
  'preprocess time',
  'solving time',
  'total time',
  'objective value',
  'objective bound',
  'objective gap'
  ]

DUMMY_ASPECT = '<DUM>'

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data/', help='Input directory')
  parser.add_argument('-t', '--target', type=str, default=None, help='Custom target file')
  parser.add_argument('-c', '--candidates', type=str, default=None, help='Custom file contains review IDs for sentence selection')
  parser.add_argument('-o', '--out', type=str, default='dist', help='Ouput directory')
  parser.add_argument('-s', '--strategy', default='mip', choices=['greedy', 'greedy-local', 'mip', 'mip-efm', 'mip-mter', 'mip-no-aspect', 'random', 'random-no-aspect', 'textrank', 'review-selection-user-aspect', 'review-selection-tf-idf', 'review-selection-comprehensive'])
  parser.add_argument('-a', '--alpha', type=float, default=0.5, help='Trace off factor between open review cost and representative sentence cost')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  parser.add_argument('-mter', '--mter_dir', type=str, default='data/mter_result')
  parser.add_argument('-rs', '--random_seed', type=int, default=None, help='Random seed value')
  return parser.parse_args()

def randomSelectSentences(companies, facilities, aspect2demand):
  demands = aspect2demand.copy()
  choices = [i for i in range(len(facilities))]
  selectedFacilities = []
  selectedCompanies = []
  total_demand = sum(demands.values())
  company2id = {companies[i].name:i for i in range(len(companies))}
  while len(choices) > 0:
    if total_demand == len(selectedFacilities):
      break
    choice = choices.pop(np.random.randint(len(choices)))
    selectedFacility = facilities[choice]
    if demands[selectedFacility.type] > 0:
      selectedFacilities.append(choice)
      demands[selectedFacility.type] -= 1
      selectedCompany = company2id[selectedFacility.company]
      if selectedCompany not in selectedCompanies:
        selectedCompanies.append(selectedCompany)

  return selectedFacilities, selectedCompanies

def greedySelectSentences(companies, facilities, customers, costs, aspect2demand, strategy='greedy', alpha=0.5):
  assert alpha >= 0 and alpha <= 1 # ensure trace-off factor is between 0 and 1
  selectedFacilities = []
  selectedCompanies = []
  n_company = len(companies)
  n_facility = len(facilities)
  n_customer = len(customers)
  n_type = len(aspect2demand)
  company2index = {companies[i].name: i for i in range(n_company)}
  facility2index = {facilities[i].name: i for i in range(n_facility)}
  aspect2index = {a: i for i, a in enumerate(aspect2demand)}

  companyCosts = np.array([alpha * companies[i].cost for i in range(n_company)])
  costs = (1 - alpha) * costs

  d = np.zeros(n_type).astype(int)
  for aspect, demand in aspect2demand.items():
    d[aspect2index[aspect]] = demand

  companyFacilities = np.zeros((n_company, n_facility)).astype(int)
  typeFacilities = np.zeros((n_type, n_facility)).astype(int)
  facilityCustomers = np.zeros((n_facility, n_customer)).astype(int)
  for i in range(n_facility):
    companyFacilities[company2index[facilities[i].company], i] = 1
    typeFacilities[aspect2index[facilities[i].type], i] = 1
    for j in range(n_customer):
      if facilities[i].type == customers[j].type:
        facilityCustomers[i,j] = 1

  uncoveredCustomers = np.array(range(n_customer))
  allCustomers = np.array(range(n_customer))

  getFacilitiesByType = lambda t: np.where(typeFacilities[t]==1)[0]
  getCustomersByType = lambda t: getFacilitiesByType(t)
  getFacilitiesByCompany = lambda t: np.where(companyFacilities[t]==1)[0]
  getCompanyByFacility = lambda t: np.where(companyFacilities[:,t]==1)[0]
  getAllFacilitiesServingCosts = lambda avaiFacilities, customer: costs.take(avaiFacilities, axis=0).take([customer], axis=1)
  getMinServingCost = lambda avaiFacilities, customer: min(getAllFacilitiesServingCosts(avaiFacilities, customer))

  genCombinations = lambda lst, r: [list(combination) for combination in combinations(lst, r)]
  getSameTypeFacilities = lambda customer: np.where(facilityCustomers[:, customer]==1)[0]
  getSameTypeCustomers = lambda facility: getSameTypeFacilities(Facility)
  # greedy set covering approximation
  while len(uncoveredCustomers) > 0:
    selectedSet = None
    minAvgCost = 10e8
    for i in range(n_company):
      if i in selectedCompanies:
        continue
      # choices = [[]]
      # enumerateCustomers = np.array([]).astype(int)
      facilitiesByCompany = getFacilitiesByCompany(i)
      bestFacilities = []
      bestCustomersCoverage = []
      totalCoverage = 0
      totalCost = 0
      for j in range(n_type):
        if d[j] == 0:
          continue
        fixedCustomers = []
        availableFacilities = np.intersect1d(facilitiesByCompany, np.intersect1d(getFacilitiesByType(j), uncoveredCustomers))
        availableCustomers = np.intersect1d(getCustomersByType(j), uncoveredCustomers)

        if len(availableCustomers) == 0 or len(availableFacilities) == 0:
          continue

        if d[j] <= len(availableFacilities):
          fixedCustomers = availableCustomers
          r = d[j]
        else:
          r = len(availableFacilities)

        enumerateCustomers = np.setdiff1d(availableCustomers, fixedCustomers)
        minAvgServingCost = 10e8
        bestChoice = None
        for choice in genCombinations(availableFacilities, r):
          if len(choice) == 0:
            continue
          coveredCustomers = fixedCustomers
          costForFixedCustomers = sum([getMinServingCost(choice, k) for k in coveredCustomers])
          nCustomerCoverage = len(coveredCustomers)
          if nCustomerCoverage > 0:
            avgCost = (companyCosts[i] + costForFixedCustomers) / nCustomerCoverage
            if avgCost < minAvgServingCost:
              minAvgServingCost = avgCost
              bestChoice = (choice, coveredCustomers.tolist(), costForFixedCustomers)

          avgCosts = []
          for k in enumerateCustomers:
            avgCost = sum((costForFixedCustomers + getMinServingCost(choice, k)) / (nCustomerCoverage + 1))
            avgCosts.append(avgCost)

          currentServingCost = costForFixedCustomers
          for k in np.argsort(avgCosts).tolist():
            nextCustomer = enumerateCustomers[k]
            coveredCustomers = np.union1d(coveredCustomers, [nextCustomer])
            currentServingCost += min(costs.take(choice, axis=0).take([nextCustomer], axis=1))
            nCustomerCoverage += 1
            avgCost = (companyCosts[i] + currentServingCost) / nCustomerCoverage
            if avgCost < minAvgServingCost:
              minAvgServingCost = avgCost
              bestChoice = (choice, coveredCustomers.tolist(), currentServingCost)

        bestFacilities += bestChoice[0]
        totalCoverage += len(bestChoice[1])
        bestCustomersCoverage += bestChoice[1]
        totalCost += sum(bestChoice[2])

      totalCost += companyCosts[i]
      avgCost =  totalCost / totalCoverage
      if avgCost < minAvgCost:
        minAvgCost = avgCost
        selectedSet = (i, bestFacilities, bestCustomersCoverage, totalCost)

    selectedCompanies.append(selectedSet[0])
    selectedFacilities += selectedSet[1]
    uncoveredCustomers = np.setdiff1d(uncoveredCustomers, selectedSet[2])
    d = d - np.sum(typeFacilities.take(selectedSet[1], axis=1), axis=1)

  assert np.where(d>=0)[0].size == d.size

  if 'local' in strategy and sum(d) > 0:
    while sum(d) > 0:
      for i in range(n_type):
        while d[i] > 0:
          availableFacilities = np.setdiff1d(getFacilitiesByType(i), selectedFacilities)
          bestDeltaCost = 10e8
          promotedCustomer = None
          promotedOwner = None
          for facility in availableFacilities:
            deltaCost = - getMinServingCost(np.intersect1d(getSameTypeFacilities(facility), selectedFacilities), facility)
            facilityOwner = getCompanyByFacility(facility)
            deltaCost += companyCosts[facilityOwner] if facilityOwner not in selectedCompanies else 0
            sameTypeCustomers = getSameTypeCustomers(facility)
            for customer in sameTypeCustomers:
              previousMinServingCost = getMinServingCost(np.intersect1d(getSameTypeFacilities(customer), selectedFacilities), customer)
              currentMinServingCost = getMinServingCost(np.intersect1d(getSameTypeFacilities(customer), selectedFacilities + [facility]), customer)
              if currentMinServingCost < previousMinServingCost:
                deltaCost += (previousMinServingCost - currentMinServingCost)
            if deltaCost < bestDeltaCost:
              bestDeltaCost = deltaCost
              promotedCustomer = facility
              promotedOwner = facilityOwner
          selectedFacilities.append(promotedCustomer)
          if promotedOwner not in selectedCompanies:
            selectedCompanies.append(promotedOwner)

          d[i] -= 1

  totalCost = sum(companyCosts.take(selectedCompanies))+ sum([min(costs.take(np.intersect1d(getSameTypeFacilities(k), selectedFacilities), axis=0).take([k], axis=1)) for k in allCustomers])
  solution = {'totalCost': totalCost[0]}

  return solution, selectedFacilities, selectedCompanies


def getCompanies(user, item, preferenceParser, reviewerOfReview, facilities):
  '''
  Companies are reviews contain sentences
  '''
  companies = []
  aspectVector = preferenceParser.getAspectVector((user, item)).reshape(1, -1)
  reviews = set()
  for facility in facilities:
    review = facility.company
    if review not in reviews:
      reviews.add(review)
      reviewAspectVector = preferenceParser.getAspectVector((reviewerOfReview[review], item)).reshape(1, -1)
      score = (1 + cosine_similarity(aspectVector, reviewAspectVector).sum()) / 2
      cost = abs(1 - score)
      companies.append(Company(review, cost, None))
  return companies

def getDemands(user, item, availableAspects, gtAspects):
  demands = []
  for aspect in set(gtAspects):
    n_avail = list(availableAspects).count(aspect)
    n_gt = list(gtAspects).count(aspect)
    if n_avail > 0:
      aspectDemand = n_gt if n_gt < n_avail else n_avail
      demands.append(FacilityTypeDemand(aspect, aspectDemand, None))
  return demands

def getCosts(facilities):
  '''
  Number of customers = number of facilities (because facilities and customers are sentences)
  '''
  corpus = [facility.content for facility in facilities]
  vectorizer = TfidfVectorizer()
  X = vectorizer.fit_transform(corpus)
  similarities = (1 + cosine_similarity(X,X)) / 2
  costs = abs(1 - similarities)
  return costs

def getFacilitiesAndCustomers(item, candidates, aspect2demand):
  facilities = []
  customers = []
  checked = set()
  for idx, row in candidates.iterrows():
    if row['aspect'] in aspect2demand:
      if (row['aspect'], row['reviewID'], row['sentence']) in checked:
        continue
      checked.add((row['aspect'], row['reviewID'], row['sentence']))
      record = (row['index'], row['aspect'], row['reviewID'], row['sentence'], (int(row['opinion_pos']), int(row['aspect_pos'])))
      facilities.append(Facility(*record))
      customers.append(Customer(*record))
  return facilities, customers

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  if args.random_seed:
    set_random_seed(args.random_seed)

  train = pd.read_csv(os.path.join(args.indir, TRAIN_FILENAME))
  testPath = args.target if args.target else os.path.join(args.indir, TEST_FILENAME)
  test = pd.read_csv(testPath)

  if 'mter' in args.strategy:
    preferenceParser = MTEREvaluator(args.indir, args.mter_dir)
  else:
    preferenceParser = EFMEvaluator(args.indir, args.efm_dir)

  # aspect2index = preferenceParser.aspect2index

  train = train.reset_index()
  train['reviewID'] = train['reviewerID'].map(str) + '-' + train['asin'].map(str) + '-' + train['unixReviewTime'].map(str)
  train['instance'] = train['reviewID'].map(str) + '-' + train['sentence'].map(str)
  train.drop_duplicates('instance', inplace=True)
  itemAspectCount = train.groupby(['asin','aspect']).size().reset_index(name='count')
  itemAspect = itemAspectCount.groupby(['asin'])['aspect'].apply(list).reset_index()
  itemAspect['count'] = itemAspect['asin'].map(itemAspectCount.groupby(['asin'])['count'].apply(list))
  itemAspect['total'] = itemAspect['count'].apply(lambda x: sum(x))

  target = test.groupby(['reviewerID', 'asin'])['reviewerID', 'asin'].nunique().drop(columns=['reviewerID', 'asin']).reset_index()
  target['reviewID'] = target['reviewerID'].map(str) + '-' + target['asin'].map(str)
  if args.candidates and os.path.exists(args.candidates):
    df = pd.read_csv(args.candidates)
    candidates = df['reviewID'].tolist()
    print(candidates, len(target))
    target = target[target['reviewID'].isin(candidates)]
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
      import gc; gc.collect()
      try:
        startTime = time.time()
        objectiveValue = None
        objectiveBound = None
        objectiveGap = None
        solveTime = None
        gtSentences = ' . '.join(test[(test['reviewerID'] == user) & (test['asin'] == item)]['sentence'].tolist())
        gtAspects = test[(test['reviewerID'] == user) & (test['asin'] == item)]['aspect'].tolist()
        aspect2count = {aspect:count for aspect, count in zip(aspects, aspectCounts)}
        availableAspects = train[(train['asin'] == item)]['aspect'].tolist()
        key = (user, item)
        aspectVector = preferenceParser.getAspectVector(key)
        demands = getDemands(user, item, availableAspects, gtAspects)
        aspect2demand = {facility.type: facility.demand for facility in demands}
        demand = ', '.join(['{}={}'.format(k, v) for k,v in aspect2demand.items()])

        if 'textrank' in args.strategy:
          candidates = train[(train['asin'] == item)]
          sentences = candidates['sentence'].tolist()
          k_sentences = sum(aspect2demand.values())
          total_sentences = len(sentences)
          curTime = time.time()
          preprocessTime = curTime - startTime
          if total_sentences > k_sentences:
            ratio = 1. * k_sentences / total_sentences + 10e-8
            summary = summarizer.summarize(' . '.join(sentences), ratio=ratio)
            sentences = [s.strip() for s in summary.strip().split('.') if len(s) > 0]
          now = time.time()
          solveTime = now - curTime
          selectedSentences = []
          selectedAspects = []
          aspectPositions = []
          opinionPositions = []
          reviewIDs = []
          selectedCompanies = []
          selectedFacilities = []
          checked = set()
          for idx, row in candidates.iterrows():
            checked.add((row['reviewID'], row['sentence']))
            if row['sentence'] in sentences:
              if selectedSentences.count(row['sentence']) >= sentences.count(row['sentence']):
                continue
              selectedSentences.append(row['sentence'])
              selectedAspects.append(row['aspect'])
              if row['reviewID'] not in selectedCompanies:
                selectedCompanies.append(row['reviewID'])
              selectedFacilities.append(row['index'])
              aspectPositions.append(row['aspect_pos'])
              opinionPositions.append(row['opinion_pos'])
              reviewIDs.append(row['reviewID'])
          selectedSentences = ' . '.join(selectedSentences)
        elif 'review-selection' in args.strategy:
          candidates = train[(train['asin'] == item)]
          curTime = time.time()
          preprocessTime = curTime - startTime
          if 'user-aspect' in args.strategy:
            otherReviewers = list(set(candidates['reviewerID'].tolist()))
            userAspectVectors = [preferenceParser.getAspectVector((u, item)) for u in otherReviewers]
            scores = cosine_similarity([aspectVector], userAspectVectors)[0].tolist()
            idx = scores.index(max(scores))
            similarReviewer = otherReviewers[idx]
            selected = candidates[(candidates['reviewerID'] == similarReviewer)]
            now = time.time()
            solveTime = now - curTime
            selectedSentences = ' . '.join(selected['sentence'].tolist())
            selectedAspects = selected['aspect'].tolist()
            aspectPositions = selected['aspect_pos'].tolist()
            opinionPositions = selected['opinion_pos'].tolist()
            selectedFacilities = selected['index'].tolist()
            selectedCompanies = list(set(selected['reviewID'].tolist()))
            reviewIDs = list(set(selected['reviewID'].tolist()))
          elif 'tf-idf' in args.strategy:
            reviewers = [user]
            reviewers += list(set(candidates['reviewerID'].tolist()))
            corpus = [' . '.join(train[(train['reviewerID']==u)]['sentence'].tolist()) for u in reviewers]
            vectorizer = TfidfVectorizer()
            X = vectorizer.fit_transform(corpus)
            scores = cosine_similarity(X,X)[0][1:].tolist()
            idx = scores.index(max(scores))
            similarReviewer = reviewers[1:][idx]
            selected = candidates[(candidates['reviewerID'] == similarReviewer)]
            now = time.time()
            solveTime = now - curTime
            selectedSentences = ' . '.join(selected['sentence'].tolist())
            selectedAspects = selected['aspect'].tolist()
            aspectPositions = selected['aspect_pos'].tolist()
            opinionPositions = selected['opinion_pos'].tolist()
            selectedFacilities = selected['index'].tolist()
            selectedCompanies = list(set(selected['reviewID'].tolist()))
            reviewIDs = list(set(selected['reviewID'].tolist()))
          elif 'comprehensive' in args.strategy:
            temp = candidates.groupby(['reviewID'])['aspect'].apply(list).reset_index()
            temp['coverage'] = temp['aspect'].apply(lambda x: len(lcs(sorted(gtAspects), sorted(x))) / len(gtAspects))
            idx = temp.sort_values(by=['coverage'], ascending=False)['reviewID'].tolist()[0]
            selected = candidates[(candidates['reviewID'] == idx)]
            now = time.time()
            solveTime = now - curTime
            selectedSentences = ' . '.join(selected['sentence'].tolist())
            selectedAspects = selected['aspect'].tolist()
            aspectPositions = selected['aspect_pos'].tolist()
            opinionPositions = selected['opinion_pos'].tolist()
            selectedFacilities = selected['index'].tolist()
            selectedCompanies = list(set(selected['reviewID'].tolist()))
            reviewIDs = list(set(selected['reviewID'].tolist()))
        else:
          candidates = train[(train['asin'] == item) & (train['aspect'].isin(list(aspect2demand.keys())))]
          facilities, customers = getFacilitiesAndCustomers(item, candidates, aspect2demand)
          facilities_bk = facilities.copy()
          companies = getCompanies(user, item, preferenceParser, reviewerOfReview, facilities)
          costs = getCosts(facilities)
          if 'no-aspect' in args.strategy:
            total_sentences = sum(aspect2demand.values())
            demands = [FacilityTypeDemand(DUMMY_ASPECT, total_sentences, None)]
            aspect2demand = {facility.type: facility.demand for facility in demands}
            for i in range(len(facilities)):
              facilities[i] = Facility(facilities[i].name, DUMMY_ASPECT, facilities[i].company, facilities[i].content, facilities[i].extra)
              customers[i] = Customer(customers[i].name, DUMMY_ASPECT, customers[i].company, customers[i].content, customers[i].extra)
          curTime = time.time()
          preprocessTime = curTime - startTime
          if 'mip' in args.strategy:
            solution, selectedFacilities, selectedCompanies = solve_uflp_ext(companies, facilities, customers, demands, costs, args.alpha)
            if solution.get_objective_values() is not None:
              objectiveValue = solution.get_objective_values()[0]
            if solution.get_objective_bounds() is not None:
              objectiveBound = solution.get_objective_bounds()[0]
            if solution.get_objective_gaps() is not None:
              objectiveGap = solution.get_objective_gaps()[0]
            solveTime = solution.get_solve_time()
          if 'greedy' in args.strategy:
            solution, selectedFacilities, selectedCompanies = greedySelectSentences(companies, facilities, customers, costs, aspect2demand, args.strategy, args.alpha)
            objectiveValue = solution['totalCost']
            now = time.time()
            solveTime = now - curTime
          elif 'random' in args.strategy:
            selectedFacilities, selectedCompanies = randomSelectSentences(companies, facilities, aspect2demand)
            now = time.time()
            solveTime = now - curTime

          selectedAspects = [facilities_bk[i].type for i in selectedFacilities]
          selectedSentences = ' . '.join([facilities[i].content for i in selectedFacilities])
          aspectPositions = array2string([facilities_bk[i].extra[1] for i in selectedFacilities])
          opinionPositions = array2string([facilities_bk[i].extra[0] for i in selectedFacilities])
          reviewIDs = array2string([companies[i].name for i in range(len(companies)) if i in selectedCompanies])
          demand = ', '.join(['{}={}'.format(facility.type, facility.demand) for facility in demands])

        aspectCoverage = len(lcs(sorted(gtAspects), sorted(selectedAspects))) / len(gtAspects) if len(gtAspects) > 0 else 0.0
        n_reviews = len(set(candidates['reviewID']))
        n_sentences = len(candidates)
        bleu_score = compute_bleu([[gtSentences.split()]], [selectedSentences.split()], max_order=MAX_ORDER_BLEU)
        gtCoherenceJaccard = pairs_coherence(gtSentences.split('.'), sim_type='jaccard')
        selectedCoherenceJaccard = pairs_coherence(selectedSentences.split('.'), sim_type='jaccard')
        gtCoherenceCosine = pairs_coherence(gtSentences.split('.'), sim_type='cosine')
        selectedCoherenceCosine = pairs_coherence(selectedSentences.split('.'), sim_type='cosine')
        now = time.time()
        totalTime = now - startTime
        result = {
          'user': user,
          'item': item,
          'gt sentences': gtSentences,
          'gt coherence jaccard': gtCoherenceJaccard,
          'gt coherence cosine': gtCoherenceCosine,
          'gt aspects': array2string(gtAspects),
          'demand': demand,
          'selected': selectedSentences,
          'coherence jaccard': selectedCoherenceJaccard,
          'coherence cosine': selectedCoherenceCosine,
          'aspects': array2string(selectedAspects),
          'aspect coverage': aspectCoverage,
          'bleu': bleu_score[0],
          'geo_mean': bleu_score[2],
          'n-gram precisions': array2string(bleu_score[1]),
          'bleu_full': bleu_score,
          'pos_aspects': aspectPositions,
          'pos_opinions': opinionPositions,
          'source': reviewIDs,
          'n_reviews': n_reviews,
          'n_sentences': n_sentences,
          'n_aspects': len(aspect2count),
          'selected companies': array2string(selectedCompanies),
          'selected facilities': array2string(selectedFacilities),
          'n_companies': len(selectedCompanies),
          'n_facilities': len(selectedFacilities),
          'preprocess time': preprocessTime,
          'solving time': solveTime,
          'total time': totalTime,
          'objective value': objectiveValue,
          'objective bound': objectiveBound,
          'objective gap': objectiveGap
          }
        result.update(rouge(gtSentences, selectedSentences))

        writer.writerow(result)
        print('Done export for user %s item %s' % (user, item), 'result', result)
      except Exception:
        exc_type, exc_value, exc_traceback = sys.exc_info()
        print("*** print_tb:")
        traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
        print( "*** print_exception:")
        traceback.print_exception(exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)
  print('Done')

if __name__ == '__main__':
  main(parse_arguments())
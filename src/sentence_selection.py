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
from collections import Counter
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
  'reviewID',
  'gt sentences',
  'selected sentences',
  'gt aspects',
  'aspects',
  'demand',
  'coverage',
  'gt coherence jaccard',
  'coherence jaccard',
  'gt coherence cosine',
  'coherence cosine',
  'bleu',
  'bleu_full',
  'aspect positions',
  'opinion positions',
  'selected reviews',
  'n_review',
  'n_sentence',
  'n_selected_reviews',
  'n_selected_sentences',
  'solve time',
  'total time',
  'objective value',
  'objective bound',
  'objective gap',
  'rouge_1/f_score',
  'rouge_1/r_score',
  'rouge_1/p_score',
  'rouge_2/f_score',
  'rouge_2/r_score',
  'rouge_2/p_score',
  'rouge_l/f_score',
  'rouge_l/r_score',
  'rouge_l/p_score'
  ]

DUMMY_ASPECT = '<DUM>'

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data/', help='Input directory')
  parser.add_argument('-t', '--target', type=str, default=None, help='Custom target file')
  parser.add_argument('-c', '--candidates', type=str, default=None, help='Custom file contains review IDs for sentence selection')
  parser.add_argument('-o', '--out', type=str, default='dist', help='Ouput directory')
  parser.add_argument('-s', '--strategy', default='mip-mter', choices=['greedy-efm', 'greedy-mter', 'greedy-local-efm', 'greedy-local-mter', 'greedy-no-aspect-efm', 'greedy-no-aspect-mter', 'greedy-local-no-aspect-efm', 'greedy-local-no-aspect-mter', 'mip-efm', 'mip-mter', 'mip-efm-test', 'mip-mter-test', 'mip-no-aspect-efm', 'mip-no-aspect-mter', 'random', 'textrank', 'review-selection-aspect-vector-efm', 'review-selection-aspect-vector-mter', 'review-selection-user-tf-idf', 'review-selection-comprehensive'])
  parser.add_argument('-a', '--alpha', type=float, default=0.5, help='Trace off factor between open review cost and representative sentence cost')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  parser.add_argument('-mter', '--mter_dir', type=str, default='data/mter_result')
  parser.add_argument('-rs', '--random_seed', type=int, default=None, help='Random seed value')
  return parser.parse_args()

class SentenceSelector():
  def __init__(self, train, preference=None):
    self.train = train
    self.preference = preference

  def _getCandidatesForDemand(self, user, item, demand, simplify=True):
    # get candidates sentences
    aspects = [aspect for aspect, count in demand.items() if count > 0]
    if simplify:
      candidates = self.train[(self.train['asin'] == item) & (self.train['aspect'].isin(aspects))]
    else:
      candidates = self.train
    simplifiedDemand = {}
    for aspect, count in demand.items():
      if count > 0:
        nAvailAspectSentences = len(candidates[candidates['aspect']==aspect])
        if nAvailAspectSentences >= count:
          simplifiedDemand[aspect] = count
        elif nAvailAspectSentences > 0:
          simplifiedDemand[aspect] = nAvailAspectSentences
    return candidates, simplifiedDemand

  def select(self, user, item, demand):
    return None

class RandomSentenceSelector(SentenceSelector):

  def select(self, user, item, demand):
    candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
    simplifiedDemandBk = simplifiedDemand.copy()
    curTime = time.time()
    selectedSentences = []
    selectedReviews = []
    selectedAspects = []
    opinionPositions = []
    aspectPositions = []
    choices = [i for i in range(len(candidates))]

    while len(choices) > 0:
      totalDemand = sum(simplifiedDemand.values())
      if totalDemand == len(selectedSentences):
        break
      choice = choices.pop(np.random.randint(len(choices)))
      selected = candidates.iloc[choice]
      if simplifiedDemand[selected['aspect']] > 0:
        if selected['reviewID'] not in selectedReviews:
          selectedReviews.append(selected['reviewID'])
        selectedSentences.append(selected['sentence'])
        selectedAspects.append(selected['aspect'])
        opinionPositions.append(int(selected['opinion_pos']))
        aspectPositions.append(int(selected['aspect_pos']))
        simplifiedDemand[selected['aspect']] -= 1

    solveTime = time.time() - curTime
    return {
      'selectedSentences': selectedSentences,
      'selectedReviews': selectedReviews,
      'selectedAspects': selectedAspects,
      'opinionPositions': opinionPositions,
      'aspectPositions': aspectPositions,
      'solveTime': solveTime,
      'objectiveValue': None,
      'objectiveBound': None,
      'objectiveGap': None,
      'demand': simplifiedDemandBk,
      'candidates': candidates
    }

class TextRankSentenceSelector(SentenceSelector):

  def select(self, user, item, demand):
    candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)

    curTime = time.time()
    selectedSentences = []
    selectedReviews = []
    selectedAspects = []
    opinionPositions = []
    aspectPositions = []

    sentence_df = self.train[self.train['asin'] == item]
    sentences = sentence_df['sentence'].tolist()
    totalDemand = sum(simplifiedDemand.values())
    totalSentences = len(sentences)
    ratio = 1. * totalDemand / totalSentences + 10e-8
    summary = summarizer.summarize(' . '.join(sentences), ratio=ratio)
    sentences = [s.strip() for s in summary.strip().split('.') if len(s) > 0]

    for _, row in sentence_df.iterrows():
      if row['sentence'] in sentences:
        if selectedSentences.count(row['sentence']) >= sentences.count(row['sentence']):
          continue
        selectedSentences.append(row['sentence'])
        selectedAspects.append(row['aspect'])
        if row['reviewID'] not in selectedReviews:
          selectedReviews.append(row['reviewID'])
        aspectPositions.append(row['aspect_pos'])
        opinionPositions.append(row['opinion_pos'])
    solveTime = time.time() - curTime

    return {
      'selectedSentences': selectedSentences,
      'selectedReviews': selectedReviews,
      'selectedAspects': selectedAspects,
      'opinionPositions': opinionPositions,
      'aspectPositions': aspectPositions,
      'solveTime': solveTime,
      'objectiveValue': None,
      'objectiveBound': None,
      'objectiveGap': None,
      'demand': simplifiedDemand,
      'candidates': candidates
    }

def getMostRelevantSentences(sentences, aspects, demand):
  demand2count = Counter(demand)
  keepIds = list(range(len(aspects)))
  for i in range(len(sentences)):
    if aspects[i] not in demand2count:
      keepIds.remove(i)
  return keepIds

class SimilarAspectVectorReviewSelector(SentenceSelector):
  def select(self, user, item, demand):
    candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
    curTime = time.time()
    review_df = self.train[self.train['asin'] == item].groupby(['reviewerID', 'asin', 'reviewID'])['reviewerID', 'asin', 'reviewID'].nunique().drop(columns=['reviewerID', 'asin', 'reviewID']).reset_index()
    maxSimilarityScore = -1
    selectedReview = None
    aspectVector = self.preference.getAspectVector((user, item)).reshape(-1,1)
    for _, row in review_df.iterrows():
      reviewAspectVector = self.preference.getAspectVector((row['reviewerID'], item)).reshape(-1,1)
      similarity = cosine_similarity(aspectVector, reviewAspectVector).sum()
      if similarity > maxSimilarityScore:
        selectedReview = (row['reviewerID'], row['asin'], row['reviewID'])

    selectedSentences = []
    selectedAspects = []
    opinionPositions = []
    aspectPositions = []
    for _, row in self.train[self.train['reviewID']==selectedReview[2]].iterrows():
      selectedSentences.append(row['sentence'])
      selectedAspects.append(row['aspect'])
      opinionPositions.append(int(float(row['opinion_pos'])))
      aspectPositions.append(int(float(row['aspect_pos'])))

    keepIds = getMostRelevantSentences(selectedSentences, selectedAspects, simplifiedDemand)
    nSentences = len(selectedSentences)
    keepSentences = [selectedSentences[i] for i in range(nSentences) if i in keepIds]
    keepAspects = [selectedAspects[i] for i in range(nSentences) if i in keepIds]
    keepAspectPositions = [aspectPositions[i] for i in range(nSentences) if i in keepIds]
    keepOpinionPositions = [opinionPositions[i] for i in range(nSentences) if i in keepIds]

    solveTime = time.time() - curTime
    return {
      'selectedSentences': keepSentences,
      'selectedReviews': [selectedReview[2]],
      'selectedAspects': keepAspects,
      'opinionPositions': keepOpinionPositions,
      'aspectPositions': keepAspectPositions,
      'solveTime': solveTime,
      'objectiveValue': None,
      'objectiveBound': None,
      'objectiveGap': None,
      'demand': simplifiedDemand,
      'candidates': candidates
    }

class SimilarUserTfIdfReviewSelector(SentenceSelector):
  def select(self, user, item, demand):
    candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
    curTime = time.time()

    review_df = self.train[self.train['asin'] == item].groupby(['reviewerID', 'asin', 'reviewID'])['reviewerID', 'asin', 'reviewID'].nunique().drop(columns=['reviewerID', 'asin', 'reviewID']).reset_index()
    reviewers = [user]
    reviewers += review_df['reviewerID'].tolist()
    corpus = [' . '.join(self.train[self.train['reviewerID']==u]['sentence'].tolist()) for u in reviewers]
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(X, X)[0][1:].tolist()
    idx = scores.index(max(scores))
    selectedReviewID = review_df.iloc[idx]['reviewID']

    selectedSentences = []
    selectedAspects = []
    opinionPositions = []
    aspectPositions = []
    for _, row in self.train[self.train['reviewID']==selectedReviewID].iterrows():
      selectedSentences.append(row['sentence'])
      selectedAspects.append(row['aspect'])
      opinionPositions.append(int(float(row['opinion_pos'])))
      aspectPositions.append(int(float(row['aspect_pos'])))

    keepIds = getMostRelevantSentences(selectedSentences, selectedAspects, simplifiedDemand)
    nSentences = len(selectedSentences)
    keepSentences = [selectedSentences[i] for i in range(nSentences) if i in keepIds]
    keepAspects = [selectedAspects[i] for i in range(nSentences) if i in keepIds]
    keepAspectPositions = [aspectPositions[i] for i in range(nSentences) if i in keepIds]
    keepOpinionPositions = [opinionPositions[i] for i in range(nSentences) if i in keepIds]

    solveTime = time.time() - curTime
    return {
      'selectedSentences': keepSentences,
      'selectedReviews': [selectedReviewID],
      'selectedAspects': keepAspects,
      'opinionPositions': keepOpinionPositions,
      'aspectPositions': keepAspectPositions,
      'solveTime': solveTime,
      'objectiveValue': None,
      'objectiveBound': None,
      'objectiveGap': None,
      'demand': simplifiedDemand,
      'candidates': candidates
    }

class ComprehensiveReviewSelector(SentenceSelector):
  def select(self, user, item, demand):
    candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
    curTime = time.time()
    temp = self.train[(self.train['asin']==item)].groupby(['reviewID'])['aspect'].apply(list).reset_index()
    gtAspects = sum([[aspect for _ in range(count)] for aspect, count in demand.items()], [])
    temp['coverage'] = temp['aspect'].apply(lambda x: len(lcs(sorted(gtAspects), sorted(x)))/ len(gtAspects))
    selectedReviewID = temp.sort_values(by=['coverage'], ascending=False)['reviewID'].tolist()[0]
    selectedSentences = []
    selectedAspects = []
    opinionPositions = []
    aspectPositions = []
    for _, row in self.train[self.train['reviewID']==selectedReviewID].iterrows():
      selectedSentences.append(row['sentence'])
      selectedAspects.append(row['aspect'])
      opinionPositions.append(int(float(row['opinion_pos'])))
      aspectPositions.append(int(float(row['aspect_pos'])))

    keepIds = getMostRelevantSentences(selectedSentences, selectedAspects, simplifiedDemand)
    nSentences = len(selectedSentences)
    keepSentences = [selectedSentences[i] for i in range(nSentences) if i in keepIds]
    keepAspects = [selectedAspects[i] for i in range(nSentences) if i in keepIds]
    keepAspectPositions = [aspectPositions[i] for i in range(nSentences) if i in keepIds]
    keepOpinionPositions = [opinionPositions[i] for i in range(nSentences) if i in keepIds]

    solveTime = time.time() - curTime
    return {
      'selectedSentences': keepSentences,
      'selectedReviews': [selectedReviewID],
      'selectedAspects': keepAspects,
      'opinionPositions': keepOpinionPositions,
      'aspectPositions': keepAspectPositions,
      'solveTime': solveTime,
      'objectiveValue': None,
      'objectiveBound': None,
      'objectiveGap': None,
      'demand': simplifiedDemand,
      'candidates': candidates
    }

class MIPSentenceSelector(SentenceSelector):
  def __init__(self, train, preference, alpha=0.5):
    SentenceSelector.__init__(self, train, preference)
    assert alpha >= 0 and alpha <= 1
    self.alpha = alpha

  def _preprocessing(self, user, item, candidates, simplifiedDemand):
    facilityDemands = [FacilityTypeDemand(aspect, count, None) for aspect, count in simplifiedDemand.items()]
    # construct facilities & customers
    facilities = []
    customers = []
    reviews = set()
    for _, row in candidates.iterrows():
      record = (row['index'], row['aspect'], row['reviewID'], row['sentence'], (int(row['opinion_pos']), int(row['aspect_pos'])))
      facilities.append(Facility(*record))
      customers.append(Customer(*record))
      reviews.add((row['reviewID'], row['reviewerID'], row['asin']))
    # compute costs base on tf-idf of sentences
    costs = self._getCosts(facilities)
    # get companies
    companies = []
    aspectVector = self.preference.getAspectVector((user, item)).reshape(1,-1)
    for reviewID, user, item in reviews:
      reviewAspectVector = self.preference.getAspectVector((user, item)).reshape(1, -1)
      score = (1 + cosine_similarity(aspectVector, reviewAspectVector).sum()) / 2
      cost = abs(1 - score)
      companies.append(Company(reviewID, cost, None))
    return companies, facilities, customers, costs, facilityDemands

  def _getCosts(self, facilities):
    '''
    Number of customers = number of facilities (because facilities and customers are sentences)
    '''
    corpus = [facility.content for facility in facilities]
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(corpus)
    similarities = (1 + cosine_similarity(X,X)) / 2
    costs = abs(1 - similarities)
    return costs

  def select(self, user, item, demand):
    candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
    companies, facilities, customers, costs, facilityDemands = self._preprocessing(user, item, candidates, simplifiedDemand)
    solution, selectedFacilities, selectedCompanies = solve_uflp_ext(companies, facilities, customers, facilityDemands, costs, self.alpha)
    objectiveValue = solution.get_objective_values()[0] if solution.get_objective_values() is not None else None
    objectiveBound = solution.get_objective_bounds()[0] if solution.get_objective_bounds() is not None else None
    objectiveGap = solution.get_objective_gaps()[0] if solution.get_objective_gaps() is not None else None
    solveTime = solution.get_solve_time()

    selectedAspects = [facilities[i].type for i in selectedFacilities]

    return {
      'selectedSentences': [facilities[i].content for i in selectedFacilities],
      'selectedReviews': [companies[i].name for i in selectedCompanies],
      'selectedAspects': selectedAspects,
      'opinionPositions': [int(facilities[i].extra[0]) for i in selectedFacilities],
      'aspectPositions': [int(facilities[i].extra[1]) for i in selectedFacilities],
      'solveTime': solveTime,
      'objectiveValue': objectiveValue,
      'objectiveBound': objectiveBound,
      'objectiveGap': objectiveGap,
      'demand': simplifiedDemand,
      'candidates': candidates
    }

class MIPNoAspectSentenceSelector(MIPSentenceSelector):
  def select(self, user, item, demand):
    candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
    companies, facilities, customers, costs, _ = self._preprocessing(user, item, candidates, simplifiedDemand)
    singleTypeFacilities = facilities.copy()
    totalDemand = sum(simplifiedDemand.values())
    singleTypeDemand = [FacilityTypeDemand(DUMMY_ASPECT, totalDemand, None)]
    for i in range(len(facilities)):
      singleTypeFacilities[i] = Facility(facilities[i].name, DUMMY_ASPECT, facilities[i].company, facilities[i].content, facilities[i].extra)
      customers[i] = Customer(customers[i].name, DUMMY_ASPECT, customers[i].company, customers[i].content, customers[i].extra)
    solution, selectedFacilities, selectedCompanies = solve_uflp_ext(companies, singleTypeFacilities, customers, singleTypeDemand, costs, self.alpha)
    objectiveValue = solution.get_objective_values()[0] if solution.get_objective_values() is not None else None
    objectiveBound = solution.get_objective_bounds()[0] if solution.get_objective_bounds() is not None else None
    objectiveGap = solution.get_objective_gaps()[0] if solution.get_objective_gaps() is not None else None
    solveTime = solution.get_solve_time()

    selectedAspects = [facilities[i].type for i in selectedFacilities]

    return {
      'selectedSentences': [facilities[i].content for i in selectedFacilities],
      'selectedReviews': [companies[i].name for i in selectedCompanies],
      'selectedAspects': selectedAspects,
      'opinionPositions': [int(facilities[i].extra[0]) for i in selectedFacilities],
      'aspectPositions': [int(facilities[i].extra[1]) for i in selectedFacilities],
      'solveTime': solveTime,
      'objectiveValue': objectiveValue,
      'objectiveBound': objectiveBound,
      'objectiveGap': objectiveGap,
      'demand': simplifiedDemand,
      'candidates': candidates
    }

class GreedySentenceSelector(MIPSentenceSelector):
  def __init__(self, train, preference, alpha, strategy='greedy'):
    MIPSentenceSelector.__init__(self, train, preference, alpha)
    self.strategy = strategy

  def greedySelectFacilities(self, companies, facilities, customers, costs, demand):
    selectedFacilities = []
    selectedCompanies = []
    n_company = len(companies)
    n_facility = len(facilities)
    n_customer = len(customers)
    n_type = len(demand)
    company2index = {companies[i].name: i for i in range(n_company)}
    aspect2index = {a: i for i, a in enumerate(demand)}
    companyCosts = np.array([self.alpha * companies[i].cost for i in range(n_company)])
    costs = (1 - self.alpha) * costs
    d = np.zeros(n_type).astype(int)

    for aspect, count in demand.items():
      d[aspect2index[aspect]] = count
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
    curTime = time.time()
    while len(uncoveredCustomers) > 0:
      selectedSet = None
      minAvgCost = 10e8
      for i in range(n_company):
        if i in selectedCompanies:
          continue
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

    if 'local' in self.strategy and sum(d) > 0:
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
    solveTime = time.time() - curTime
    solution = {'objectiveValue': totalCost[0], 'solveTime': solveTime}

    return solution, selectedFacilities, selectedCompanies

  def select(self, user, item, demand):
    candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
    companies, facilities, customers, costs, _ = self._preprocessing(user, item, candidates, simplifiedDemand)
    print('Done preprocessing for user {} and item {}, n_review={}, n_sentence={}'.format(user, item, len(companies), len(facilities)))
    solution, selectedFacilities, selectedCompanies = self.greedySelectFacilities(companies, facilities, customers, costs, simplifiedDemand)
    print('Done selecting sentences for user {} and item {}'.format(user, item))
    selectedAspects = [facilities[i].type for i in selectedFacilities]

    return {
      'selectedSentences': [facilities[i].content for i in selectedFacilities],
      'selectedReviews': [companies[i].name for i in selectedCompanies],
      'selectedAspects': selectedAspects,
      'opinionPositions': [int(facilities[i].extra[0]) for i in selectedFacilities],
      'aspectPositions': [int(facilities[i].extra[1]) for i in selectedFacilities],
      'solveTime': solution['solveTime'],
      'objectiveValue': solution['objectiveValue'],
      'objectiveBound': None,
      'objectiveGap': None,
      'demand': simplifiedDemand,
      'candidates': candidates
    }

class GreedyNoAspectSentenceSelector(GreedySentenceSelector):
  def select(self, user, item, demand):
    candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
    companies, facilities, customers, costs, _ = self._preprocessing(user, item, candidates, simplifiedDemand)
    singleTypeFacilities = facilities.copy()
    totalDemand = sum(simplifiedDemand.values())
    for i in range(len(facilities)):
      singleTypeFacilities[i] = Facility(facilities[i].name, DUMMY_ASPECT, facilities[i].company, facilities[i].content, facilities[i].extra)
      customers[i] = Customer(customers[i].name, DUMMY_ASPECT, customers[i].company, customers[i].content, customers[i].extra)
    singleTypeDemand = {DUMMY_ASPECT: totalDemand}
    solution, selectedFacilities, selectedCompanies = self.greedySelectFacilities(companies, singleTypeFacilities, customers, costs, singleTypeDemand)
    selectedAspects = [facilities[i].type for i in selectedFacilities]

    return {
      'selectedSentences': [facilities[i].content for i in selectedFacilities],
      'selectedReviews': [companies[i].name for i in selectedCompanies],
      'selectedAspects': selectedAspects,
      'opinionPositions': [int(facilities[i].extra[0]) for i in selectedFacilities],
      'aspectPositions': [int(facilities[i].extra[1]) for i in selectedFacilities],
      'solveTime': solution['solveTime'],
      'objectiveValue': solution['objectiveValue'],
      'objectiveBound': None,
      'objectiveGap': None,
      'demand': simplifiedDemand,
      'candidates': candidates
    }

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  if args.random_seed:
    set_random_seed(args.random_seed)

  if 'mter' in args.strategy:
    preference = MTEREvaluator(args.indir, args.mter_dir)
  elif 'efm' in args.strategy:
    preference = EFMEvaluator(args.indir, args.efm_dir)

  train = pd.read_csv(os.path.join(args.indir, TRAIN_FILENAME))
  train = train.reset_index()
  train['reviewID'] = train['reviewerID'].map(str) + '-' + train['asin'].map(str) + '-' + train['unixReviewTime'].map(str)
  train['instance'] = train['reviewID'].map(str) + '-' + train['sentence'].map(str)
  train.drop_duplicates('instance', inplace=True)

  if 'test' in args.strategy:
    targetPath = os.path.join(args.indir, TEST_FILENAME)
  else:
    targetPath = args.target if args.target else os.path.join(args.indir, VALIDATION_FILENAME)
  targetdf = pd.read_csv(targetPath)
  targetdf['reviewID'] = targetdf['reviewerID'].map(str) + '-' + targetdf['asin'].map(str)
  targetdf['instance'] = targetdf['reviewID'].map(str) + '-' + targetdf['sentence'].map(str)
  targetdf.drop_duplicates('instance', inplace=True)
  target = targetdf.groupby(['reviewerID', 'asin', 'reviewID'])['reviewerID', 'asin', 'reviewID'].nunique().drop(columns=['reviewerID', 'asin', 'reviewID']).reset_index()

  if args.candidates and os.path.exists(args.candidates):
    df = pd.read_csv(args.candidates)
    candidates = df['reviewID'].tolist()
    print(len(candidates), len(target))
    target = target[target['reviewID'].isin(candidates)]

  target['gt Sentences'] = target['reviewID'].map(targetdf.groupby(['reviewID'])['sentence'].apply(list))
  target['aspects'] = target['reviewID'].map(targetdf.groupby(['reviewID'])['aspect'].apply(list))

  if 'random' in args.strategy:
    selector = RandomSentenceSelector(train)
  if 'textrank' in args.strategy:
    selector = TextRankSentenceSelector(train)
  elif 'review-selection-aspect-vector' in args.strategy:
    selector = SimilarAspectVectorReviewSelector(train, preference)
  elif 'review-selection-user-tf-idf' in args.strategy:
    selector = SimilarUserTfIdfReviewSelector(train)
  elif 'review-selection-comprehensive' in args.strategy:
    selector = ComprehensiveReviewSelector(train)
  elif 'greedy' in args.strategy:
    if 'no-aspect' in args.strategy:
      selector = GreedyNoAspectSentenceSelector(train, preference, args.alpha, args.strategy)
    else:
      selector = GreedySentenceSelector(train, preference, args.alpha, args.strategy)
  elif 'mip-no-aspect' in args.strategy:
    selector = MIPNoAspectSentenceSelector(train, preference, args.alpha)
  elif 'mip' in args.strategy:
    selector = MIPSentenceSelector(train, preference, args.alpha)

  with open(os.path.join(args.out, SENTENCE_SELECTION_OUTPUT_FILENAME), 'w') as f:
    writer = csv.DictWriter(f, fieldnames=SENTENCE_SELECTION_OUTPUT_HEADER)
    writer.writeheader()
    for user, item, reviewID, aspects, gtSentences in tqdm(zip(target['reviewerID'], target['asin'], target['reviewID'], target['aspects'], target['gt Sentences'])):
      try:
        startTime = time.time()
        demand = Counter(aspects)
        result = selector.select(user, item, demand)
        coverage = len(lcs(sorted(aspects), sorted(result['selectedAspects']))) / len(aspects) if len(aspects) > 0 else 0.0
        gtCoherenceJaccard = pairs_coherence(gtSentences, sim_type='jaccard')
        gtCoherenceCosine = pairs_coherence(gtSentences, sim_type='cosine')
        selectedCoherenceJaccard = pairs_coherence(result['selectedSentences'], sim_type='jaccard')
        selectedCoherenceCosine = pairs_coherence(result['selectedSentences'], sim_type='cosine')
 
        gtSentences = ' . '.join(gtSentences)
        selectedSentences = ' . '.join(result['selectedSentences'])
        bleuScore = compute_bleu([[gtSentences.split()]], [selectedSentences.split()], max_order=MAX_ORDER_BLEU)
        candidateSentences = result['candidates']
        nSentences = len(candidateSentences)
        nReviews = len(set(candidateSentences['reviewID']))

        totalTime = time.time() - startTime
        record = {
          'user': user,
          'item': item,
          'reviewID': reviewID,
          'gt sentences': gtSentences,
          'selected sentences': selectedSentences,
          'gt aspects': array2string(aspects),
          'aspects': array2string(result['selectedAspects']),
          'demand': ','.join(['{}={}'.format(aspect, count) for aspect, count in result['demand'].items()]),
          'coverage': coverage,
          'gt coherence jaccard': gtCoherenceJaccard,
          'coherence jaccard': selectedCoherenceJaccard,
          'gt coherence cosine': gtCoherenceCosine,
          'coherence cosine': selectedCoherenceCosine,
          'bleu': bleuScore[0],
          'bleu_full': bleuScore,
          'aspect positions': array2string(result['aspectPositions']),
          'opinion positions': array2string(result['opinionPositions']),
          'selected reviews': result['selectedReviews'],
          'n_review': nReviews,
          'n_sentence': nSentences,
          'n_selected_reviews': len(result['selectedReviews']),
          'n_selected_sentences': len(result['selectedSentences']),
          'solve time': result['solveTime'],
          'total time': totalTime,
          'objective value': result['objectiveValue'],
          'objective bound': result['objectiveBound'],
          'objective gap': result['objectiveGap']
        }

        record.update(rouge(gtSentences, selectedSentences))
        writer.writerow(record)
        print('Done export for user %s item %s' % (user, item), 'result', record)
      except Exception:
        exc_type, exc_value, exc_traceback = sys.exc_info()
        print('*** print_tb:')
        traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
        print( '*** print_exception:')
        traceback.print_exception(exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)

  print('Done')

if __name__ == '__main__':
  main(parse_arguments())
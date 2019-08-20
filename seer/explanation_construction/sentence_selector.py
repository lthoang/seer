from ..utils import *
from ..common.defs import *
from ..base_model.efm import EFMReader
from ..base_model.mter import MTERReader
from ..common.random_seed import set_random_seed
from .uflp_ext import Company, Customer, Facility, FacilityTypeDemand, solve_uflp_ext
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


DUMMY_ASPECT = '<DUM>'


class SentenceSelector():
    def __init__(self, train, preference=None):
        self.train = train
        self.preference = preference

    def _getCandidatesForDemand(self, user, item, demand, simplify=True):
        # get candidates sentences
        aspects = [aspect for aspect, count in demand.items() if count > 0]
        if simplify:
            candidates = self.train[(self.train['asin'] == item) & (
                self.train['aspect'].isin(aspects))]
        else:
            candidates = self.train
        simplifiedDemand = {}
        for aspect, count in demand.items():
            if count > 0:
                nAvailAspectSentences = len(
                    candidates[candidates['aspect'] == aspect])
                if nAvailAspectSentences >= count:
                    simplifiedDemand[aspect] = count
                elif nAvailAspectSentences > 0:
                    simplifiedDemand[aspect] = nAvailAspectSentences
        return candidates, simplifiedDemand

    def select(self, user, item, demand):
        return None


class RandomSentenceSelector(SentenceSelector):

    def select(self, user, item, demand):
        candidates, simplifiedDemand = self._getCandidatesForDemand(
            user, item, demand)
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
                if selected['id'] not in selectedReviews:
                    selectedReviews.append(selected['id'])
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
        candidates, simplifiedDemand = self._getCandidatesForDemand(
            user, item, demand)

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
        sentences = [s.strip()
                     for s in summary.strip().split('.') if len(s) > 0]

        for _, row in sentence_df.iterrows():
            if row['sentence'] in sentences:
                if selectedSentences.count(row['sentence']) >= sentences.count(row['sentence']):
                    continue
                selectedSentences.append(row['sentence'])
                selectedAspects.append(row['aspect'])
                if row['id'] not in selectedReviews:
                    selectedReviews.append(row['id'])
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


class MIPSentenceSelector(SentenceSelector):
    def __init__(self, train, preference, alpha=0.5):
        SentenceSelector.__init__(self, train, preference)
        assert alpha >= 0 and alpha <= 1
        self.alpha = alpha

    def _preprocessing(self, user, item, candidates, simplifiedDemand):
        facilityDemands = [FacilityTypeDemand(
            aspect, count, None) for aspect, count in simplifiedDemand.items()]
        # construct facilities & customers
        facilities = []
        customers = []
        reviews = set()
        for _, row in candidates.iterrows():
            record = (row['index'], row['aspect'], row['id'], row['sentence'], (int(
                row['opinion_pos']), int(row['aspect_pos'])))
            facilities.append(Facility(*record))
            customers.append(Customer(*record))
            reviews.add((row['id'], row['reviewerID'], row['asin']))
        # compute costs base on tf-idf of sentences
        costs = self._getCosts(facilities)
        # get companies
        companies = []
        aspect_vector = self.preference.get_aspect_vector(
            (user, item)).reshape(1, -1)
        for reviewID, user, item in reviews:
            reviewAspectVector = self.preference.get_aspect_vector(
                (user, item)).reshape(1, -1)
            score = (1 + cosine_similarity(aspect_vector,
                                           reviewAspectVector).sum()) / 2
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
        similarities = (1 + cosine_similarity(X, X)) / 2
        costs = abs(1 - similarities)
        return costs

    def select(self, user, item, demand):
        candidates, simplifiedDemand = self._getCandidatesForDemand(
            user, item, demand)
        companies, facilities, customers, costs, facilityDemands = self._preprocessing(
            user, item, candidates, simplifiedDemand)
        solution, selectedFacilities, selectedCompanies = solve_uflp_ext(
            companies, facilities, customers, facilityDemands, costs, self.alpha)
        objectiveValue = solution.get_objective_values(
        )[0] if solution.get_objective_values() is not None else None
        objectiveBound = solution.get_objective_bounds(
        )[0] if solution.get_objective_bounds() is not None else None
        objectiveGap = solution.get_objective_gaps(
        )[0] if solution.get_objective_gaps() is not None else None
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
        candidates, simplifiedDemand = self._getCandidatesForDemand(
            user, item, demand)
        companies, facilities, customers, costs, _ = self._preprocessing(
            user, item, candidates, simplifiedDemand)
        singleTypeFacilities = facilities.copy()
        totalDemand = sum(simplifiedDemand.values())
        singleTypeDemand = [FacilityTypeDemand(
            DUMMY_ASPECT, totalDemand, None)]
        for i in range(len(facilities)):
            singleTypeFacilities[i] = Facility(
                facilities[i].name, DUMMY_ASPECT, facilities[i].company, facilities[i].content, facilities[i].extra)
            customers[i] = Customer(customers[i].name, DUMMY_ASPECT,
                                    customers[i].company, customers[i].content, customers[i].extra)
        solution, selectedFacilities, selectedCompanies = solve_uflp_ext(
            companies, singleTypeFacilities, customers, singleTypeDemand, costs, self.alpha)
        objectiveValue = solution.get_objective_values(
        )[0] if solution.get_objective_values() is not None else None
        objectiveBound = solution.get_objective_bounds(
        )[0] if solution.get_objective_bounds() is not None else None
        objectiveGap = solution.get_objective_gaps(
        )[0] if solution.get_objective_gaps() is not None else None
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
        companyCosts = np.array(
            [self.alpha * companies[i].cost for i in range(n_company)])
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
                    facilityCustomers[i, j] = 1

        uncoveredCustomers = np.array(range(n_customer))

        allCustomers = np.array(range(n_customer))

        def getFacilitiesByType(t): return np.where(typeFacilities[t] == 1)[0]
        def getCustomersByType(t): return getFacilitiesByType(t)
        def getFacilitiesByCompany(t): return np.where(
            companyFacilities[t] == 1)[0]

        def getCompanyByFacility(t): return np.where(
            companyFacilities[:, t] == 1)[0]
        def getAllFacilitiesServingCosts(avaiFacilities, customer): return costs.take(
            avaiFacilities, axis=0).take([customer], axis=1)
        def getMinServingCost(avaiFacilities, customer): return min(
            getAllFacilitiesServingCosts(avaiFacilities, customer))

        def genCombinations(lst, r): return [list(
            combination) for combination in combinations(lst, r)]

        def getSameTypeFacilities(customer): return np.where(
            facilityCustomers[:, customer] == 1)[0]
        def getSameTypeCustomers(
            facility): return getSameTypeFacilities(Facility)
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
                    availableFacilities = np.intersect1d(facilitiesByCompany, np.intersect1d(
                        getFacilitiesByType(j), uncoveredCustomers))
                    availableCustomers = np.intersect1d(
                        getCustomersByType(j), uncoveredCustomers)

                    if len(availableCustomers) == 0 or len(availableFacilities) == 0:
                        continue

                    if d[j] <= len(availableFacilities):
                        fixedCustomers = availableCustomers
                        r = d[j]
                    else:
                        r = len(availableFacilities)

                    enumerateCustomers = np.setdiff1d(
                        availableCustomers, fixedCustomers)
                    minAvgServingCost = 10e8
                    bestChoice = None
                    for choice in genCombinations(availableFacilities, r):
                        if len(choice) == 0:
                            continue
                        coveredCustomers = fixedCustomers
                        costForFixedCustomers = sum(
                            [getMinServingCost(choice, k) for k in coveredCustomers])
                        nCustomerCoverage = len(coveredCustomers)
                        if nCustomerCoverage > 0:
                            avgCost = (
                                companyCosts[i] + costForFixedCustomers) / nCustomerCoverage
                            if avgCost < minAvgServingCost:
                                minAvgServingCost = avgCost
                                bestChoice = (
                                    choice, coveredCustomers.tolist(), costForFixedCustomers)

                        avgCosts = []
                        for k in enumerateCustomers:
                            avgCost = sum(
                                (costForFixedCustomers + getMinServingCost(choice, k)) / (nCustomerCoverage + 1))
                            avgCosts.append(avgCost)

                        currentServingCost = costForFixedCustomers
                        for k in np.argsort(avgCosts).tolist():
                            nextCustomer = enumerateCustomers[k]
                            coveredCustomers = np.union1d(
                                coveredCustomers, [nextCustomer])
                            currentServingCost += min(costs.take(
                                choice, axis=0).take([nextCustomer], axis=1))
                            nCustomerCoverage += 1
                            avgCost = (
                                companyCosts[i] + currentServingCost) / nCustomerCoverage
                            if avgCost < minAvgServingCost:
                                minAvgServingCost = avgCost
                                bestChoice = (
                                    choice, coveredCustomers.tolist(), currentServingCost)

                    bestFacilities += bestChoice[0]
                    totalCoverage += len(bestChoice[1])
                    bestCustomersCoverage += bestChoice[1]
                    totalCost += sum(bestChoice[2])

                totalCost += companyCosts[i]
                avgCost = totalCost / totalCoverage
                if avgCost < minAvgCost:
                    minAvgCost = avgCost
                    selectedSet = (i, bestFacilities,
                                   bestCustomersCoverage, totalCost)

            selectedCompanies.append(selectedSet[0])
            selectedFacilities += selectedSet[1]
            uncoveredCustomers = np.setdiff1d(
                uncoveredCustomers, selectedSet[2])
            d = d - np.sum(typeFacilities.take(selectedSet[1], axis=1), axis=1)

        assert np.where(d >= 0)[0].size == d.size

        if 'local' in self.strategy and sum(d) > 0:
            while sum(d) > 0:
                for i in range(n_type):
                    while d[i] > 0:
                        availableFacilities = np.setdiff1d(
                            getFacilitiesByType(i), selectedFacilities)
                        bestDeltaCost = 10e8
                        promotedCustomer = None
                        promotedOwner = None
                        for facility in availableFacilities:
                            deltaCost = - getMinServingCost(np.intersect1d(
                                getSameTypeFacilities(facility), selectedFacilities), facility)
                            facilityOwner = getCompanyByFacility(facility)
                            deltaCost += companyCosts[facilityOwner] if facilityOwner not in selectedCompanies else 0
                            sameTypeCustomers = getSameTypeCustomers(facility)
                            for customer in sameTypeCustomers:
                                previousMinServingCost = getMinServingCost(np.intersect1d(
                                    getSameTypeFacilities(customer), selectedFacilities), customer)
                                currentMinServingCost = getMinServingCost(np.intersect1d(
                                    getSameTypeFacilities(customer), selectedFacilities + [facility]), customer)
                                if currentMinServingCost < previousMinServingCost:
                                    deltaCost += (previousMinServingCost -
                                                  currentMinServingCost)
                            if deltaCost < bestDeltaCost:
                                bestDeltaCost = deltaCost
                                promotedCustomer = facility
                                promotedOwner = facilityOwner
                        selectedFacilities.append(promotedCustomer)
                        if promotedOwner not in selectedCompanies:
                            selectedCompanies.append(promotedOwner)

                        d[i] -= 1

        totalCost = sum(companyCosts.take(selectedCompanies)) + sum([min(costs.take(np.intersect1d(
            getSameTypeFacilities(k), selectedFacilities), axis=0).take([k], axis=1)) for k in allCustomers])
        solveTime = time.time() - curTime
        solution = {'objectiveValue': totalCost[0], 'solveTime': solveTime}

        return solution, selectedFacilities, selectedCompanies

    def select(self, user, item, demand):
        candidates, simplifiedDemand = self._getCandidatesForDemand(
            user, item, demand)
        companies, facilities, customers, costs, _ = self._preprocessing(
            user, item, candidates, simplifiedDemand)
        print('Done preprocessing for user {} and item {}, n_review={}, n_sentence={}'.format(
            user, item, len(companies), len(facilities)))
        solution, selectedFacilities, selectedCompanies = self.greedySelectFacilities(
            companies, facilities, customers, costs, simplifiedDemand)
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
        candidates, simplifiedDemand = self._getCandidatesForDemand(
            user, item, demand)
        companies, facilities, customers, costs, _ = self._preprocessing(
            user, item, candidates, simplifiedDemand)
        singleTypeFacilities = facilities.copy()
        totalDemand = sum(simplifiedDemand.values())
        for i in range(len(facilities)):
            singleTypeFacilities[i] = Facility(
                facilities[i].name, DUMMY_ASPECT, facilities[i].company, facilities[i].content, facilities[i].extra)
            customers[i] = Customer(customers[i].name, DUMMY_ASPECT,
                                    customers[i].company, customers[i].content, customers[i].extra)
        singleTypeDemand = {DUMMY_ASPECT: totalDemand}
        solution, selectedFacilities, selectedCompanies = self.greedySelectFacilities(
            companies, singleTypeFacilities, customers, costs, singleTypeDemand)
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

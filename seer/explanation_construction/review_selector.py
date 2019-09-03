from .explanation_generator import ExplanationGenerator
from ..utils import *
from ..common.defs import *
from ..base_model.efm import EFMReader
from ..base_model.mter import MTERReader
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from itertools import chain, combinations
from collections import Counter
from tqdm import tqdm
import os
import csv
import sys
import time
import argparse
import pandas as pd
import numpy as np
import multiprocessing as mp


DUMMY_ASPECT = '<DUM>'
EPS = 1e-9


def get_most_relevant_sentences(sentences, aspects, demand):
    total_demand = sum(demand.values())
    aspect2count = Counter(aspects)
    keep_ids = list(range(len(aspects)))
    if len(sentences) > total_demand:
        for i in range(len(sentences)):
            if len(keep_ids) <= total_demand:
                break
            if aspects[i] not in demand or aspect2count[aspects[i]] > demand[aspects[i]]:
                keep_ids.remove(i)
                aspect2count[aspects[i]] -= 1
    return keep_ids


class ReviewSelector(ExplanationGenerator):
    def __init__(self, verbose=False):
        super().__init__(verbose=verbose)


class ComprehensiveReviewSelector(ReviewSelector):
    def generate(self, user, item, demand, candidates):
        result = {'demand': demand, 'candidates': candidates}
        if len(candidates) > 0:
            start_time = time.time()
            temp = candidates.groupby(
                ['id'])['aspect'].apply(list).reset_index()
            gt_aspects = []
            for aspect, count in demand.items():
                gt_aspects.extend([aspect] * count)
            temp['coverage'] = temp['aspect'].apply(lambda x:
                                                    len(lcs(sorted(gt_aspects), sorted(x))) / len(gt_aspects))
            result['selected_reviews'] = temp.sort_values(by=['coverage'],
                                                ascending=False)['id'].tolist()[:1]
            selected_sentences = []
            selected_aspects = []
            for _, row in candidates[candidates['id'].isin(result['selected_reviews'])].iterrows():
                selected_sentences.append(row['sentence'])
                selected_aspects.append(row['aspect'])

            keep_ids = get_most_relevant_sentences(selected_sentences,
                                                selected_aspects, demand)
            n_sentences = len(selected_sentences)
            result['selected_sentences'] = [selected_sentences[i] for i in range(n_sentences) if i in keep_ids]
            result['selected_aspects'] = [selected_aspects[i] for i in range(n_sentences) if i in keep_ids]
            result['solve_time'] = time.time() - start_time
        return result


# class CharacteristicReviewSelector(ReviewSelector):

#     def generate(self, user, item, demand):
#         candidates, simplifiedDemand = self._getCandidatesForDemand(
#             user, item, demand)
#         curTime = time.time()

#         temp = self.train[self.train['asin'] == item]
#         aspectCounts = Counter(temp['aspect'])
#         aspects = list(aspectCounts.keys())
#         positiveAspectCount = Counter(temp[temp['sentiment'] > 0]['aspect'])
#         negativeAspectCount = Counter(temp[temp['sentiment'] < 0]['aspect'])

#         opinion_vector = np.zeros(2 * len(aspects))
#         for i in range(len(aspects)):
#             opinion_vector[2 * i] = positiveAspectCount[aspects[i]
#                                                         ] / aspectCounts[aspects[i]]
#             opinion_vector[2 * i + 1] = negativeAspectCount[aspects[i]
#                                                             ] / aspectCounts[aspects[i]]
#         selectedReviewID = None
#         minDistance = 1e8
#         for reviewID in temp['id'].unique():
#             reviewopinion_vector = np.zeros(2 * len(aspects))
#             review = temp[temp['id'] == reviewID]
#             reviewAspectCount = Counter(review['aspect'])
#             reviewPositiveAspectCount = Counter(
#                 review[review['sentiment'] > 0]['aspect'])
#             reviewNegativeAspectCount = Counter(
#                 review[review['sentiment'] < 0]['aspect'])
#             for aspect, count in reviewPositiveAspectCount.items():
#                 reviewopinion_vector[2 *
#                                      aspects.index(aspect)] = count / reviewAspectCount[aspect]
#             for aspect, count in reviewNegativeAspectCount.items():
#                 reviewopinion_vector[2 * aspects.index(
#                     aspect) + 1] = count / reviewAspectCount[aspect]
#             distance = sum((reviewopinion_vector - opinion_vector) ** 2)
#             if distance < minDistance:
#                 selectedReviewID = reviewID

#         selected_sentences = []
#         selected_aspects = []
#         opinion_positions = []
#         aspect_positions = []

#         for _, row in temp[temp['id'] == selectedReviewID].iterrows():
#             selected_sentences.append(row['sentence'])
#             selected_aspects.append(row['aspect'])
#             opinion_positions.append(int(float(row['opinion_pos'])))
#             aspect_positions.append(int(float(row['aspect_pos'])))

#         keep_ids = get_most_relevant_sentences(
#             selected_sentences, selected_aspects, simplifiedDemand)
#         nSentences = len(selected_sentences)
#         keepSentences = [selected_sentences[i]
#                          for i in range(nSentences) if i in keep_ids]
#         keepAspects = [selected_aspects[i]
#                        for i in range(nSentences) if i in keep_ids]
#         keepAspectPositions = [aspect_positions[i]
#                                for i in range(nSentences) if i in keep_ids]
#         keepOpinionPositions = [opinion_positions[i]
#                                 for i in range(nSentences) if i in keep_ids]
#         solve_time = time.time() - curTime
#         return {
#             'selected_sentences': keepSentences,
#             'selected_reviews': [selectedReviewID],
#             'selected_aspects': keepAspects,
#             'solve_time': solve_time,
#             'demand': simplifiedDemand,
#             'candidates': candidates
#         }


# class ComprehensiveCharacteristicReviewSelector(ReviewSelector):
#     def generate(self, user, item, demand):
#         candidates, simplifiedDemand = self._getCandidatesForDemand(
#             user, item, demand)
#         curTime = time.time()
#         demandAspects = list(demand.keys())
#         temp = self.train[(self.train['asin'] == item) & (
#             self.train['aspect'].isin(demandAspects))]
#         aspectCounts = Counter(temp['aspect'])
#         aspects = list(aspectCounts.keys())
#         positiveAspectCount = Counter(temp[temp['sentiment'] > 0]['aspect'])
#         negativeAspectCount = Counter(temp[temp['sentiment'] < 0]['aspect'])

#         opinion_vector = np.zeros(2 * len(aspects))
#         for i in range(len(aspects)):
#             opinion_vector[2 * i] = positiveAspectCount[aspects[i]
#                                                         ] / aspectCounts[aspects[i]]
#             opinion_vector[2 * i + 1] = negativeAspectCount[aspects[i]
#                                                             ] / aspectCounts[aspects[i]]
#         selectedReviewID = None
#         minDistance = 1e8
#         for reviewID in temp['id'].unique():
#             reviewopinion_vector = np.zeros(2 * len(aspects))
#             review = temp[temp['id'] == reviewID]
#             reviewAspectCount = Counter(review['aspect'])
#             reviewPositiveAspectCount = Counter(
#                 review[review['sentiment'] > 0]['aspect'])
#             reviewNegativeAspectCount = Counter(
#                 review[review['sentiment'] < 0]['aspect'])
#             for aspect, count in reviewPositiveAspectCount.items():
#                 reviewopinion_vector[2 *
#                                      aspects.index(aspect)] = count / reviewAspectCount[aspect]
#             for aspect, count in reviewNegativeAspectCount.items():
#                 reviewopinion_vector[2 * aspects.index(
#                     aspect) + 1] = count / reviewAspectCount[aspect]
#             distance = sum((reviewopinion_vector - opinion_vector) ** 2)
#             if distance < minDistance:
#                 selectedReviewID = reviewID

#         selected_sentences = []
#         selected_aspects = []
#         opinion_positions = []
#         aspect_positions = []

#         for _, row in self.train[self.train['id'] == selectedReviewID].iterrows():
#             selected_sentences.append(row['sentence'])
#             selected_aspects.append(row['aspect'])
#             opinion_positions.append(int(float(row['opinion_pos'])))
#             aspect_positions.append(int(float(row['aspect_pos'])))

#         keep_ids = get_most_relevant_sentences(
#             selected_sentences, selected_aspects, simplifiedDemand)
#         nSentences = len(selected_sentences)
#         keepSentences = [selected_sentences[i]
#                          for i in range(nSentences) if i in keep_ids]
#         keepAspects = [selected_aspects[i]
#                        for i in range(nSentences) if i in keep_ids]
#         keepAspectPositions = [aspect_positions[i]
#                                for i in range(nSentences) if i in keep_ids]
#         keepOpinionPositions = [opinion_positions[i]
#                                 for i in range(nSentences) if i in keep_ids]
#         solve_time = time.time() - curTime
#         return {
#             'selected_sentences': keepSentences,
#             'selected_reviews': [selectedReviewID],
#             'selected_aspects': keepAspects,
#             'opinion_positions': keepOpinionPositions,
#             'aspect_positions': keepAspectPositions,
#             'solve_time': solve_time,
#             'objective_value': None,
#             'objective_bound': None,
#             'objective_gap': None,
#             'demand': simplifiedDemand,
#             'candidates': candidates
#         }

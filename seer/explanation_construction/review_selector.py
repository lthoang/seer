from .explanation_generator import ExplanationGenerator
from ..utils import *
from ..common.defs import *
from ..base_model.efm import EFMReader
from ..base_model.mter import MTERReader
from .evaluate import coverage_ratio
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
from collections import namedtuple


DUMMY_ASPECT = '<DUM>'
EPS = 1e-9
Sentence = namedtuple('sentence', ('name', 'aspect', 'text'))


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
            gt_aspects = [aspect
                          for aspect, count in demand.items()
                          for _ in range(count)]
            temp['coverage'] = temp['aspect'].apply(
                lambda x: coverage_ratio(x, gt_aspects))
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


class CharacteristicReviewSelector(ReviewSelector):

    def _get_opinion_vector(self, aspects, positive_aspects, negative_aspects):
        positive_aspect_count = Counter(positive_aspects)
        negative_aspect_count = Counter(negative_aspects)
        aspect_count = positive_aspect_count + negative_aspect_count
        opinion_vector = np.zeros(2 * len(aspects))
        for aspect, count in positive_aspect_count.items():
            idx = aspects.index(aspect)
            opinion_vector[2 * idx] = count / aspect_count[aspect]
        for aspect, count in negative_aspect_count.items():
            idx = aspects.index(aspect)
            opinion_vector[2 * idx + 1] = count / aspect_count[aspect]
        return opinion_vector

    def generate(self, user, item, demand, candidates):
        result = {'demand': demand, 'candidates': candidates}
        if len(candidates) > 0:
            start_time = time.time()
            aspects = candidates['aspect'].unique().tolist()
            positive_aspects = candidates[candidates['sentiment'] > 0]['aspect']
            negative_aspects = candidates[candidates['sentiment'] < 0]['aspect']
            
            opinion_vector = self._get_opinion_vector(aspects, positive_aspects, negative_aspects)

            selectedReviewID = None
            minDistance = 1e9
            for reviewID in candidates['id'].unique():
                review = candidates[candidates['id'] == reviewID]
                review_positive_aspects = review[review['sentiment'] > 0]['aspect']
                review_negative_aspects = review[review['sentiment'] < 0]['aspect']
                review_opinion_vector = self._get_opinion_vector(
                    aspects, review_negative_aspects, review_negative_aspects)
                distance = sum((review_opinion_vector - opinion_vector) ** 2)
                if distance < minDistance:
                    selectedReviewID = reviewID

            selected_sentences = []
            selected_aspects = []

            for _, row in candidates[candidates['id'] == selectedReviewID].iterrows():
                selected_sentences.append(row['sentence'])
                selected_aspects.append(row['aspect'])

            keep_ids = get_most_relevant_sentences(selected_sentences,
                                                   selected_aspects, demand)
            n_sentences = len(selected_sentences)
            result['selected_sentences'] = [selected_sentences[i] for i in range(n_sentences) if i in keep_ids]
            result['selected_aspects'] = [selected_aspects[i] for i in range(n_sentences) if i in keep_ids]
            result['solve_time'] = time.time() - start_time
        return result


class RepresentativeReviewSelector(ReviewSelector):
    def __init__(self, preference, sentence_pair_model, verbose=False):
        super().__init__(verbose)
        self.preference = preference
        self.sentence_pair_model = sentence_pair_model

    def _compute_cost(self, sentences):
        aspects = [sentence.aspect for sentence in sentences]
        sentence_ids_by_aspect = {}
        corpus = []
        for idx, sentence in enumerate(sentences):
            ids = sentence_ids_by_aspect.setdefault(sentence.aspect, [])
            ids.append(idx)
            corpus.append(sentence.text)
        pairs = [(i, j)
                 for ids in sentence_ids_by_aspect.values()
                 for i in ids
                 for j in ids
                 if i != j]
        return self.sentence_pair_model.compute_cost(corpus, pairs)

    def generate(self, user, item, demand, candidates):
        result = {'demand': demand, 'candidates': candidates}
        if len(candidates) > 0:
            start_time = time.time()
            # select review here
            sentences = []
            for idx, row in candidates.iterrows():
                sentences.append(Sentence(idx, row['aspect'], row['sentence']))
            costs = self._compute_cost(sentences)

            import pdb; pdb.set_trace()

            keep_ids = get_most_relevant_sentences(selected_sentences,
                                                selected_aspects, demand)
            n_sentences = len(selected_sentences)
            result['selected_sentences'] = [selected_sentences[i] for i in range(n_sentences) if i in keep_ids]
            result['selected_aspects'] = [selected_aspects[i] for i in range(n_sentences) if i in keep_ids]
            result['solve_time'] = time.time() - start_time
        return result

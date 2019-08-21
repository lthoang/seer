from .defs import *
from .util import *
from .metrics.bleu import compute_bleu
from .metrics.metrics import pairs_coherence
from .metrics.rouge import rouge
from tqdm import tqdm
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from .sentence_selection import SentenceSelector
import os
import sys
import time
import traceback
import csv
import argparse
import pandas as pd
import numpy as np

EXPLANATION_OUTPUT_HEADER = [
    'user',
    'item',
    'id',
    'gt sentences',
    'selected sentences',
    'explanation',
    'gt aspects',
    'aspects',
    'demand',
    'coverage',
    'gt coherence jaccard',
    'coherence jaccard',
    'gt coherence cosine',
    'coherence cosine',
    'bleu',
    'bleu_1',
    'bleu_2',
    'bleu_3',
    'bleu_4',
    'bleu_full',
    'aspect positions',
    'opinion positions',
    'selected reviews',
    'n_review',
    'n_sentence',
    'n_gt_sentences',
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

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', type=str, default='data/', help='Input directory')
    parser.add_argument('-t', '--target', type=str, default=None, help='Custom target file')
    parser.add_argument('-c', '--candidates', type=str, default=None, help='Custom file contains review IDs for sentence selection')
    parser.add_argument('-o', '--out', type=str, default='dist', help='Ouput directory')
    parser.add_argument('-s', '--strategy', default='comprehensive', choices=['comprehensive', 'characteristic', 'comprehensive-characteristic'])
    return parser.parse_args()

def getMostRelevantSentences(sentences, aspects, demand):
    demand2count = Counter(demand)
    totalDemand = sum(demand2count.values())
    aspect2count = Counter(aspects)
    keepIds = list(range(len(aspects)))
    if len(sentences) > totalDemand:
        for i in range(len(sentences)):
            if len(keepIds) <= totalDemand:
                break
            if aspects[i] not in demand2count or aspect2count[aspects[i]] > demand2count[aspects[i]]:
                keepIds.remove(i)
                aspect2count[aspects[i]] -= 1
    return keepIds

class ComprehensiveReviewSelector(SentenceSelector):
    def select(self, user, item, demand):
        candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
        curTime = time.time()
        temp = self.train[(self.train['asin']==item)].groupby(['id'])['aspect'].apply(list).reset_index()
        gtAspects = sum([[aspect for _ in range(count)] for aspect, count in demand.items()], [])
        temp['coverage'] = temp['aspect'].apply(lambda x: len(lcs(sorted(gtAspects), sorted(x)))/ len(gtAspects))
        selectedReviewID = temp.sort_values(by=['coverage'], ascending=False)['id'].tolist()[0]
        selected_sentences = []
        selected_aspects = []
        opinion_positions = []
        aspect_positions = []
        for _, row in self.train[self.train['id']==selectedReviewID].iterrows():
            selected_sentences.append(row['sentence'])
            selected_aspects.append(row['aspect'])
            opinion_positions.append(int(float(row['opinion_pos'])))
            aspect_positions.append(int(float(row['aspect_pos'])))

        keepIds = getMostRelevantSentences(selected_sentences, selected_aspects, simplifiedDemand)
        nSentences = len(selected_sentences)
        keepSentences = [selected_sentences[i] for i in range(nSentences) if i in keepIds]
        keepAspects = [selected_aspects[i] for i in range(nSentences) if i in keepIds]
        keepAspectPositions = [aspect_positions[i] for i in range(nSentences) if i in keepIds]
        keepOpinionPositions = [opinion_positions[i] for i in range(nSentences) if i in keepIds]

        solve_time = time.time() - curTime
        return {
            'selected_sentences': keepSentences,
            'selected_reviews': [selectedReviewID],
            'selected_aspects': keepAspects,
            'opinion_positions': keepOpinionPositions,
            'aspect_positions': keepAspectPositions,
            'solve_time': solve_time,
            'objective_value': None,
            'objective_bound': None,
            'objective_gap': None,
            'demand': simplifiedDemand,
            'candidates': candidates
        }

class CharacteristicReviewSelector(SentenceSelector):

        def select(self, user, item, demand):
                candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
                curTime = time.time()

                temp = self.train[self.train['asin']==item]
                aspectCounts = Counter(temp['aspect'])
                aspects = list(aspectCounts.keys())
                positiveAspectCount = Counter(temp[temp['sentiment'] > 0]['aspect'])
                negativeAspectCount = Counter(temp[temp['sentiment'] < 0]['aspect'])

                opinion_vector = np.zeros(2 * len(aspects))
                for i in range(len(aspects)):
                        opinion_vector[2 * i] = positiveAspectCount[aspects[i]] / aspectCounts[aspects[i]]
                        opinion_vector[2 * i + 1] = negativeAspectCount[aspects[i]] / aspectCounts[aspects[i]]
                selectedReviewID = None
                minDistance = 1e8
                for reviewID in temp['id'].unique():
                        reviewopinion_vector = np.zeros(2 * len(aspects))
                        review = temp[temp['id']==reviewID]
                        reviewAspectCount = Counter(review['aspect'])
                        reviewPositiveAspectCount = Counter(review[review['sentiment'] > 0]['aspect'])
                        reviewNegativeAspectCount = Counter(review[review['sentiment'] < 0]['aspect'])
                        for aspect, count in reviewPositiveAspectCount.items():
                                reviewopinion_vector[2 * aspects.index(aspect)] = count / reviewAspectCount[aspect]
                        for aspect, count in reviewNegativeAspectCount.items():
                                reviewopinion_vector[2 * aspects.index(aspect) + 1] = count / reviewAspectCount[aspect]
                        distance = sum((reviewopinion_vector - opinion_vector) ** 2)
                        if distance < minDistance:
                                selectedReviewID = reviewID

                selected_sentences = []
                selected_aspects = []
                opinion_positions = []
                aspect_positions = []

                for _, row in temp[temp['id']==selectedReviewID].iterrows():
                        selected_sentences.append(row['sentence'])
                        selected_aspects.append(row['aspect'])
                        opinion_positions.append(int(float(row['opinion_pos'])))
                        aspect_positions.append(int(float(row['aspect_pos'])))

                keepIds = getMostRelevantSentences(selected_sentences, selected_aspects, simplifiedDemand)
                nSentences = len(selected_sentences)
                keepSentences = [selected_sentences[i] for i in range(nSentences) if i in keepIds]
                keepAspects = [selected_aspects[i] for i in range(nSentences) if i in keepIds]
                keepAspectPositions = [aspect_positions[i] for i in range(nSentences) if i in keepIds]
                keepOpinionPositions = [opinion_positions[i] for i in range(nSentences) if i in keepIds]
                solve_time = time.time() - curTime
                return {
                        'selected_sentences': keepSentences,
                        'selected_reviews': [selectedReviewID],
                        'selected_aspects': keepAspects,
                        'opinion_positions': keepOpinionPositions,
                        'aspect_positions': keepAspectPositions,
                        'solve_time': solve_time,
                        'objective_value': None,
                        'objective_bound': None,
                        'objective_gap': None,
                        'demand': simplifiedDemand,
                        'candidates': candidates
                }

class ComprehensiveCharacteristicReviewSelector(SentenceSelector):
        def select(self, user, item, demand):
                candidates, simplifiedDemand = self._getCandidatesForDemand(user, item, demand)
                curTime = time.time()
                demandAspects = list(demand.keys())
                temp = self.train[(self.train['asin']==item) & (self.train['aspect'].isin(demandAspects))]
                aspectCounts = Counter(temp['aspect'])
                aspects = list(aspectCounts.keys())
                positiveAspectCount = Counter(temp[temp['sentiment'] > 0]['aspect'])
                negativeAspectCount = Counter(temp[temp['sentiment'] < 0]['aspect'])

                opinion_vector = np.zeros(2 * len(aspects))
                for i in range(len(aspects)):
                        opinion_vector[2 * i] = positiveAspectCount[aspects[i]] / aspectCounts[aspects[i]]
                        opinion_vector[2 * i + 1] = negativeAspectCount[aspects[i]] / aspectCounts[aspects[i]]
                selectedReviewID = None
                minDistance = 1e8
                for reviewID in temp['id'].unique():
                        reviewopinion_vector = np.zeros(2 * len(aspects))
                        review = temp[temp['id']==reviewID]
                        reviewAspectCount = Counter(review['aspect'])
                        reviewPositiveAspectCount = Counter(review[review['sentiment'] > 0]['aspect'])
                        reviewNegativeAspectCount = Counter(review[review['sentiment'] < 0]['aspect'])
                        for aspect, count in reviewPositiveAspectCount.items():
                                reviewopinion_vector[2 * aspects.index(aspect)] = count / reviewAspectCount[aspect]
                        for aspect, count in reviewNegativeAspectCount.items():
                                reviewopinion_vector[2 * aspects.index(aspect) + 1] = count / reviewAspectCount[aspect]
                        distance = sum((reviewopinion_vector - opinion_vector) ** 2)
                        if distance < minDistance:
                                selectedReviewID = reviewID

                selected_sentences = []
                selected_aspects = []
                opinion_positions = []
                aspect_positions = []

                for _, row in self.train[self.train['id']==selectedReviewID].iterrows():
                        selected_sentences.append(row['sentence'])
                        selected_aspects.append(row['aspect'])
                        opinion_positions.append(int(float(row['opinion_pos'])))
                        aspect_positions.append(int(float(row['aspect_pos'])))

                keepIds = getMostRelevantSentences(selected_sentences, selected_aspects, simplifiedDemand)
                nSentences = len(selected_sentences)
                keepSentences = [selected_sentences[i] for i in range(nSentences) if i in keepIds]
                keepAspects = [selected_aspects[i] for i in range(nSentences) if i in keepIds]
                keepAspectPositions = [aspect_positions[i] for i in range(nSentences) if i in keepIds]
                keepOpinionPositions = [opinion_positions[i] for i in range(nSentences) if i in keepIds]
                solve_time = time.time() - curTime
                return {
                        'selected_sentences': keepSentences,
                        'selected_reviews': [selectedReviewID],
                        'selected_aspects': keepAspects,
                        'opinion_positions': keepOpinionPositions,
                        'aspect_positions': keepAspectPositions,
                        'solve_time': solve_time,
                        'objective_value': None,
                        'objective_bound': None,
                        'objective_gap': None,
                        'demand': simplifiedDemand,
                        'candidates': candidates
                }

def main(args):
        if not os.path.exists(args.out):
                os.makedirs(args.out)

        train = pd.read_csv(os.path.join(args.indir, SPLITTED_TRAIN_FILE)) # this file contains extracted sentiment for each sentence (+1/-1)
        train = train.reset_index()
        train['id'] = train['reviewerID'].map(str) + '-' + train['asin'].map(str) + '-' + train['unixReviewTime'].map(str)
        train['instance'] = train['id'].map(str) + '-' + train['sentence'].map(str)
        train.drop_duplicates('instance', inplace=True)
        targetdf = pd.read_csv(os.path.join(args.indir, TEST_FILENAME))
        targetdf['id'] = targetdf['reviewerID'].map(str) + '-' + targetdf['asin'].map(str)
        targetdf['instance'] = targetdf['id'].map(str) + '-' + targetdf['sentence'].map(str)
        targetdf.drop_duplicates('instance', inplace=True)
        target = targetdf.groupby(['reviewerID', 'asin', 'id'])['reviewerID', 'asin', 'id'].nunique().drop(columns=['reviewerID', 'asin', 'id']).reset_index()

        if args.candidates and os.path.exists(args.candidates):
                df = pd.read_csv(args.candidates)
                candidates = df['id'].tolist()
                print(len(candidates), len(target))
                target = target[target['id'].isin(candidates)]

        target['gt sentences'] = target['id'].map(targetdf.groupby(['id'])['sentence'].apply(list))
        target['aspects'] = target['id'].map(targetdf.groupby(['id'])['aspect'].apply(list))

        if 'comprehensive-characteristic' in args.strategy:
                selector = ComprehensiveCharacteristicReviewSelector(train)
        elif 'characteristic' in args.strategy:
                selector = CharacteristicReviewSelector(train)
        elif 'comprehensive' in args.strategy:
                selector = ComprehensiveReviewSelector(train)

        with open(os.path.join(args.out, EXPLANATION_OUTPUT_FILENAME), 'w') as f:
                writer = csv.DictWriter(f, fieldnames=EXPLANATION_OUTPUT_HEADER)
                writer.writeheader()
                for user, item, reviewID, aspects, gtSentences in tqdm(zip(target['reviewerID'], target['asin'], target['id'], target['aspects'], target['gt sentences'])):
                        try:
                                startTime = time.time()
                                demand = Counter(aspects)
                                result = selector.select(user, item, demand)
                                coverage = len(lcs(sorted(aspects), sorted(result['selected_aspects']))) / len(aspects) if len(aspects) > 0 else 0.0
                                gtCoherenceJaccard = pairs_coherence(gtSentences, sim_type='jaccard')
                                gtCoherenceCosine = pairs_coherence(gtSentences, sim_type='cosine')
                                selectedCoherenceJaccard = pairs_coherence(result['selected_sentences'], sim_type='jaccard')
                                selectedCoherenceCosine = pairs_coherence(result['selected_sentences'], sim_type='cosine')
                
                                gtSentences = ' . '.join(gtSentences)
                                selected_sentences = ' . '.join(result['selected_sentences'])
                                bleuScore = compute_bleu([[gtSentences.split()]], [selected_sentences.split()], 4, True)
                                candidateSentences = result['candidates']
                                nSentences = len(candidateSentences)
                                nReviews = len(set(candidateSentences['id']))

                                totalTime = time.time() - startTime
                                record = {
                                        'user': user,
                                        'item': item,
                                        'id': reviewID,
                                        'gt sentences': gtSentences,
                                        'selected sentences': selected_sentences,
                                        'explanation': selected_sentences,
                                        'gt aspects': array2string(aspects),
                                        'aspects': array2string(result['selected_aspects']),
                                        'demand': ','.join(['{}={}'.format(aspect, count) for aspect, count in result['demand'].items()]),
                                        'coverage': coverage,
                                        'gt coherence jaccard': gtCoherenceJaccard,
                                        'coherence jaccard': selectedCoherenceJaccard,
                                        'gt coherence cosine': gtCoherenceCosine,
                                        'coherence cosine': selectedCoherenceCosine,
                                        'bleu': bleuScore[0],
                                        'bleu_1': bleuScore[1][0],
                                        'bleu_2': bleuScore[1][1],
                                        'bleu_3': bleuScore[1][2],
                                        'bleu_4': bleuScore[1][3],
                                        'bleu_full': bleuScore,
                                        'aspect positions': array2string(result['aspect_positions']),
                                        'opinion positions': array2string(result['opinion_positions']),
                                        'selected reviews': result['selected_reviews'],
                                        'n_review': nReviews,
                                        'n_sentence': nSentences,
                                        'n_selected_reviews': len(result['selected_reviews']),
                                        'n_selected_sentences': len(result['selected_sentences']),
                                        'solve time': result['solve_time'],
                                        'total time': totalTime,
                                        'objective value': result['objective_value'],
                                        'objective bound': result['objective_bound'],
                                        'objective gap': result['objective_gap']
                                }

                                totalTime = time.time() - startTime
                                record.update(rouge([selected_sentences], [gtSentences]))
                                writer.writerow(record)
                        except Exception:
                                exc_type, exc_value, exc_traceback = sys.exc_info()
                                print('*** print_tb:')
                                traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
                                print( '*** print_exception:')
                                traceback.print_exception(exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)




if __name__ == '__main__':
        main(parse_arguments())
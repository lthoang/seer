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

from .sentence_selector import (SentenceSelector, RandomSentenceSelector, TextRankSentenceSelector,
                                MIPSentenceSelector, MIPNoAspectSentenceSelector, GreedySentenceSelector, GreedyNoAspectSentenceSelector)


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', type=str,
                        default='data/', help='Input directory')
    parser.add_argument('-t', '--target', type=str,
                        default=None, help='Custom target file')
    parser.add_argument('-c', '--candidates', type=str, default=None,
                        help='Custom file contains review IDs for sentence selection')
    parser.add_argument('-o', '--out', type=str,
                        default='dist', help='Ouput file path')
    parser.add_argument('-s', '--strategy', default='mip-mter', choices=['greedy-efm', 'greedy-mter',
                                                                         'greedy-local-efm', 'greedy-local-mter',
                                                                         'greedy-no-aspect-efm', 'greedy-no-aspect-mter',
                                                                         'greedy-local-no-aspect-efm', 'greedy-local-no-aspect-mter',
                                                                         'mip-efm', 'mip-mter',
                                                                         'mip-efm-test', 'mip-mter-test',
                                                                         'mip-no-aspect-efm', 'mip-no-aspect-mter',
                                                                         'random', 'textrank'])
    parser.add_argument('-a', '--alpha', type=float, default=0.5,
                        help='Trace off factor between open review cost and representative sentence cost')
    parser.add_argument('-efm', '--efm_dir', type=str,
                        default='data/efm_result')
    parser.add_argument('-mter', '--mter_dir', type=str,
                        default='data/mter_result')
    parser.add_argument('-rs', '--random_seed', type=int,
                        default=None, help='Random seed value')
    return parser.parse_args()


SENTENCE_SELECTION_OUTPUT_HEADER = [
    'reviewerID',
    'asin',
    'id',
    'sentences',
    'aspects',
    'demand',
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
]


def select_sentences(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)
    if args.random_seed:
        set_random_seed(args.random_seed)

    if 'mter' in args.strategy:
        preference = MTERReader(args.indir, args.mter_dir)
    elif 'efm' in args.strategy:
        preference = EFMReader(args.efm_dir)

    train = pd.read_csv(os.path.join(args.indir, TRAIN_FILENAME))
    train = train.reset_index()
    train['id'] = train['reviewerID'].map(str) + '-' + train['asin'].map(str)
    train['instance'] = train['id'].map(str) + '-' + train['sentence'].map(str)
    train.drop_duplicates('instance', inplace=True)

    if 'test' in args.strategy:
        targetPath = os.path.join(args.indir, TEST_FILENAME)
    else:
        targetPath = args.target if args.target else os.path.join(
            args.indir, VALIDATION_FILENAME)
    targetdf = pd.read_csv(targetPath)
    targetdf['id'] = targetdf['reviewerID'].map(
        str) + '-' + targetdf['asin'].map(str)
    targetdf['instance'] = targetdf['id'].map(
        str) + '-' + targetdf['sentence'].map(str)
    targetdf.drop_duplicates('instance', inplace=True)
    target = targetdf.groupby(['reviewerID', 'asin', 'id'])['reviewerID', 'asin', 'id'].nunique(
    ).drop(columns=['reviewerID', 'asin', 'id']).reset_index()

    if args.candidates and os.path.exists(args.candidates):
        df = pd.read_csv(args.candidates)
        candidates = df['id'].tolist()
        target = target[target['id'].isin(candidates)]

    target['gt sentences'] = target['id'].map(
        targetdf.groupby(['id'])['sentence'].apply(list))
    target['aspects'] = target['id'].map(
        targetdf.groupby(['id'])['aspect'].apply(list))

    if 'random' in args.strategy:
        selector = RandomSentenceSelector(train)
    if 'textrank' in args.strategy:
        selector = TextRankSentenceSelector(train)
    elif 'greedy' in args.strategy:
        if 'no-aspect' in args.strategy:
            selector = GreedyNoAspectSentenceSelector(
                train, preference, args.alpha, args.strategy)
        else:
            selector = GreedySentenceSelector(
                train, preference, args.alpha, args.strategy)
    elif 'mip-no-aspect' in args.strategy:
        selector = MIPNoAspectSentenceSelector(train, preference, args.alpha)
    elif 'mip' in args.strategy:
        selector = MIPSentenceSelector(train, preference, args.alpha)

    with open(os.path.join(args.out), 'w') as f:
        writer = csv.DictWriter(f, fieldnames=SENTENCE_SELECTION_OUTPUT_HEADER)
        writer.writeheader()
        for user, item, reviewID, aspects in tqdm(zip(target['reviewerID'], target['asin'], target['id'], target['aspects'])):
            try:
                startTime = time.time()
                demand = Counter(aspects)
                result = selector.select(user, item, demand)
                gtSentences = ' . '.join(gtSentences)
                selectedSentences = ' . '.join(result['selectedSentences'])
                candidateSentences = result['candidates']
                nSentences = len(candidateSentences)
                nReviews = len(set(candidateSentences['id']))

                totalTime = time.time() - startTime
                record = {
                    'reviewerID': user,
                    'asin': item,
                    'id': reviewID,
                    'sentences': selectedSentences,
                    'aspects': array2string(result['selectedAspects']),
                    'demand': ','.join(['{}={}'.format(aspect, count) for aspect, count in result['demand'].items()]),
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

                writer.writerow(record)
                print('Done export for user %s item %s' %
                      (user, item), 'result', record)
            except Exception:
                exc_type, exc_value, exc_traceback = sys.exc_info()
                print('*** print_tb:')
                traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
                print('*** print_exception:')
                traceback.print_exception(
                    exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)

    print('Done')


if __name__ == '__main__':
    select_sentences(parse_arguments())

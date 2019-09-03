from ..utils import *
from ..common.defs import *
from ..base_model.efm import EFMReader
from ..base_model.mter import MTERReader
from ..base_model.sse import load_vocab, sse_reader
from ..opinion_contextualization.opinion_contextualization import OpinionContextualizer, contextualize
from ..common.random_seed import set_random_seed
from .sentence_pair_model import SSESentencePair, TfIdfSentencePair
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
from .sentence_selector import (SentenceSelector, TextRankSentenceSelector,
                                MIPSentenceSelector, MIPNoAspectSentenceSelector, GreedySentenceSelector, GreedyNoAspectSentenceSelector)
from .review_selector import (ComprehensiveReviewSelector)


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input_path', type=str,
                        default='data/train.csv', help='Input corpus path')
    parser.add_argument('-t', '--target', type=str,
                        default=None, help='Custom target file')
    parser.add_argument('-c', '--candidates', type=str, default=None,
                        help='Custom file contains review IDs for sentence selection')
    parser.add_argument('-o', '--out', type=str,
                        default='dist/selected.csv', help='Ouput file path')
    parser.add_argument('-s', '--strategy', choices=['greedy-efm', 'greedy-mter',
                                                     'greedy-efm-sse', 'greedy-mter-sse',
                                                     'greedy-local-efm', 'greedy-local-mter',
                                                     'greedy-no-aspect-efm', 'greedy-no-aspect-mter',
                                                     'greedy-local-no-aspect-efm', 'greedy-local-no-aspect-mter',
                                                     'mip-efm', 'mip-mter',
                                                     'contextualized-mip-efm', 'contextualized-mip-mter',
                                                     'mip-efm-sse', 'mip-mter-sse',
                                                     'contextualized-mip-efm-sse', 'contextualized-mip-mter-sse',
                                                     'mip-no-aspect-efm', 'mip-no-aspect-mter',
                                                     'textrank',
                                                     'review-selection-comprehensive',
                                                     'review-selection-characteristic',
                                                     'review-selection-comprehensive-characteristic',
                                                     ])
    parser.add_argument('-a', '--alpha', type=float, default=0.5,
                        help='Trace off factor between open review cost and representative sentence cost')
    parser.add_argument('-p', '--preference_dir', type=str,
                        default='data/efm_result', help='Preference path')
    parser.add_argument('-sse', '--sse_model_path', type=str,
                        help='Path to SSE Model')
    parser.add_argument('--sse_vocab', type=str,
                        help='Path to vocabulary file of SSE Model')
    parser.add_argument('--sse_batch_size', type=int, default=32,
                        help='Path to vocabulary file of SSE Model')
    parser.add_argument('-m', '--contextualizer_path', type=str,
                        default='result/model.params')
    parser.add_argument('-rs', '--random_seed', type=int,
                        default=None, help='Random seed value')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--debug_path', type=str, default='dist')
    parser.add_argument('--debug_size', type=int, default=100)

    args = parser.parse_args()
    return args


SENTENCE_SELECTION_OUTPUT_HEADER = [
    'reviewerID',
    'asin',
    'id',
    'selected sentences',
    'sentences',
    'aspects',
    'demand',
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


def get_candidates(corpus, user, item, demand, simplify=True):
    aspects = [aspect for aspect, count in demand.items() if count > 0]
    if simplify:
        candidates = corpus[(corpus['asin'] == item) &
                            (corpus['aspect'].isin(aspects))]
    else:
        candidates = corpus
    simplified_demand = {}
    for aspect, count in demand.items():
        if count > 0:
            n_avail_sentences = len(candidates[candidates['aspect'] == aspect])
            if n_avail_sentences >= count:
                simplified_demand[aspect] = count
            elif n_avail_sentences > 0:
                simplified_demand[aspect] = n_avail_sentences
    return candidates, simplified_demand


def contextualize_candidate_sentences(candidates, user, contextualizer, top_k=10):
    candidates = candidates.copy()
    candidates['original reviewerID'] = candidates['reviewerID']
    candidates['reviewerID'] = user
    candidates = contextualize(candidates, contextualizer, top_k=top_k)
    candidates['reviewerID'] = candidates['original reviewerID']
    return candidates


def get_preference(preference_dir, preference_type='efm', verbose=False):
    if 'mter' in preference_type:
        return MTERReader(preference_dir, verbose=verbose)
    elif 'efm' in preference_type:
        return EFMReader(preference_dir, verbose=verbose)


def get_generator(args):
    preference_type = 'efm' if 'efm' in args.strategy else 'mter'
    preference = get_preference(args.preference_dir, preference_type, args.verbose)

    if 'sse' in args.strategy:
        tokens, word2id = load_vocab(args.sse_vocab)
        sse_model = sse_reader(args.sse_model_path, tokens, word2id, verbose=args.verbose)
        sentence_pair_model = SSESentencePair(
            sse_model=sse_model, tokens=tokens, word2id=word2id, batch_size=args.sse_batch_size, verbose=args.verbose)
    else:
        sentence_pair_model = TfIdfSentencePair(args.verbose)

    if 'contextualized' in args.strategy:
        contextualizer = OpinionContextualizer(args.contextualizer_path, preference, verbose=args.verbose)
    else:
        contextualizer = None

    if 'textrank' in args.strategy:
        generator = TextRankSentenceSelector(args.verbose)
    elif 'greedy' in args.strategy:
        if 'no-aspect' in args.strategy:
            generator = GreedyNoAspectSentenceSelector(
                preference, sentence_pair_model, args.alpha, args.strategy, args.verbose)
        else:
            generator = GreedySentenceSelector(
                preference, sentence_pair_model, args.alpha, args.strategy, args.verbose)
    elif 'mip-no-aspect' in args.strategy:
        generator = MIPNoAspectSentenceSelector(
            preference, sentence_pair_model, args.alpha, args.verbose)
    elif 'mip' in args.strategy:
        generator = MIPSentenceSelector(
            preference, sentence_pair_model, args.alpha, args.verbose)

    return generator, contextualizer

def generate_explanations(args):
    if args.random_seed:
        set_random_seed(args.random_seed)

    generator, contextualizer = get_generator(args)

    corpus = pd.read_csv(args.input_path)
    corpus = corpus.reset_index()
    corpus['id'] = corpus['reviewerID'].map(
        str) + '-' + corpus['asin'].map(str)
    corpus['instance'] = corpus['id'].map(
        str) + '-' + corpus['sentence'].map(str)
    corpus.drop_duplicates('instance', inplace=True)
    corpus = corpus.drop(['instance'], axis=1)

    targetdf = pd.read_csv(args.target)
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

    target['aspects'] = target['id'].map(
        targetdf.groupby(['id'])['aspect'].apply(list))

    if args.debug:
        print('Debug files are being saved at {}'.format(args.debug_path))
        if not os.path.exists(args.debug_path):
            os.makedirs(args.debug_path)
        if args.debug_size > 0:
            target = target[:args.debug_size]

    with open(os.path.join(args.out), 'w') as f:
        writer = csv.DictWriter(f, fieldnames=SENTENCE_SELECTION_OUTPUT_HEADER)
        writer.writeheader()
        for user, item, reviewID, aspects in tqdm(zip(target['reviewerID'], target['asin'], target['id'], target['aspects']), total=len(target)):
            try:
                start_time = time.time()
                demand = Counter(aspects)
                candidates, demand = get_candidates(corpus,
                                                    user, item, demand, simplify=True)
                if 'contextualized' in args.strategy:
                    candidates = contextualize_candidate_sentences(candidates,
                                                                   user, contextualizer)

                if args.debug:
                    candidates_path = os.path.join(args.debug_path,
                                                   '{}-{}.csv'.format(user, item))
                    if args.verbose:
                        print('Export candidates to {}'.format(candidates_path))
                    candidates.to_csv(candidates_path, index=False)

                result = generator.generate(user, item, demand, candidates)

                total_time = time.time() - start_time
                selected_sentences = result.get('selected_sentences', [])
                selected_reviews = result.get('selected_reviews', [])
                record = {
                    'reviewerID': user,
                    'asin': item,
                    'id': reviewID,
                    'selected sentences': selected_sentences,
                    'sentences': ' . '.join(selected_sentences),
                    'aspects': array2string(result.get('selected_aspects')),
                    'demand': ','.join(['{}={}'.format(aspect, count) for aspect, count in result.get('demand').items()]),
                    'selected reviews': selected_reviews,
                    'n_review': len(set(result['candidates']['id'])),
                    'n_sentence': len(result['candidates']),
                    'n_selected_reviews': len(selected_reviews),
                    'n_selected_sentences': len(selected_sentences),
                    'solve time': result.get('solve_time'),
                    'total time': total_time,
                    'objective value': result.get('objective_value'),
                    'objective bound': result.get('objective_bound'),
                    'objective gap': result.get('objective_gap')
                }

                writer.writerow(record)
                if args.verbose:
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
    generate_explanations(parse_arguments())

from ..utils import array2string
from ..base_model.efm import EFMReader
from ..base_model.mter import MTERReader
from ..base_model import sse
from ..base_model import esim
from ..opinion_contextualization.opinion_contextualization import OpinionContextualizer, contextualize
from ..common.random_seed import set_random_seed
from .sentence_pair_model import SSESentencePair, ESIMSentencePair, TfIdfSentencePair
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
from .coherence_manager import (DummyCoherenceManager, ContextualizedCoherenceManager)
from .explanation_generator import (EFMExplanationGenerator, MTERExplanationGenerator)
from .sentence_selector import (SentenceSelector, TextRankSentenceSelector,
                                MIPSentenceSelector, MIPNoAspectSentenceSelector,
                                GreedySentenceSelector, GreedyNoAspectSentenceSelector)
from .review_selector import (CharacteristicReviewSelector,
                              ComprehensiveReviewSelector, RepresentativeReviewSelector)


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
    parser.add_argument('-s', '--strategy', choices=['greedy-selection',
                                                     'greedy-efm', 'greedy-mter',
                                                     'greedy-efm-sse', 'greedy-mter-sse',
                                                     'greedy-local-efm', 'greedy-local-mter',
                                                     'greedy-no-aspect-efm', 'greedy-no-aspect-mter',
                                                     'greedy-local-no-aspect-efm', 'greedy-local-no-aspect-mter',
                                                     'mip-selection',
                                                     'mip-selection-sse',
                                                     'mip-selection-esim',
                                                     'mip-efm', 'mip-mter',
                                                     'contextualized-mip-efm',
                                                     'contextualized-mip-mter',
                                                     'contextualized-mip-efm-aspect-opinion',
                                                     'contextualized-mip-mter-aspect-opinion',
                                                     'mip-efm-sse',
                                                     'mip-mter-sse',
                                                     'contextualized-mip-efm-sse',
                                                     'contextualized-mip-mter-sse',
                                                     'mip-efm-esim',
                                                     'mip-mter-esim',
                                                     'contextualized-mip-efm-esim',
                                                     'contextualized-mip-mter-esim',
                                                     'mip-no-aspect-efm',
                                                     'mip-no-aspect-mter',
                                                     'efm', 'mter',
                                                     'textrank',
                                                     'review-selection-representative',
                                                     'review-selection-comprehensive',
                                                     'review-selection-characteristic',
                                                     'review-selection-comprehensive-characteristic',
                                                     ])
    parser.add_argument('-a', '--alpha', type=float, default=0.5,
                        help='Trace off factor between open review cost and representative sentence cost')
    parser.add_argument('-p', '--preference_dir', type=str,
                        default='data/efm_result', help='Preference path')
    parser.add_argument('-pm', '--sentence_pair_model_path', type=str,
                        help='Path to SSE Model')
    parser.add_argument('--pm_vocab', type=str,
                        help='Path to vocabulary file of input sentence pair model')
    parser.add_argument('--pm_batch_size', type=int, default=32,
                        help='Path to vocabulary file of sentence pair model')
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


def get_coherence_manager(preference=None, verbose=False):
    if preference is not None:
        return ContextualizedCoherenceManager(preference, verbose=verbose)
    else:
        return DummyCoherenceManager(verbose=verbose)


def get_sentence_pair_model(model_path, model_type, vocab_path, batch_size, verbose):
    if 'sse' in model_type:
        return SSESentencePair(model_path, vocab_path,
                               batch_size=batch_size, verbose=verbose)
    elif 'esim' in model_type:
        return ESIMSentencePair(model_path, vocab_path,
                                batch_size=batch_size, verbose=verbose)
    else:
        return TfIdfSentencePair(verbose)


def get_contextualizer(contextualizer_path, preference, strategy, verbose=False):
    return OpinionContextualizer(contextualizer_path, preference, strategy=strategy, verbose=verbose)


def get_generator(generator_type, preference, contextualizer, sentence_pair_model, alpha=0.5, verbose=False):
    if 'efm' == generator_type:
        return EFMExplanationGenerator(preference, verbose)
    elif 'mter' == generator_type:
        return MTERExplanationGenerator(preference, verbose)
    elif 'textrank' in generator_type:
        return TextRankSentenceSelector(verbose)
    elif 'review-selection-representative' == generator_type:
        return RepresentativeReviewSelector(sentence_pair_model, verbose)
    elif 'review-selection-comprehensive' == generator_type:
        return ComprehensiveReviewSelector(verbose)
    elif generator_type in ['review-selection-characteristic', 'review-selection-comprehensive-characteristic']:
        return CharacteristicReviewSelector(verbose)
    coherence_manager = get_coherence_manager(preference, verbose)
    if 'greedy' in generator_type:
        if 'no-aspect' in generator_type:
            return GreedyNoAspectSentenceSelector(coherence_manager, sentence_pair_model,
                                                  alpha, generator_type, verbose)
        return GreedySentenceSelector(coherence_manager, sentence_pair_model,
                                      alpha, generator_type, verbose)
    elif 'mip-no-aspect' in generator_type:
        return MIPNoAspectSentenceSelector(coherence_manager, sentence_pair_model, alpha, verbose)
    elif 'mip' in generator_type:
        return MIPSentenceSelector(coherence_manager, sentence_pair_model, alpha, verbose)


def get_corpus(input_path):
    corpus = pd.read_csv(input_path)
    corpus = corpus.reset_index()
    corpus['id'] = corpus['reviewerID'].map(
        str) + '-' + corpus['asin'].map(str)
    corpus['instance'] = corpus['id'].map(
        str) + '-' + corpus['sentence'].map(str)
    corpus.drop_duplicates('instance', inplace=True)
    corpus = corpus.drop(['instance'], axis=1)
    return corpus


def get_target_explanations(data_path, candidates_path=None):
    gt = pd.read_csv(data_path)
    gt['id'] = gt['reviewerID'].map(str) + '-' + gt['asin'].map(str)
    gt['instance'] = gt['id'].map(str) + '-' + gt['sentence'].map(str)
    gt.drop_duplicates('instance', inplace=True)
    target = gt.groupby(['reviewerID', 'asin', 'id'])['reviewerID', 'asin', 'id'].nunique(
    ).drop(columns=['reviewerID', 'asin', 'id']).reset_index()

    if candidates_path and os.path.exists(candidates_path):
        df = pd.read_csv(candidates_path)
        candidates = df['id'].tolist()
        target = target[target['id'].isin(candidates)]

    target['aspects'] = target['id'].map(
        gt.groupby(['id'])['aspect'].apply(list))

    target['opinions'] = target['id'].map(
        gt.groupby(['id'])['opinion'].apply(list))

    target['opinion positions'] = target['id'].map(
        gt.groupby(['id'])['opinion_pos'].apply(list))

    target['sentences'] = target['id'].map(
        gt.groupby(['id'])['sentence'].apply(list))

    return target


def generate_explanations(args):
    if args.random_seed:
        set_random_seed(args.random_seed)

    preference = get_preference(args.preference_dir, args.strategy, args.verbose)

    contextualizer = get_contextualizer(args.contextualizer_path, preference, args.strategy, args.verbose)

    sentence_pair_model = get_sentence_pair_model(args.sentence_pair_model_path,
                                                  args.strategy, args.pm_vocab, args.pm_batch_size, args.verbose)

    generator = get_generator(args.strategy, preference, contextualizer, sentence_pair_model, alpha=args.alpha, verbose=args.verbose)

    corpus = get_corpus(args.input_path)

    target = get_target_explanations(args.target, args.candidates)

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
                if args.strategy in ['textrank',
                                     'review-selection-characteristic',
                                     'review-selection-comprehensive',
                                     'review-selection-representative']:
                    candidates = corpus[(corpus['asin'] == item)]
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
                print('Error occured when generating explanation for user %s item %s' % (user, item))
                exc_type, exc_value, exc_traceback = sys.exc_info()
                print('*** print_tb:')
                traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
                print('*** print_exception:')
                traceback.print_exception(
                    exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)

    print('Done')


if __name__ == '__main__':
    generate_explanations(parse_arguments())

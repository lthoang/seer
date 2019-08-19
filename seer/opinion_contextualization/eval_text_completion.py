from ..common.defs import *
from ..utils.util import *
from tqdm import tqdm
from chainer.backends import cuda
from .model_reader import ModelReader
from ..common.random_seed import set_random_seed
from .data_loader import DataLoader
from .data_iterator import DataIterator
from nltk.corpus import wordnet as wn
from itertools import chain
from functools import partial
from cachetools import cached
from cachetools.keys import hashkey
from sklearn.metrics.pairwise import cosine_similarity
from ..metrics import metrics
import os
import argparse
import csv
import math
import numpy as np
import pandas as pd


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-i', '--input', default='data/test.csv', help='Input data file')
    parser.add_argument('-g', '--gpu', default=-1,
                        type=int, help='GPU device ID')
    parser.add_argument(
        '-m', '--model', default='result/model.params', help='Model info filename')
    parser.add_argument('-o', '--out', default='result',
                        help='Output result directory')
    parser.add_argument('-b', '--batchsize', type=int, default=100,
                        help='Number of examples in each mini-batch')
    parser.add_argument('-k', '--top_k', default=100, type=int)
    parser.add_argument('-r', '--recall_at', default='1,3,5,10,20,30,50,100')
    parser.add_argument('-s', '--strategy', default='word', choices=['word', 'synonym', 'aspect-opinion', 'aspect-opinion-synonym', 'word-expand', 'synonym-expand',
                                                                     'aspect-opinion-expand', 'aspect-opinion-synonym-expand', 'aspect-opinion-expand-within-opinions', 'aspect-opinion-synonym-expand-within-opinions'])
    parser.add_argument('-ek', '--expand_top_k', type=int, default=5)
    parser.add_argument('-rs', '--random_seed', type=int,
                        default=None, help='Random seed value')
    parser.add_argument('--debug', action='store_true',
                        help='Export full result for investigation')
    parser.set_defaults(debug=False)
    return parser.parse_args()


def predict_top_k(x, target_words, w, index2word, model, top_k=10):
    rank = -1
    words = []
    sim_scores = []
    context_v = model.get_context_vector(x)
    similarity = w.dot(context_v)

    count = 0
    for i in (-similarity).argsort():
        i = int(i)
        words.append(index2word[i])
        sim_scores.append(similarity[i])
        count += 1
        if index2word[i] in target_words:
            rank = count if rank < 0 else rank
        if count == top_k:
            break

    return words, sim_scores, rank


def get_results(rankings, recall_at=[1, 3, 5, 10]):
    results = {'recalls': None, 'mrr': None}
    recalls = [metrics.recall_at_k(rankings, k) for k in recall_at]
    results['mrr'] = metrics.mean_reciprocal_rank(rankings)
    results['recalls'] = dict(zip(recall_at, recalls))
    return results


def paramskey(*args, env={}, **kwargs):
    key = [hashkey(*args, **kwargs)]
    key += [arg for arg in args if isinstance(arg, (str, int))]
    key += [arg for arg in kwargs if isinstance(arg, (str, int))]
    key = str(tuple(key) + tuple(sorted(env.items())))
    return key

# @cached(cache={}, key=paramskey)


def getTopKSimilarWordsInSpace(word, w, word2index, index2word, top_k):
    word_index = word2index[word] if word in word2index else word2index['<UNK>']
    similarity = w.dot(w[word_index])
    similarWords = set()
    for i in (-similarity).argsort():
        i = int(i)
        if i == word_index:
            continue
        similarWords |= set([index2word[i]])
        if len(similarWords) == top_k:
            break
    return similarWords

# @cached(cache={}, key=paramskey)


def getCandidates(aspect, model_reader, strategy, top_k):
    aspect_opinions = model_reader.aspect_opinions
    candidates = set(aspect_opinions[aspect]
                     if aspect in aspect_opinions else ['<UNK>'])

    if 'expand' in strategy:
        w = model_reader.w
        word2index = model_reader.word2index
        index2word = model_reader.index2word
        opinion2index = model_reader.opinion2index
        expand_candidates = set()
        for candidate in candidates:
            if 'expand-within-opinions' in strategy:
                topKSimilarWordsInSpace = getTopKSimilarWordsInSpace(
                    candidate, w, word2index, index2word, top_k)
                expand_candidates |= set(
                    [candidate for candidate in topKSimilarWordsInSpace if candidate in opinion2index])
            else:
                expand_candidates |= getTopKSimilarWordsInSpace(
                    candidate, w, word2index, index2word, top_k)
        candidates |= expand_candidates

    return candidates


def getCandidateIds(aspect, model_reader, strategy, expand_top_k):
    candidates = getCandidates(aspect, model_reader, strategy, expand_top_k)
    word2index = model_reader.word2index
    return [word2index[w] for w in candidates]


def getCandidatesByAspect(model_reader, strategy, expand_top_k):
    word2index = model_reader.word2index
    opinions = [w for w in model_reader.opinion2index.keys() if w != '<UNK>']
    aspects = model_reader.aspect2index.keys()
    if strategy.startswith(('word', 'synonym')):
        candidates = [word2index[w] for w in opinions if w in word2index]
    else:
        candidates = {word2index[w]: getCandidateIds(
            w, model_reader, strategy, expand_top_k) for w in aspects if w in word2index}
    return candidates

# @cached(cache={}, key=paramskey)


def getTargetWords(targetWord, strategy):
    targetWords = [targetWord]
    if 'synonym' in strategy:
        targetWords += list(set(list(chain.from_iterable(
            [w.lemma_names() for w in wn.synsets(targetWord)]))))
    return targetWords

# @cached(cache={}, key=paramskey)


def getTargetWordIds(targetWord, strategy, word2index):
    targetWords = getTargetWords(targetWord, strategy)
    return [word2index[w] for w in targetWords if w in word2index]


def getTargets(model_reader, strategy):
    word2index = model_reader.word2index
    opinions = model_reader.opinion2index.keys()
    return {word2index[targetWord]: getTargetWordIds(targetWord, strategy, word2index) for targetWord in opinions}


def test(batch, model_reader, candidates, targets, top_k, gpu):
    xp = cuda.cupy if gpu >= 0 else np
    sentences = batch['sentences']
    positions = batch['opinions_pos']
    x = (sentences, positions)
    model_type = model_reader.params['model_type']
    if model_type in ['ac2v']:
        x += (batch['aspect1hot'],)
    elif model_type in ['sc2v', 'sc2v-mter']:
        x += (batch['scores'],)
    elif model_type in ['asc2v', 'asc2v-mter', 'aoc2v', 'c2vas']:
        x += (batch['aspect_senti'],)
    elif model_type in ['rasc2v']:
        x += (batch['random_aspect_senti'],)
    elif model_type in ['uiasc2v']:
        x += (batch['uias_vec'],)
    context_v = cuda.to_cpu(model_reader.model.get_context_vector(x))
    ground_truth = [targets[i] for i in batch['opinions_w']]

    rankings = []
    if isinstance(candidates, list):
        w = cuda.to_cpu(model_reader.w[candidates])
        similarity = cosine_similarity(context_v, w)
        ranked_candidates = np.array(candidates).take((-similarity).argsort())
        for target, ranked in zip(ground_truth, ranked_candidates):
            rankings.append(min([ranked.tolist().index(
                k) + 1 for k in target if k in ranked] + [max(ranked) + 10000]))
    else:
        # TODO: implement for other strategy
        pass
    return rankings


def main(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)
    if args.gpu >= 0:
        cuda.check_cuda_available()
        cuda.get_device(args.gpu).use()
    if args.random_seed:
        set_random_seed(args.random_seed, (args.gpu,))

    strategy = args.strategy
    top_k = args.top_k
    recall_at = [int(k) for k in args.recall_at.split(',')]
    model_reader = ModelReader(args.model, args.gpu)

    data_loader = DataLoader('', model_reader.user2index, model_reader.item2index, {}, model_reader.word2index,
                             model_reader.aspect2index, model_reader.opinion2index, model_reader.aspect_opinions, model_reader.src_aspect_score)
    test_data = data_loader.get_data(args.input)
    data_iter = DataIterator(test_data, args.batchsize, False)

    word2index = model_reader.word2index
    opinion2index = model_reader.opinion2index
    aspect2index = model_reader.aspect2index

    candidates = getCandidatesByAspect(
        model_reader, strategy, args.expand_top_k)
    targets = getTargets(model_reader, strategy)

    rankings = []
    pbar = tqdm(total=data_iter.total_data_count)
    try:
        while True:
            next_batch = data_iter.next()
            rankings += test(next_batch, model_reader,
                             candidates, targets, top_k, args.gpu)
            pbar.set_description('Testing, mrr=%s' % str(
                metrics.mean_reciprocal_rank(rankings)))
            pbar.update(data_iter.current_batchsize)
    except StopIteration:
        pass
    pbar.close()

    results = get_results(rankings, recall_at)
    results = flatten_json(results)

    print('Model:', args.model)
    print('Test file:', args.input)
    print('Evaluation strategy:', args.strategy)
    print(results)
    dict_to_csv(results, os.path.join(args.out, RESULT_FILENAME))


if __name__ == '__main__':
    main(parse_arguments())

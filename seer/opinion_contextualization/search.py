import sys
import re
import six
import traceback
import argparse
from nltk.tokenize import word_tokenize
from chainer.backends import cuda
import numpy as np
import math
from nltk.tokenize import word_tokenize
from .model_reader import ModelReader
from .eval_text_completion import predict_top_k
from .util import to_one_hot
from .defs import Toks


def print_similar_words(v, w, word2index, index2word, n_result, stoplist, xp):
    print('Measure by dot product similarity')
    similarity = w.dot(v)
    count = 0
    for i in (-similarity).argsort():
        if xp.isnan(similarity[i]):
            print(similarity[i], 'is NaN. Next result')
            continue
        if index2word[i] in stoplist:
            print(index2word[i], 'appear in STOPLIST. Next result')
            continue
        print('({}) {}: {}'.format(count + 1, index2word[i], similarity[i]))
        count += 1
        if count == n_result:
            break
    print('Measure by distance')
    dist = xp.sqrt(xp.sum((w-v) ** 2, axis=1))
    count = 0
    for i in (dist).argsort():
        if xp.isnan(dist[i]):
            print(dist[i], 'is NaN. Next result')
            continue
        if index2word[i] in stoplist:
            print(index2word[i], 'appear in STOPLIST. Next result')
            continue
        print('({}) {}: {}'.format(count + 1, index2word[i], dist[i]))
        count += 1
        if count == n_result:
            break


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-g', '--gpu', default=-1,
                        type=int, help='GPU device ID')
    parser.add_argument(
        '-m', '--model', default='result/model.params', help='Model info filename')
    parser.add_argument('-n', '--n_result', default=5,
                        help='Number of search result to show')
    args = parser.parse_args()
    print('')
    return args


def main():
    args = parse_arguments()
    if args.gpu >= 0:
        cuda.check_cuda_available()
        cuda.get_device(args.gpu).use()
    xp = cuda.cupy if args.gpu >= 0 else np
    n_result = args.n_result

    model_reader = ModelReader(args.model, args.gpu)
    w = model_reader.w
    word2index = model_reader.word2index
    index2word = model_reader.index2word
    aspect2index = model_reader.aspect2index
    opinion2index = model_reader.opinion2index
    model = model_reader.model
    candidate2wordindex = {o: word2index[o]
                           for o in opinion2index.keys() if o in word2index}
    w_opion2index = xp.array(
        [w[i] for i in candidate2wordindex.values()], dtype=xp.float32)
    index2candidate = {k: v for k, v in enumerate(candidate2wordindex.keys())}

    while True:
        try:
            q = six.moves.input('>> ')
            if q not in word2index:
                print('"{0}" is not found'.format(q))
                continue
            print('query: {}'.format(q))
            stoplist = ['<UNK>', '<BOS>', '<EOS>'] + [q]
            v = w[word2index[q]]
            print('SIMILAR VOCABULARY')
            print_similar_words(v, w, word2index, index2word,
                                n_result, stoplist, xp)
            print('SIMILAR OPINION')
            print_similar_words(v, w_opion2index, opinion2index,
                                index2candidate, n_result, stoplist, xp)
        except EOFError:
            break
        except ParseException as e:
            print('ParseExcepption: {}'.format(e))
        except Exception:
            exc_type, exc_value, exc_traceback = sys.exc_info()
            print("*** print_tb:")
            traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
            print("*** print_exception:")
            traceback.print_exception(
                exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)


if __name__ == '__main__':
    main()

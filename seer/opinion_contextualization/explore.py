import sys
import re
import six
import traceback
import argparse
from chainer.backends import cuda
import numpy as np
from nltk.tokenize import word_tokenize
from .model_reader import ModelReader
from .eval_text_completion import (predict_top_k, getCandidates,
                                   getTargetWords, processInput)
from .util import to_one_hot
from .defs import Toks
from nltk.corpus import wordnet as wn
from itertools import chain
from functools import partial
from cachetools import cached, LRUCache
from cachetools.keys import hashkey
cache = LRUCache(maxsize=100000)


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--model',
                        default='result/model.params')
    parser.add_argument('-g', '--gpu', default=-1,
                        type=int, help='GPU device ID')
    parser.add_argument('-k', '--top_k', type=int, default=100)
    parser.add_argument('-n', '--top_n_to_show', type=int, default=5)
    parser.add_argument('-s', '--strategy', default='word',
                        choices=[
                            'word', 'synonym', 'aspect-opinion',
                            'aspect-opinion-synonym', 'word-expand',
                            'synonym-expand', 'aspect-opinion-expand',
                            'aspect-opinion-synonym-expand',
                            'aspect-opinion-expand-within-opinions',
                            'aspect-opinion-synonym-expand-within-opinions'])
    parser.add_argument('-ek', '--expand_top_k', type=int, default=5)
    args = parser.parse_args()
    print('')
    return args


class ParseException(Exception):
    def __init__(self, str):
        super(ParseException, self).__init__(str)


opinion_exp = re.compile(r"(.*)\[(.*)\](.*)")
aspect_exp = re.compile(r"(.*)<(.*)>(.*)")
parans_exp = re.compile(r"[\[<](.*?)[>|\]]")

syntax = "Usage: <score> <sentence>." \
    + "Ex: 3.8 the phone has [great] sound <quality>"


@cached(cache, key=partial(hashkey, 'parse_line'))
def parse_line(line):
    score = float(line[:line.find(' ')])
    sentence = line[line.find(' ')+1:].strip()
    opinion_pos = None
    aspect_pos = None
    opinion = None
    aspect = None
    opinion_segments = opinion_exp.match(sentence)
    if opinion_segments is not None:
        opinion_pos = len(word_tokenize(
            re.sub(parans_exp, r"\1", opinion_segments.group(1))))
        opinion = opinion_segments.group(2)
    aspect_segments = aspect_exp.match(sentence)
    if aspect_segments is not None:
        aspect_pos = len(word_tokenize(
            re.sub(parans_exp, r"\1", aspect_segments.group(1))))
        aspect = aspect_segments.group(2)
    tokens = word_tokenize(re.sub(parans_exp, r"\1", sentence))
    sentence_len = len(tokens)
    sentence = ' '.join(tokens)
    return (sentence, sentence_len, score,
            opinion_pos, opinion, aspect_pos, aspect)


def main(args):
    if args.gpu >= 0:
        cuda.check_cuda_available()
        cuda.get_device(args.gpu).use()
    xp = cuda.cupy if args.gpu >= 0 else np

    model_reader = ModelReader(args.model, -1)
    print(model_reader.params)

    while True:
        try:
            line = six.moves.input('>>>> ')
            (sentence, sentence_len, score,
             opinion_pos, opinion, aspect_pos, aspect) = parse_line(line)
            x, target_words, w_candidates, index2candidate = processInput(
                sentence, opinion_pos, opinion, aspect, score, score,
                model_reader, args.strategy, args.expand_top_k, xp)
            words, sim_scores, rank = predict_top_k(
                x, target_words, w_candidates, index2candidate,
                model_reader.model, args.top_k)
            print('Predicted top {}:'.format(args.top_n_to_show),
                  words[0:args.top_n_to_show], 'Ranking: ', rank)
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
    main(parse_arguments())

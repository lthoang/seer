import pdb
import os
import argparse
import csv
from tqdm import tqdm
import numpy as np
from chainer.backends import cuda
from model_reader import ModelReader
from data_loader import DataLoader
from random_seed import set_random_seed
from defs import Toks, RESULT_FILENAME, FULL_TEST_RESULTS_FILENAME, RANKING_FILENAME
import metrics
import math
from util import to_one_hot, flatten_json, dict_to_csv, dump_json
from nltk.corpus import wordnet as wn
from itertools import chain
from functools import partial
from cachetools import cached
from cachetools.keys import hashkey

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--input', default='data/text_completion/test.csv', help='Input data file')
  parser.add_argument('-g', '--gpu', default=-1, type=int, help='GPU device ID')
  parser.add_argument('-m', '--model', default='result/model.params', help='Model info filename')
  parser.add_argument('-o', '--out', default='result', help='Output result directory')
  parser.add_argument('-k', '--top_k', default=100, type=int)
  parser.add_argument('-r', '--recall_at', default='1,3,5,10,20,30,50,100')
  parser.add_argument('-s', '--strategy', default='word', choices=['word', 'synonym', 'aspect-opinion', 'aspect-opinion-synonym', 'word-expand', 'synonym-expand', 'aspect-opinion-expand', 'aspect-opinion-synonym-expand', 'aspect-opinion-expand-within-opinions', 'aspect-opinion-synonym-expand-within-opinions'])
  parser.add_argument('-ek', '--expand_top_k', type=int, default=5)
  parser.add_argument('-rs', '--random_seed', type=int, default=1034, help='Random seed value')
  parser.add_argument('--debug', action='store_true', help='Export full result for investigation')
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
    if count == top_k: break

  return words, sim_scores, rank

def get_results(rankings, recall_at=[1,3,5,10]):
  results = {'recalls': None, 'mrr': None}
  recalls = [metrics.recall_at_k(rankings, k) for k in recall_at]
  results['mrr'] = metrics.mean_reciprocal_rank(rankings)
  results['recalls'] = dict(zip(recall_at, recalls))
  return results

def paramskey(*args, env={}, **kwargs):
  key = [arg for arg in args if isinstance(arg, (str, int))]
  key += [arg for arg in kwargs if isinstance(arg, (str, int))]
  key = tuple(key) + tuple(env.items())
  return key

@cached(cache={}, key=paramskey)
def getTopKSimilarWordsInSpace(word, w, word2index, index2word, top_k=5):
  word_index = word2index[word] if word in word2index else word2index['<UNK>']
  similarity = w.dot(w[word_index])
  similarWords = set()
  for i in (-similarity).argsort():
    i = int(i)
    if i == word_index: continue
    similarWords |= set([index2word[i]])
    if len(similarWords) == top_k: break
  return similarWords

@cached(cache={}, key=partial(hashkey, 'getSentenceVector'))
def getSentenceVector(sentence, word2index):
  return [word2index[word] if word in word2index else Toks.UNK for word in sentence.strip().split()]

@cached(cache={}, key=partial(hashkey, 'getCandidates'))
def getCandidates(model_reader, strategy, aspect, top_k=5, xp=np):
  w = model_reader.w
  word2index = model_reader.word2index
  index2word = model_reader.index2word
  opinion2index = model_reader.opinion2index
  aspect_opinions = model_reader.aspect_opinions

  if strategy.startswith(('word', 'synonym')):
    candidates = getAllOpinions(opinion2index)
  else:
    candidates = getCandidatesByAspect(aspect, model_reader, strategy, top_k)

  candidate2wordindex = {c: word2index[c] for c in candidates if c in word2index}
  w_candidate2index = xp.array([w[i] for i in candidate2wordindex.values()], dtype=xp.float32)
  index2candidate = {k: v for k, v in enumerate(candidate2wordindex.keys())}
  return w_candidate2index, index2candidate

@cached(cache={})
def getAllOpinions(opinion2index):
  return set(opinion2index.keys())

@cached(cache={}, key=paramskey)
def getCandidatesByAspect(aspect, model_reader, strategy, top_k):
  w = model_reader.w
  word2index = model_reader.word2index
  index2word = model_reader.index2word
  opinion2index = model_reader.opinion2index
  aspect_opinions = model_reader.aspect_opinions
  candidates = set(aspect_opinions[aspect] if aspect in aspect_opinions else ['<UNK>'])
  if 'expand' in strategy:
    expand_candidates = set()
    for candidate in candidates:
      if 'expand-within-opinions' in strategy:
        topKSimilarWordsInSpace = getTopKSimilarWordsInSpace(candidate, w, word2index, index2word, top_k)
        expand_candidates |= set([candidate for candidate in topKSimilarWordsInSpace if candidate in opinion2index])
      else:
        expand_candidates |= getTopKSimilarWordsInSpace(candidate, w, word2index, index2word, top_k)
    candidates |= expand_candidates
  return candidates

@cached(cache={}, key=partial(hashkey, 'getTargetWords'))
def getTargetWords(opinion, strategy):
  if 'synonym' in strategy:
    target_words = list(set(list(chain.from_iterable([w.lemma_names() for w in wn.synsets(opinion)])) + [opinion]))
  else:
    target_words = [opinion]
  return target_words

@cached(cache={}, key=partial(hashkey, 'getInput'))
def getTestInput(sentence, score, rating, opinion_pos, aspect, model_reader):
  word2index = model_reader.word2index
  aspect2index = model_reader.aspect2index
  sentence_v = [word2index[word] if word in word2index else Toks.UNK for word in sentence.strip().split()]
  n_aspect = max(aspect2index.values()) + 1
  if model_reader.params['model_type'] in ['c2v']:
    x = (sentence_v, opinion_pos)
  else:
    aspect_id = aspect2index[aspect if aspect in aspect2index else '<UNK>']
    if model_reader.params['model_type'] in ['ac2v']:
      aspect_v = to_one_hot(aspect_id, n_aspect, 1)
    elif model_reader.params['model_type'] in ['sc2v']:
      aspect_v = [score]
    elif model_reader.params['model_type'] in ['asc2v']:
      aspect_v = to_one_hot(aspect_id, n_aspect, score)
    elif model_reader.params['model_type'] in ['aoc2v']:
      aspect_v = to_one_hot(aspect_id, n_aspect, rating)
    elif model_reader.params['model_type'] in ['rasc2v']:
      aspect_v = to_one_hot(np.random.choice(n_aspect), n_aspect, np.random.random(1).astype(np.float32) * 4 + 1) # score range from 1 to 5
    x = (sentence_v, opinion_pos, aspect_v)
  return x

@cached(cache={}, key=partial(hashkey, 'processInput'))
def processInput(sentence, opinion_pos, opinion, aspect, score, rating, model_reader, strategy, expand_top_k, xp):
  x = getTestInput(sentence, score, rating, opinion_pos, aspect, model_reader)
  w_candidates, index2candidate = getCandidates(model_reader, strategy, aspect, expand_top_k, xp)
  target_words = getTargetWords(opinion, strategy)
  return x, target_words, w_candidates, index2candidate

def test(path, model_reader, top_k, gpu, strategy, expand_top_k):
  xp = cuda.cupy if gpu >= 0 else np
  rankings = []
  full_results = {'expected': [], 'predict': [], 'rank': []}

  with open(path, 'r') as f:
    reader = csv.DictReader(f)
    for row in tqdm(reader, desc=path):
      sentence, opinion_pos, opinion, aspect, rating = row['sentence'], int(row['opinion_pos']), row['opinion'], row['aspect'], float(row['overall'])
      score = float(row['score']) if len(row['score'].strip()) > 0 else 0.0
      x, target_words, w_candidates, index2candidate = processInput(sentence, opinion_pos, opinion, aspect, score, rating, model_reader, strategy, expand_top_k, xp)
      words, sim_scores, rank = predict_top_k(x, target_words, w_candidates, index2candidate, model_reader.model, top_k)
      rankings.append(rank)
      full_results['expected'].append(target_words)
      full_results['predict'].append(words)
      full_results['rank'].append(rank)
  return rankings, full_results

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  if args.gpu >= 0:
    cuda.check_cuda_available()
    cuda.get_device(args.gpu).use()
  set_random_seed(args.random_seed, (args.gpu,))

  top_k = args.top_k
  recall_at = [int(k) for k in args.recall_at.split(',')]
  model_reader = ModelReader(args.model, args.gpu)

  rankings, full_results = test(args.input, model_reader, top_k, args.gpu, args.strategy, args.expand_top_k)

  dump_json(rankings, os.path.join(args.out, RANKING_FILENAME))
  if args.debug:
    dump_json(full_results, os.path.join(args.out, FULL_TEST_RESULTS_FILENAME))
  results = get_results(rankings, recall_at)
  results = flatten_json(results)

  print('Model:', args.model)
  print('Test file:', args.input)
  print('Evaluation strategy:', args.strategy)
  print(results)
  dict_to_csv(results, os.path.join(args.out, RESULT_FILENAME))

if __name__ == '__main__':
  main(parse_arguments())
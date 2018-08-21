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

def test(path, model_reader, top_k, gpu, strategy):
  w = model_reader.w
  word2index = model_reader.word2index
  index2word = model_reader.index2word
  aspect2index = model_reader.aspect2index
  opinion2index = model_reader.opinion2index
  model = model_reader.model
  rating_as_sentiment = True if model_reader.params['model_type'] == 'aoc2v' else False
  n_aspect = max(aspect2index.values()) + 1

  xp = cuda.cupy if gpu >= 0 else np
  candidate2wordindex = {o: word2index[o] for o in opinion2index.keys() if o in word2index}
  w_opion2index = xp.array([w[i] for i in candidate2wordindex.values()], dtype=xp.float32)
  index2candidate = {k: v for k, v in enumerate(candidate2wordindex.keys())}


  aspect2eval = {}
  opinion2eval = {}
  rankings = []
  full_results = {'expected': [], 'predict': [], 'rank': []}

  with open(path, 'r') as f:
    reader = csv.DictReader(f)

    for row in tqdm(reader, desc=path):
      opinion_pos, opinion, sentence = int(row['opinion_pos']), row['opinion'], row['sentence']
      sentence_v = [word2index[word] if word in word2index else Toks.UNK for word in sentence.strip().split()]
      aspect = row['aspect']

      if strategy in ['word', 'aspect-opinion']:
        target_words = [opinion]
      elif strategy in ['synonym', 'aspect-opinion-synonym']:
        if opinion not in opinion2eval:
          target_words = list(set(list(chain.from_iterable([w.lemma_names() for w in wn.synsets(opinion)])) + [opinion]))
          opinion2eval[opinion] = target_words
        else:
          target_words = opinion2eval[opinion]

      if strategy in ['aspect-opinion', 'aspect-opinion-synonym']:
        if aspect not in aspect2eval:
          candidates = model_reader.aspect_opinions[aspect] if aspect in aspect2index else ['<UNK>']
          candidate2wordindex = {o: word2index[o] for o in candidates if o in word2index}
          w_opion2index = xp.array([w[i] for i in candidate2wordindex.values()], dtype=xp.float32)
          index2candidate = {k: v for k, v in enumerate(candidate2wordindex.keys())}
          aspect2eval[aspect] = {'w_opinion2index': w_opion2index, 'index2candidate': index2candidate}
        else:
          w_opion2index = aspect2eval[aspect]['w_opinion2index']
          index2candidate = aspect2eval[aspect]['index2candidate']

      if model_reader.params['model_type'] in ['c2v']:
        words, sim_scores, rank = predict_top_k((sentence_v, opinion_pos), target_words, w_opion2index, index2candidate, model, top_k)
      elif model_reader.params['model_type'] in ['ac2v', 'sc2v', 'asc2v', 'aoc2v', 'rasc2v', 'c2vas']:
        aspect_id = aspect2index[row['aspect']] if row['aspect'] in aspect2index else aspect2index['<UNK>']
        if rating_as_sentiment:
          score = float(row['overall'])
        else:
          score = float(row['score']) if len(row['score'].strip()) > 0 else 0.0
        if model_reader.params['model_type'] == 'ac2v':
          aspect_v = to_one_hot(aspect_id, n_aspect)
        elif model_reader.params['model_type'] == 'sc2v':
          aspect_v = [score]
        elif model_reader.params['model_type'] in ['asc2v', 'aoc2v', 'c2vas']:
          aspect_v = to_one_hot(aspect_id, n_aspect, score)
        elif model_reader.params['model_type'] == 'rasc2v':
          aspect_v = to_one_hot(np.random.choice(n_aspect), n_aspect, np.random.random(1).astype(np.float32) * 4 + 1) # score range from 1 to 5
        words, sim_scores, rank = predict_top_k((sentence_v, opinion_pos, aspect_v), target_words, w_opion2index, index2candidate, model, top_k)
      else:
        raise Exception('Unimplement exception')
      rankings.append(rank)
      full_results['expected'].append(target_words)
      full_results['predict'].append(words)
      full_results['rank'].append(rank)
  return rankings, full_results


def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--input', default='data/text_completion/test.csv', help='Input data file')
  parser.add_argument('-g', '--gpu', default=-1, type=int, help='GPU device ID')
  parser.add_argument('-m', '--model', default='result/model.params', help='Model info filename')
  parser.add_argument('-o', '--out', default='result', help='Output result directory')
  parser.add_argument('-k', '--top_k', default=100, type=int)
  parser.add_argument('-r', '--recall_at', default='1,3,5,10,20,30,50,100')
  parser.add_argument('-s', '--strategy', default='word', choices=['word', 'synonym', 'aspect-opinion', 'aspect-opinion-synonym'])
  parser.add_argument('--debug', action='store_true', help='Export full result for investigation')
  parser.add_argument('-rs', '--random_seed', type=int, default=1034, help='Random seed value')
  parser.set_defaults(debug=False)
  args = parser.parse_args()
  print('')
  return args

def main():
  args = parse_arguments()
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  if args.gpu >= 0:
    cuda.check_cuda_available()
    cuda.get_device(args.gpu).use()
  set_random_seed(args.random_seed, (args.gpu,))

  top_k = args.top_k
  recall_at = [int(k) for k in args.recall_at.split(',')]
  model_reader = ModelReader(args.model, args.gpu)
  rankings, full_results = test(args.input, model_reader, top_k, args.gpu, args.strategy)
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
  main()
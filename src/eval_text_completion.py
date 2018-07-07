import os
import argparse
import csv
from tqdm import tqdm
import numpy as np
from chainer.backends import cuda
from model_reader import ModelReader
from data_loader import DataLoader
from defs import Toks
import metrics
import math
from util import to_one_hot, flatten_json, dict_to_csv, json_dump
from nltk.corpus import wordnet as wn
from itertools import chain

RANKING_FILENAME = 'rankings.json'
RESULT_FILENAME = 'results.csv'

def c2v_predict_top_k(sentence_v, target_pos, target_words, w, index2word, model, top_k=10):
  rank = -1
  words = []
  sim_scores = []

  context_v = model.get_context_vector(sentence_v, target_pos)
  context_v = context_v / math.sqrt((context_v * context_v).sum())
  similarity = (w.dot(context_v) + 1.0) / 2 # Cosine similarity can be negative, mapping similarity to [0,1]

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

def sc2v_predict_top_k(sentence_v, aspect_v, target_pos, target_words, w, index2word, model, top_k=10):
  rank = -1
  words = []
  sim_scores = []

  context_v = model.get_context_vector(sentence_v, target_pos, aspect_v)
  context_v = context_v / math.sqrt((context_v * context_v).sum())
  similarity = (w.dot(context_v) + 1.0) / 2 # Cosine similarity can be negative, mapping similarity to [0,1]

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
  results = {'mrr': None, 'recalls': None}
  recalls = [metrics.recall_at_k(rankings, k) for k in recall_at]
  results['mrr'] = metrics.mean_reciprocal_rank(rankings)
  results['recalls'] = dict(zip(recall_at, recalls))
  return results

def test(path, model_reader, top_k, gpu):
  w = model_reader.w
  word2index = model_reader.word2index
  index2word = model_reader.index2word
  aspect2index = model_reader.aspect2index
  opinion2index = model_reader.opinion2index
  model = model_reader.model

  xp = cuda.cupy if gpu >= 0 else np
  candidate2wordindex = {o: word2index[o] for o in opinion2index.keys() if o in word2index}
  w_opion2index = xp.array([w[i] for i in candidate2wordindex.values()], dtype=xp.float32)
  index2candidate = {k: v for k, v in enumerate(candidate2wordindex.keys())}

  rankings = []
  with open(path, 'r') as f:
    reader = csv.DictReader(f)
    for row in tqdm(reader, desc=path):
      opinion_pos, opinion, sentence = int(row['opinion_pos']), row['opinion'], row['sentence']
      sentence_v = [word2index[word] if word in word2index else Toks.UNK for word in sentence.strip().split()]
      target_words = set(list(chain.from_iterable([w.lemma_names() for w in wn.synsets(opinion)])) + [opinion])
      if model_reader.params['model_type'] in ['c2v', 'rsc2v']:
        words, sim_scores, rank = c2v_predict_top_k(sentence_v, opinion_pos, target_words, w_opion2index, index2candidate, model, top_k)
      elif model_reader.params['model_type'] in ['sc2v', 'sc2vs', 'sec2v', 'sec2va']:
        aspect_id = aspect2index[row['aspect']] if row['aspect'] in aspect2index else aspect2index['<UNK>']
        score = float(row['score']) if len(row['score'].strip()) > 0 else 0.0
        aspect_v = to_one_hot(aspect_id, len(aspect2index), score)
        words, sim_scores, rank = sc2v_predict_top_k(sentence_v, aspect_v, opinion_pos, target_words, w_opion2index, index2candidate, model, top_k)
      else:
        raise Exception('Unimplement exception')
      rankings.append(rank)
  return rankings


def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--input', default='data/text_completion/test.csv', help='Input data file')
  parser.add_argument('-g', '--gpu', default=-1, type=int, help='GPU device ID')
  parser.add_argument('-m', '--model', default='result/model.params', help='Model info filename')
  parser.add_argument('-o', '--out', default='result', help='Output result directory')
  parser.add_argument('-k', '--top_k', default=100)
  parser.add_argument('-r', '--recall_at', default='1,3,5,10,20,30,50,100')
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

  top_k = args.top_k
  recall_at = [int(k) for k in args.recall_at.split(',')]
  model_reader = ModelReader(args.model, args.gpu)
  rankings = test(args.input, model_reader, top_k, args.gpu)
  json_dump(rankings, os.path.join(args.out, RANKING_FILENAME))
  results = get_results(rankings, recall_at)
  results = flatten_json(results)
  print(results)
  dict_to_csv(results, os.path.join(args.out, RESULT_FILENAME))

if __name__ == '__main__':
  main()
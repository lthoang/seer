import argparse
import csv
from tqdm import tqdm
from model_reader import ModelReader
from data_loader import DataLoader
from defs import Toks
import metrics
import math

def c2v_predict_top_k(sentence, target_pos, w, word2index, index2word, model, top_k=10):
  rank = -1
  words = []
  sim_scores = []

  sentence_v = [word2index[word] if word in word2index else Toks.UNK for word in sentence.strip().split()]
  context_v = model.get_context_vector(sentence_v, target_pos)
  similarity = (w.dot(context_v) + 1.0) / 2 # Cosine similarity can be negative, mapping similarity to [0,1]

  count = 0
  for i in (-similarity).argsort():
    i = int(i)
    words.append(index2word[i])
    sim_scores.append(similarity[i])
    count += 1
    if index2word[i] == sentence[target_pos]:
      rank = count
    if count == top_k: break

  return words, sim_scores, rank

def sc2v_predict_top_k(sentence, score, target_pos, w, word2index, index2word, model, top_k=10):
  rank = -1
  words = []
  sim_scores = []

  sentence_v = [word2index[word] if word in word2index else Toks.UNK for word in sentence.strip().split()]
  context_v = model.get_context_vector(sentence_v, target_pos, score)
  similarity = (w.dot(context_v) + 1.0) / 2 # Cosine similarity can be negative, mapping similarity to [0,1]

  count = 0
  for i in (-similarity).argsort():
    i = int(i)
    words.append(index2word[i])
    sim_scores.append(similarity[i])
    count += 1
    if index2word[i] == sentence[target_pos]:
      rank = count
    if count == top_k: break

  return words, sim_scores, rank

def get_results(rankings, recall_at=[1,3,5,10]):
  results = {'mrr': None, 'recalls': None}
  recalls = [metrics.recall_at_k(rankings, k) for k in recall_at]
  results['mrr'] = metrics.mean_reciprocal_rank(rankings)
  results['recalls'] = dict(zip(recall_at, recalls))
  return results


def test(path, model_reader, top_k, recall_at, gpu):
  w = model_reader.w
  word2index = model_reader.word2index
  index2word = model_reader.index2word
  model = model_reader.model

  rankings = []
  with open(path, 'r') as f:
    reader = csv.DictReader(f)
    for row in tqdm(reader, ascii=True, desc=path):
      opinion_pos, opinion, sentence = int(row['opinion_pos']), row['opinion'], row['sentence']
      score = float(row['score']) if len(row['score'].strip()) > 0 else 0.0
      if model_reader.params['model_type'] == 'c2v':
        words, sim_scores, rank = c2v_predict_top_k(sentence, opinion_pos, w, word2index, index2word, model, top_k)
      else:
        words, sim_scores, rank = sc2v_predict_top_k(sentence, [score], opinion_pos, w, word2index, index2word, model, top_k)
      rankings.append(rank)

  results = get_results(rankings, recall_at)
  return results


def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('--input', '-i', default='data/text_completion/test.csv', help='Input data file')
  parser.add_argument('--gpu', '-g', default=-1, type=int, help='GPU device ID')
  parser.add_argument('--model', '-m', default='result/model.params', help='Model info filename')
  parser.add_argument('--output', '-o', default='result', help='Output result directory')
  parser.add_argument('--top_k', '-k', default=100)
  parser.add_argument('-r', '--recall_at', default='1,3,5,10,20,30,50,100')
  args = parser.parse_args()
  print('')
  return args

def main():
  args = parse_arguments()
  top_k = args.top_k
  recall_at = [int(k) for k in args.recall_at.split(',')]
  model_reader = ModelReader(args.model, args.gpu)
  results = test(args.input, model_reader, top_k, recall_at, args.gpu)
  print(results)

if __name__ == '__main__':
  main()
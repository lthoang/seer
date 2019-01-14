from nltk.translate.bleu_score import sentence_bleu
from itertools import combinations
from bleu import compute_bleu
import numpy as np
import math

def mean_reciprocal_rank(rs):
  return np.mean([1. / (r) if r > 0 else 0. for r in rs]) if len(rs) > 0 else 0

def recall_at_k(rs, k=10):
  return len([r for r in rs if (r > 0 and r <= k)]) / len(rs) if len(rs) > 0 else 0

def ms(x):
  '''Mean Square'''
  return (x ** 2).mean()

def mse(x, y):
  '''Mean square error'''
  return ms(x - y)

def rmse(x, y):
  '''Root mean square error'''
  return np.sqrt(mse(x,y))

def bleu(references, hypotheses):
  '''
  Compute BLEU score for all reviews pairs.
  '''
  results = []
  for reference, hypothesis in zip(references, hypotheses):
    results.append(compute_bleu([[reference.split()]], [hypothesis.split()]))
  return results

def jaccard_similarity(x, y):
  return 1. * len(set.intersection(set(x), set(y))) / (len(set(x)) + len(set(y)))

def coherence(T):
  n = len(T)
  return sum([2 * jaccard_similarity(T[i], T[i+1]) for i in range(n - 1)]) / (n - 1)

def pairs_coherence(T):
  n = len(T)
  if n == 1:
    return 1.
  if n == 0:
    return 0.
  r = 2
  c = math.factorial(n) / (math.factorial(r) * math.factorial(n - r))
  return sum([2 * jaccard_similarity(si, sj) for si,sj in combinations(T, r)]) / c

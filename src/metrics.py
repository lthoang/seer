from nltk.translate.bleu_score import sentence_bleu
import numpy as np
from bleu import compute_bleu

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

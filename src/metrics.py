import numpy as np

def mean_reciprocal_rank(rs):
  return np.mean([1. / (r) if r > 0 else 0. for r in rs]) if len(rs) > 0 else 0

def recall_at_k(rs, k=10):
  return len([r for r in rs if (r > 0 and r <= k)]) / len(rs) if len(rs) > 0 else 0

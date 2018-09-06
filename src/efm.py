import os
import sys
import argparse
import numpy as np
from math import exp
from util import load_dict
from defs import *

np.seterr(divide='ignore', invalid='ignore')

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data/', help='Input directory')
  parser.add_argument('-o', '--out', type=str, default='dist/efm_result', help='Ouput directory')
  parser.add_argument('-r', '--rating_scale', type=int, default=5, help='Five star rating scale will have N = 5')
  parser.add_argument('-n', '--num_of_iteration', type=int, default=50, help='Number of training iterations')
  parser.add_argument('-f', '--num_of_factor', type=int, default=10, help='Number of factors')
  parser.add_argument('-e', '--num_of_explicit', type=int, default=5, help='Number of explicit')
  parser.add_argument('-lx', '--lambdax', type=float, default=1)
  parser.add_argument('-ly', '--lambday', type=float, default=1)
  parser.add_argument('-lu', '--lambdau', type=float, default=.01)
  parser.add_argument('-lh', '--lambdah', type=float, default=.01)
  parser.add_argument('-lv', '--lambdav', type=float, default=.01)
  parser.add_argument('--alpha', type=float, default=0.002)
  return parser.parse_args()

def get_matrices(path, user2index, item2index, aspect2index, N=5):
  n_user = max(user2index.values()) + 1
  n_item = max(item2index.values()) + 1
  # user item rating matrix
  A = np.zeros((n_user, n_item))
  aspects_count_by_user = {}
  aspects_sentiment_by_item = {}
  with open(path, 'r') as f:
    dataFlag = False
    for line in f:
      if line.startswith("@DATA"):
        dataFlag = True
        continue
      if dataFlag:
        data_line = line.split(',')
        user_id = int(data_line[0])
        item_id = int(data_line[1])
        overall = float(data_line[2])
        A[user_id, item_id] = overall
        aspect_sentiments = data_line[3].split(' ')
        for aspect_sentiment in aspect_sentiments:
          aspect, sentiment = aspect_sentiment.split(':')
          sentiment = int(sentiment)
          count = abs(sentiment)
          if user_id not in aspects_count_by_user:
            aspects_count_by_user[user_id] = {}
          if aspect not in aspects_count_by_user[user_id]:
            aspects_count_by_user[user_id][aspect] = count
          else:
            aspects_count_by_user[user_id][aspect] += count
          if item_id not in aspects_sentiment_by_item:
            aspects_sentiment_by_item[item_id] = {}
          if aspect not in aspects_sentiment_by_item[item_id]:
            aspects_sentiment_by_item[item_id][aspect] = sentiment
          else:
            aspects_sentiment_by_item[item_id][aspect] += sentiment
  X = get_user_aspect_matrix(user2index, aspect2index, aspects_count_by_user, N)
  Y = get_item_aspect_matrix(item2index, aspect2index, aspects_sentiment_by_item, N)
  return [A, X, Y]

def get_user_aspect_matrix(user2index, aspect2index, aspects_count_by_user, N):
  n_user = max(user2index.values()) + 1
  n_aspect = max(aspect2index.values()) + 1
  X = np.zeros((n_user, n_aspect))
  for user in user2index.values():
    if user not in aspects_count_by_user:
      continue
    for aspect, count in aspects_count_by_user[user].items():
      X[user, aspect2index[aspect]] = 1 + (N - 1) * (2 / (1 + exp(-count)) - 1)
  return X

def get_item_aspect_matrix(item2index, aspect2index, aspects_sentiment_by_item, N):
  n_item = max(item2index.values()) + 1
  n_aspect = max(aspect2index.values()) + 1
  Y = np.zeros((n_item, n_aspect))
  for item in item2index.values():
    if item not in aspects_sentiment_by_item:
      continue
    for aspect, sentiment in aspects_sentiment_by_item[item].items():
      Y[item, aspect2index[aspect]] = 1 + (N - 1) / (1 + exp(-sentiment))
  return Y

def get_MSE(U1, U2, H1, H2, V, A, X, Y, lambda_x, lambda_y, lambda_u, lambda_h, lambda_v):
  e1 = ((U1.dot(U2.T) + H1.dot(H2.T) - A) ** 2).mean()
  e2 = lambda_x * (((U1.dot(V.T) - X) ** 2).mean())
  e3 = lambda_y * (((U2.dot(V.T) - Y) ** 2).mean())
  e4 = lambda_u * ((U1 ** 2).mean() + (U2 ** 2).mean())
  e5 = lambda_h * ((H1 ** 2).mean() + (H2 ** 2).mean())
  e6 = lambda_v * ((V ** 2).mean())
  return e1 + e2 + e3 + e4 + e5 + e6

def train(A, X, Y, r, r_, lambda_x, lambda_y, lambda_u, lambda_h, lambda_v, T, alpha):
  m = X.shape[0]
  p = X.shape[1]
  n = Y.shape[0]
  U1 = np.random.rand(m, r)
  U2 = np.random.rand(n, r)
  V = np.random.rand(p, r)
  H1 = np.random.rand(m, r_)
  H2 = np.random.rand(n, r_)
  t = 0
  while t < T:
    t += 1
    _U1 = U1
    _U2 = U2
    _V = V
    _H1 = H1
    _H2 = H2
    E = 0
    for i in range(len(A)):
      for j in range(len(A[i])):
        if A[i, j] > 0:
          e1_ij = A[i,j] - U1[i, :].dot(U2.T[:, j]) - H1[i, :].dot(H2.T[:, j])
          E += pow(e1_ij, 2)
          for k in range(r):
            _U1[i, k] = U1[i, k] + alpha * (2 * e1_ij * U2[j, k] - 2 * lambda_u * U1[i, k])
            _U2[j, k] = U2[j, k] + alpha * (2 * e1_ij * U1[i, k] - 2 * lambda_u * U2[j, k])
            #E += lambda_u * (pow(U1[i, k], 2) + pow(U2[j, k], 2))
          for k in range(r_):
            _H1[i, k] = H1[i, k] + alpha * (2 * e1_ij * H2[j, k] - 2 * lambda_h * H1[i, k])
            _H2[j, k] = H2[j, k] + alpha * (2 * e1_ij * H1[i, k] - 2 * lambda_h * H2[j, k])
            #E += lambda_h * (pow(H1[i, k], 2) + pow(H2[j, k], 2))
    for i in range(len(X)):
      for j in range(len(X[i])):
        if X[i, j] > 0:
          e2_ij = X[i, j] - U1[i, :].dot(V.T[:, j])
          E += pow(e2_ij, 2)
          for k in range(r):
            _U1[i, k] = _U1[i, k] + alpha * (2 * e2_ij * V[j, k])
            _V[j, k] = V[j, k] + alpha * (2 * e2_ij * U1[i, k] - 2 * lambda_v * V[j, k])
            #E += lambda_v * (pow(V[j, k], 2))
    for i in range(len(Y)):
      for j in range(len(Y[i])):
        if Y[i, j] > 0:
          e3_ij = Y[i, j] - U2[i, :].dot(V.T[:, j])
          E += pow(e3_ij, 2)
          for k in range(r):
            _U2[i, k] = _U2[i, k] + alpha * (2 * e3_ij * V[j, k])
            _V[j, k] = _V[j, k] + alpha * (2 * e3_ij * U2[i, k])
    e4 = lambda_u * (np.sum(U1 ** 2) + np.sum(U2 ** 2))
    e5 = lambda_h * (np.sum(H1 ** 2) + np.sum(H2 ** 2))
    e6 = lambda_v * (np.sum(V ** 2))
    # print("E: " + str(E))
    E += e4 + e5 + e6
    # print(E)
    print('iter:', t, ', loss:', E)
    U1 = _U1
    U2 = _U2
    V = _V
    H1 = _H1
    H2 = _H2
  return [U1, U2, V, H1, H2]

def compute_rmse(X, Y):
  return np.sqrt(np.nanmean(((X - Y) ** 2)))

def get_masked(M):
  '''
  All non-zeros elements will equal to 1
  '''
  return M / M

def export_spare_matrix(M, path, sep='\t'):
  assert len(M.shape) == 2
  (d1, d2) = M.shape
  with open(path, 'w') as f:
    f.write('{}\t{}\t{}\n'.format(d1, d2, np.count_nonzero(M)))
    for i in range(d1):
      for j in range(d2):
        if M[i, j] != 0:
          f.write('{}\t{}\t{}\n'.format(i, j, M[i, j]))

def export_dense_matrix(M, path):
  assert len(M.shape) == 2
  (d1, d2) = M.shape
  with open(path, 'w') as f:
    f.write('Dimension: {} x {}\n'.format(d1,d2))
    for i in range(d1):
      f.write('[{}]\n'.format('\t'.join([str(j) for j in M[i]])))

def main(args):
  N = args.rating_scale
  train_file = os.path.join(args.indir, EFM_ARFF_FILENAME)
  test_file = os.path.join(args.indir, EFM_ARFF_TEST_FILENAME)
  user2index = load_dict(os.path.join(args.indir, USER_DICT_FILENAME))
  item2index = load_dict(os.path.join(args.indir, ITEM_DICT_FILENAME))
  aspect2index = load_dict(os.path.join(args.indir, ASPECT_DICT_FILENAME))
  [A, X, Y] = get_matrices(train_file, user2index, item2index, aspect2index, N)
  [U1, U2, V, H1, H2] = train(A, X, Y, args.num_of_factor, args.num_of_explicit, args.lambdax, args.lambday, args.lambdau, args.lambdah, args.lambdav, args.num_of_iteration, args.alpha)
  pred_ratings = U1.dot(U2.T) + H1.dot(H2.T)
  [A_t, _, _] = get_matrices(test_file, user2index, item2index, aspect2index, N)
  n_test_read = np.count_nonzero(A_t)
  print('# test read:', n_test_read)
  masked_A_t = get_masked(A_t)
  masked_pred_ratings = get_masked(pred_ratings)
  masked = masked_A_t * masked_pred_ratings
  A_t = A_t * masked
  pred_ratings = pred_ratings * masked
  rmse = compute_rmse(pred_ratings, A_t)
  n_test_predicted = np.count_nonzero(~np.isnan(A_t))
  print('# test predicted:', n_test_predicted)
  print('Root mean square error =', rmse)
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  export_spare_matrix(A, os.path.join(args.out, 'A'))
  export_spare_matrix(X, os.path.join(args.out, 'X'))
  export_spare_matrix(Y, os.path.join(args.out, 'Y'))
  export_dense_matrix(U1, os.path.join(args.out, 'U1'))
  export_dense_matrix(U2, os.path.join(args.out, 'U2'))
  export_dense_matrix(H1, os.path.join(args.out, 'H1'))
  export_dense_matrix(H2, os.path.join(args.out, 'H2'))
  export_dense_matrix(V, os.path.join(args.out, 'V'))
  with open(os.path.join(args.out, 'summary'), 'w') as f:
    f.write('n_test_read,n_test_predicted,rmse\n')
    f.write('{},{},{}\n'.format(n_test_read, n_test_predicted, rmse))
    f.write('\n')
    f.write('#\t{}\n'.format(' '.join(sys.argv)))
  print('Results are saved at directory:', args.out)

if __name__ == "__main__":
  main(parse_arguments())

from util import *
from defs import *
from metrics import ms, mse, rmse
from random_seed import set_random_seed
import os
import sys
import argparse
import numpy as np

np.seterr(divide='ignore', invalid='ignore')

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data/', help='Input directory')
  parser.add_argument('-o', '--out', type=str, default='dist/efm_result', help='Ouput directory')
  parser.add_argument('-r', '--rating_scale', type=int, default=5, help='Five star rating scale will have N = 5')
  parser.add_argument('-n', '--num_of_iteration', type=int, default=50, help='Number of training iterations')
  parser.add_argument('-f', '--num_of_factor', type=int, default=10, help='Number of factors')
  parser.add_argument('-e', '--num_of_explicit', type=int, default=10, help='Number of explicit')
  parser.add_argument('-lx', '--lambdax', type=float, default=1)
  parser.add_argument('-ly', '--lambday', type=float, default=1)
  parser.add_argument('-lu', '--lambdau', type=float, default=.01)
  parser.add_argument('-lh', '--lambdah', type=float, default=.01)
  parser.add_argument('-lv', '--lambdav', type=float, default=.01)
  parser.add_argument('-rs', '--random_seed', type=int, default=None, help='Random seed value')
  parser.add_argument('--alpha', type=float, default=0.002, help='Learning rate')
  parser.add_argument('--ranking_coefficient', type=float, default=0.85, help='Weighting scalar for ranking prediction')
  return parser.parse_args()

def get_matrices(path, user2index, item2index, aspect2index, N=5):
  n_user = max(user2index.values()) + 1
  n_item = max(item2index.values()) + 1
  # user item rating matrix
  A = np.zeros((n_user, n_item))
  aspects_count_by_user = {}
  aspects_count_by_item = {}
  aspects_sentiment_by_item = {}
  with open(path, 'r') as f:
    for line in f:
      data_line = line.split(',')
      user_id = int(data_line[0])
      item_id = int(data_line[1])
      overall = float(data_line[2])
      A[user_id, item_id] = overall
      aspect_sentiments = data_line[3].split(' ')
      for aspect_sentiment in aspect_sentiments:
        aspect, sentiment = aspect_sentiment.split(':')
        aspect = int(aspect)
        sentiment = int(sentiment)
        count = abs(sentiment)
        if user_id not in aspects_count_by_user:
          aspects_count_by_user[user_id] = {}
        if aspect not in aspects_count_by_user[user_id]:
          aspects_count_by_user[user_id][aspect] = 0
        aspects_count_by_user[user_id][aspect] += count

        if item_id not in aspects_count_by_item:
          aspects_count_by_item[item_id] = {}
        if aspect not in aspects_count_by_item[item_id]:
          aspects_count_by_item[item_id][aspect] = 0
        aspects_count_by_item[item_id][aspect] += count

        if item_id not in aspects_sentiment_by_item:
          aspects_sentiment_by_item[item_id] = {}
        if aspect not in aspects_sentiment_by_item[item_id]:
          aspects_sentiment_by_item[item_id][aspect] = 0
        aspects_sentiment_by_item[item_id][aspect] += sentiment
  X = get_user_aspect_matrix(user2index, aspect2index, aspects_count_by_user, N)
  Y = get_item_aspect_matrix(item2index, aspect2index, aspects_sentiment_by_item, aspects_count_by_item, N)
  return [A, X, Y]

def get_user_aspect_matrix(user2index, aspect2index, aspects_count_by_user, N):
  n_user = max(user2index.values()) + 1
  n_aspect = max(aspect2index.values()) + 1
  X = np.zeros((n_user, n_aspect))
  for user in user2index.values():
    if user not in aspects_count_by_user:
      continue
    for aspect, count in aspects_count_by_user[user].items():
      X[user, aspect] = frequent_score(count, N)
  return X

def get_item_aspect_matrix(item2index, aspect2index, aspects_sentiment_by_item, aspects_count_by_item, N):
  n_item = max(item2index.values()) + 1
  n_aspect = max(aspect2index.values()) + 1
  Y = np.zeros((n_item, n_aspect))
  for item in item2index.values():
    if item not in aspects_sentiment_by_item:
      continue
    for aspect, sentiment in aspects_sentiment_by_item[item].items():
      if sentiment > 0:
        sentiment_polarity = 1
      elif sentiment < 0:
        sentiment_polarity = -1
      else:
        sentiment_polarity = 0
      k = aspects_count_by_item[item][aspect]
      Y[item, aspect] = sentiment_score(k * sentiment_polarity, N)
  return Y

def get_MSE(U1, U2, H1, H2, V, A, X, Y, lambda_x, lambda_y, lambda_u, lambda_h, lambda_v):
  e1 = ((U1.dot(U2.T) + H1.dot(H2.T) - A) ** 2).mean()
  e2 = lambda_x * mse(U1.dot(V.T), X)
  e3 = lambda_y * mse(U2.dot(V.T), Y)
  e4 = lambda_u * (ms(U1) + ms(U2))
  e5 = lambda_h * (ms(H1) + ms(H2))
  e6 = lambda_v * ms(V1)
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

def get_predicted_ratings(U1, U2, H1, H2):
  return U1.dot(U2.T) + H1.dot(H2.T)

def get_predicted_ranking_scores(U1, U2, V, H1, H2, N, k=30, ranking_coefficient=0.85):
  X_ = U1.dot(V.T)
  Y_ = U2.dot(V.T)
  masked = np.argsort(-X_, axis=1)
  X_[masked >= k] = 0
  A_ = get_predicted_ratings(U1, U2, H1, H2)
  predicted_ranking_score = (ranking_coefficient / (k * N)) * X_.dot(Y_.T) + (1-ranking_coefficient) * A_
  return predicted_ranking_score

class EFMEvaluator():
  def __init__(self, index_path='./data', efm_path='./data/efm_exported_result'):
    self.user2index = load_dict(os.path.join(index_path, USER_DICT_FILENAME))
    self.item2index = load_dict(os.path.join(index_path, ITEM_DICT_FILENAME))
    self.aspect2index = load_dict(os.path.join(index_path, ASPECT_DICT_FILENAME))
    self.X = load_sparse_matrix(os.path.join(efm_path, 'X'))
    self.Y = load_sparse_matrix(os.path.join(efm_path, 'Y'))
    self.U1 = load_dense_matrix(os.path.join(efm_path, 'U1'))
    self.U2 = load_dense_matrix(os.path.join(efm_path, 'U2'))
    self.H1 = load_dense_matrix(os.path.join(efm_path, 'H1'))
    self.H2 = load_dense_matrix(os.path.join(efm_path, 'H2'))
    self.V = load_dense_matrix(os.path.join(efm_path, 'V'))

  def getEstimatedX(self):
    return self.U1.dot(self.V.T)

  def getEstimatedY(self):
    return self.U2.dot(self.V.T)

  def getPredictedUserAspectVec(self):
    estimatedX = self.getEstimatedX()
    aspectVectorByUser = {}
    for user, userId in self.user2index.items():
      aspectVectorByUser[user] = estimatedX[userId]
    return aspectVectorByUser

  def getAspectVector(self, key):
    userId = self.user2index[key[0]]
    itemId = self.item2index[key[1]]
    return self.getEstimatedX()[userId] * self.getEstimatedY()[itemId]

  def getAspectScore(self, key):
    userId = self.user2index[key[0]]
    itemId = self.item2index[key[1]]
    aspect = key[2][0:key[2].index('/')] if '/' in key[2] else key[2]
    aspectId = self.aspect2index[aspect]
    return self.getEstimatedX()[userId, aspectId] * self.getEstimatedY()[itemId, aspectId]

  def getItemAspectScore(self, key):
    estimatedY = self.getEstimatedY()
    itemId = self.item2index[key[0]]
    aspect = key[1][0:key[1].index('/')] if '/' in key[1] else key[1]
    aspectId = self.aspect2index[aspect]
    return estimatedY[itemId, aspectId]

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  if args.random_seed:
    set_random_seed(args.random_seed)
  N = args.rating_scale
  train_file = os.path.join(args.indir, UIF_TRAIN_FILENAME)
  test_file = os.path.join(args.indir, UIF_TEST_FILENAME)
  user2index = load_dict(os.path.join(args.indir, USER_DICT_FILENAME))
  item2index = load_dict(os.path.join(args.indir, ITEM_DICT_FILENAME))
  aspect2index = load_dict(os.path.join(args.indir, ASPECT_DICT_FILENAME))
  [A, X, Y] = get_matrices(train_file, user2index, item2index, aspect2index, N)
  [U1, U2, V, H1, H2] = train(A, X, Y, args.num_of_factor, args.num_of_explicit, args.lambdax, args.lambday, args.lambdau, args.lambdah, args.lambdav, args.num_of_iteration, args.alpha)
  [A_t, _, _] = get_matrices(test_file, user2index, item2index, aspect2index, N)
  n_test_read = np.count_nonzero(A_t)
  print('# test read:', n_test_read)
  pred_ratings = get_predicted_ratings(U1, U2, H1, H2)
  test_rmse = rmse(pred_ratings[A_t > 0], A_t[A_t > 0])
  print('Root mean square error =', test_rmse)
  export_spare_matrix(A, os.path.join(args.out, 'A'))
  export_spare_matrix(X, os.path.join(args.out, 'X'))
  export_spare_matrix(Y, os.path.join(args.out, 'Y'))
  export_dense_matrix(U1, os.path.join(args.out, 'U1'))
  export_dense_matrix(U2, os.path.join(args.out, 'U2'))
  export_dense_matrix(H1, os.path.join(args.out, 'H1'))
  export_dense_matrix(H2, os.path.join(args.out, 'H2'))
  export_dense_matrix(V, os.path.join(args.out, 'V'))
  with open(os.path.join(args.out, 'summary'), 'w') as f:
    f.write('n_test_read,rmse\n')
    f.write('{},{}\n'.format(n_test_read, test_rmse))
    f.write('\n')
    f.write('#\t{}\n'.format(' '.join(sys.argv)))
  print('Results are saved at directory:', args.out)

if __name__ == "__main__":
  main(parse_arguments())

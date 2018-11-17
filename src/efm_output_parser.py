import os
from tqdm import tqdm
import json
import argparse
import numpy as np
from util import load_dict, load_dense_matrix, load_sparse_matrix
from defs import *

class EfmOutputParser():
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

  def get_predicted_user_aspect_vec(self):
    estimated_X = self.getEstimatedX()
    user_aspect = {}
    for user, user_id in self.user2index.items():
      user_aspect[user] = estimated_X[user_id]
    return user_aspect

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', 'indir', type=str, default='data', help='Index directory')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  return parser.parse_args()

if __name__ == '__main__':
  args = parse_args()
  data = EfmOuputParser(args.indir, args.efm_dir)
  print(np.shape(data.getEstimatedX()))
  print(np.shape(data.getEstimatedY()))
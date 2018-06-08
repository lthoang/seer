import argparse
import collections
import numpy as np
import six
import math

import chainer
from chainer.backends import cuda
import chainer.functions as F
import chainer.initializers as I
import chainer.links as L
import chainer.optimizers as O
from chainer import reporter
from chainer import training
from chainer.training import extensions

from nn import MLP
from defs import I
# aspect, score, context2vec, predict missing opinion word

class LineIterator(chainer.dataset.Iterator):
  """
  Dataset iterator to create a batch of sequences of different length
  This iterator return a tuple of sentence, target word, and the target word's position
  """
  def __init__(self, dataset, batchsize, repeat=True):
    self.dataset = dataset
    self.batchsize = batchsize
    self.repeat = repeat
    self.epoch = 0
    self.is_new_epoch = False

  def __next__(self):
    if not self.repeat and self.epoch > 0:
      raise StopIteration

    # i = 



def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('--batchsize', '-b', type=int, default=128, help='Number of examples in each mini-batch')
  parser.add_argument('--epoch', '-e', type=int, default=10, help='Number of sweeps over the dataset to train')
  parser.add_argument('--gpu', '-g', type=int, default=-1, help='GPU ID (negative value indicates CPU)')
  parser.add_argument('--out', '-o', default='result', help='Directory to output the result')
  parser.add_argument('--resume', '-r', default='', help='Resume the training from snapshot')
  parser.add_argument('--test', action='store_true', help='Use tiny datasets for quick tests')
  parser.set_defaults(test=False)
  parser.add_argument('--unit', '-u', type=int, default=650, help='Number of units')
  parser.add_argument('--model', '-m', default='model.npz', help='Model file name to serialize')
  args = parser.parse_args()
  print('GPU: {}'.format(args.gpu))
  print('# unit: {}'.format(args.unit))
  print('# Minibatch-size: {}'.format(args.batchsize))
  print('# epoch: {}'.format(args.epoch))
  print('')
  return args

def main():
  args = parse_arguments()
  train = []
  train_aspect_scores = []
  with open('data/dataset/example/sentences_train.txt') as f:
    for line in f:
      train.append(line.strip())
  with open('data/dataset/example/aspect_scores_train.txt') as f:
    for line in f:
      train_aspect_scores.append(float(line.strip()))

  if args.test:
    train = train[:100]
    train_aspect_scores = train_aspect_scores[:100]
  # load context2vec model
  # load scores
  # 
  # Set up a neural network to train

  n_units = args.unit
  n_out = args.unit
  model = MLP(n_units, n_out)



if __name__ == '__main__':
  main()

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
from chainer import reporter, iterators, optimizers, serializers, training
from chainer.training import extensions

from nn import MLP, ContinuousBoW
from util import readline_gzip, parse_line, to_dict, to_one_hot
from context2vec.common.defs import Toks, NEGATIVE_SAMPLING_NUM
from context2vec.common.model_reader import ModelReader
from random_seed import set_random_seed
from data_loader import DataLoader

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('--batchsize', '-b', type=int, default=100, help='Number of examples in each mini-batch')
  parser.add_argument('--epoch', '-e', type=int, default=10, help='Number of sweeps over the dataset to train')
  parser.add_argument('--gpu', '-g', type=int, default=-1, help='GPU ID (negative value indicates CPU)')
  parser.add_argument('--data', '-d', default='data/dataset/example/train_with_aspect.txt.gz', help='Train data file')
  parser.add_argument('--test', '-t', default='data/dataset/example/test_with_aspect.txt.gz', help='Test data file')
  parser.add_argument('--out', '-o', default='result', help='Directory to output the result')
  parser.add_argument('--resume', '-r', default='', help='Resume the training from snapshot')
  parser.add_argument('--debug', action='store_true', help='Use tiny datasets for quick run')
  parser.add_argument('--unit', '-u', type=int, default=300, help='Number of units')
  parser.add_argument('--model', '-m', default='mlp', help='Model file name to serialize')
  parser.add_argument('--context_model', '-c', default='data/context_model/example/context2vec/train.txt.gz.model.params')
  parser.add_argument('--seed', '-s', type=int, default=1034, help='Random seed value')
  parser.add_argument('--ns_power', '-p', default=0.75, type=float, help='negative sampling power')
  args = parser.parse_args()
  print('GPU:', args.gpu)
  print('# unit:', args.unit)
  print('# Minibatch-size:', args.batchsize)
  print('# epoch:', args.epoch)
  print('Seed value:', args.seed)
  print('')
  return args

def convert(batch, device):
  center, contexts = batch
  if device >= 0:
    center = cuda.to_gpu(center)
    contexts = cuda.to_gpu(contexts)
  return center, contexts

def main():
  args = parse_arguments()
  context_model = ModelReader(args.context_model, args.gpu)
  print('Done load context model')
  set_random_seed(args.seed)
  train_loader = DataLoader(args.data, context_model)
  train = train_loader.to_language_model_input()

  if args.debug:
    train = train[:100]

  batchsize = args.batchsize
  train_iter = iterators.SerialIterator(train, batchsize)
  n_units = args.unit
  n_out = len(train_loader.opinions_dic)

  cs = [train_loader.opinion2count[w] for w in range(len(train_loader.opinion2count.keys()))]
  loss_func = L.NegativeSampling(n_out, cs, NEGATIVE_SAMPLING_NUM, args.ns_power)
  loss_func.W.data[...] = 0
  model = ContinuousBoW(len(train_loader.opinions_dic), n_units, loss_func)

  optimizer = O.Adam()
  optimizer.setup(model)
  if args.gpu >= 0:
    model.to_gpu(args.gpu)

  updater = training.updaters.StandardUpdater(train_iter, optimizer, device=args.gpu)
  trainer = training.Trainer(updater, (args.epoch, 'epoch'), out=args.out)
  trainer.extend(extensions.LogReport())
  trainer.extend(extensions.PrintReport(['epoch', 'main/loss', 'elapsed_time']))
  trainer.extend(extensions.ProgressBar())
  trainer.extend(extensions.snapshot_object(model, 'model_updater_{.updater.epoch}'))
  trainer.run()


if __name__ == '__main__':
  main()

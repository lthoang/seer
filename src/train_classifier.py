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

from nn import MLP
from util import readline_gzip, parse_line, to_dict, to_one_hot
from context2vec.common.defs import Toks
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
  parser.add_argument('--drop', type=float, default=0.0, help='Drop out ratio for every layer')
  parser.add_argument('--model', '-m', default='mlpe', help='Model name')
  parser.add_argument('--context_model', '-c', default='data/context_model/example/context2vec/train.txt.gz.model.params')
  parser.add_argument('--seed', '-s', type=int, default=1034, help='Random seed value')
  args = parser.parse_args()
  print('GPU:', args.gpu)
  print('# unit:', args.unit)
  print('# Minibatch-size:', args.batchsize)
  print('# epoch:', args.epoch)
  print('Seed value:', args.seed)
  print('Drop ratio:', args.drop)
  print('')
  return args

def main():
  args = parse_arguments()

  if args.gpu >= 0:
    cuda.check_cuda_available()
    cuda.get_device(args.gpu).use()

  context_model = ModelReader(args.context_model, args.gpu)
  print('Done load context model')
  set_random_seed(args.seed)
  train_loader = DataLoader(args.data, context_model, args.gpu)
  test_loader = DataLoader(args.test, context_model, args.gpu)
  if args.model == 'mlp1hot':
    train = train_loader.to_multiclass_classification_input()
    test = test_loader.to_multiclass_classification_input()
  else:
    train = train_loader.to_multiclass_classification_input_embedding()
    test = test_loader.to_multiclass_classification_input_embedding()

  if args.debug:
    train = train[:100]
    test = test[:100]

  batchsize = args.batchsize
  train_iter = iterators.SerialIterator(train, batchsize)
  test_iter = iterators.SerialIterator(test, batchsize, False, False)
  n_units = args.unit
  n_out = len(train_loader.opinions_dic)
  model = MLP([n_units, n_units], n_out, args.drop)

  if args.gpu >= 0:
    model.to_gpu(args.gpu)

  max_epoch = args.epoch
  model = L.Classifier(model)
  optimizer = optimizers.SGD()
  optimizer.setup(model)
  updater = training.updaters.StandardUpdater(train_iter, optimizer, device=args.gpu)
  trainer = training.Trainer(updater, (max_epoch, 'epoch'), out=args.out)
  trainer.extend(extensions.LogReport())
  trainer.extend(extensions.Evaluator(test_iter, model, device=args.gpu))
  trainer.extend(extensions.PrintReport(['epoch', 'main/loss', 'main/accuracy', 'validation/main/loss', 'validation/main/accuracy', 'elapsed_time']))
  # trainer.extend(extensions.PlotReport(['main/loss', 'validation/main/loss'], x_key='epoch', file_name='loss.png'))
  # trainer.extend(extensions.PlotReport(['main/accuracy', 'validation/main/accuracy'], x_key='epoch', file_name='accuracy.png'))
  # trainer.extend(extensions.dump_graph('main/loss'))
  trainer.extend(extensions.snapshot_object(model, 'model_epoch_{.updater.epoch}'))
  trainer.run()

if __name__ == '__main__':
  main()

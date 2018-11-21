import os
import sys
import json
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
from chainer.training import extensions, triggers
import matplotlib
matplotlib.use('Agg')

from nn import *
from util import readline_gzip, dump_json
from random_seed import set_random_seed
from data_loader import DataLoader
from defs import *
from data_iterator import *

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', default='data', help='Input directory')
  parser.add_argument('-m', '--model_file', default='model', help='Model output filename')
  parser.add_argument('-g', '--gpu', type=int, default=-1, help='GPU ID (negative value indicates CPU)')
  parser.add_argument('-u', '--unit', type=int, default=300, help='Number of units')
  parser.add_argument('-b', '--batchsize', type=int, default=100, help='Number of examples in each mini-batch')
  parser.add_argument('-e', '--epoch', type=int, default=100, help='Max number of sweeps over the dataset to train')
  parser.add_argument('-p', '--patients', type=int, default=10, help='Counts to let the early stopping trigger be patient')
  parser.add_argument('-o', '--out', default='result', help='Directory to output the result')
  parser.add_argument('-r', '--resume', default='', help='Resume the training from snapshot')
  parser.add_argument('-c', '--context', default='asc2v', choices=['c2v', 'ac2v', 'sc2v', 'asc2v', 'sc2v-mter', 'asc2v-mter', 'aoc2v', 'rasc2v', 'c2vas'])
  parser.add_argument('-t', '--trimfreq', default=0, type=int, help='minimum frequency for word in training')
  parser.add_argument('-np', '--ns_power', default=0.75, type=float, help='Negative sampling power')
  parser.add_argument('-do', '--dropout', default=0.0, type=float, help='NN dropout')
  parser.add_argument('-vf', '--vocab_file', default='vocab.dic', help='Vocabulary output filename')
  parser.add_argument('-af', '--aspect_file', default='aspects.dic', help='Aspect vocabulary output filename')
  parser.add_argument('-of', '--opinion_file', default='opinions.dic', help='Opinion vocabulary output filename')
  parser.add_argument('-ao', '--aspect_opinions_file', default='aspect_opinion.json', help='Aspect-opinion output filename')
  parser.add_argument('-rs', '--random_seed', type=int, default=1034, help='Random seed value')
  args = parser.parse_args()
  print('GPU:', args.gpu)
  print('# unit:', args.unit)
  print('# Minibatch-size:', args.batchsize)
  print('# epoch:', args.epoch)
  print('Seed value:', args.random_seed)
  print('Dropout:', args.dropout)
  print('Trimfreq:', args.trimfreq)
  print('NS power:', args.ns_power)
  print('Context:', args.context)
  print('Input directory:', args.indir)
  print('')
  return args

def convert(batch, device):
  converted = ()
  if device >= 0:
    if isinstance(batch, tuple):
      for data in batch:
        converted = converted + (cuda.to_gpu(data),)
    else:
      converted = cuda.to_gpu(batch)
  else:
    converted = batch
  return converted

def dump_vocab(filename, word2index):
  with open(filename, 'w') as f:
    for k, v in word2index.items():
      f.write('%s %d\n' % (k, v))

def export_params(args):
  with open('{}.params'.format(os.path.join(args.out, args.model_file)), 'w') as f:
    f.write('model_filename\t{}\n'.format(args.model_file))
    f.write('model_type\t{}\n'.format(args.context))
    f.write('unit\t{}\n'.format(args.unit))
    f.write('vocab_filename\t{}\n'.format(args.vocab_file))
    f.write('aspect_filename\t{}\n'.format(args.aspect_file))
    f.write('opinion_filename\t{}\n'.format(args.opinion_file))
    f.write('aspect_opinions_filename\t{}\n'.format(args.aspect_opinions_file))
    f.write('#\t{}\n'.format(' '.join(sys.argv)))

def get_dataset_iterator(args, data_loader):
  if args.context in ['c2v']:
    train_iter = SentenceDynamicIterator(data_loader, args.batchsize, True)
    val_iter = SentenceIterator(data_loader.get_validation_data(), args.batchsize, False)
  elif args.context in ['ac2v', 'sc2v', 'asc2v', 'sc2v-mter', 'asc2v-mter', 'aoc2v', 'rasc2v', 'c2vas']:
    train_iter = SentimentSentenceDynamicIterator(args, data_loader, args.batchsize, True)
    val_iter = SentimentSentenceIterator(args, data_loader.get_validation_data(), args.batchsize, False)
  return train_iter, val_iter

def get_context_model(args, data_loader):
  n_vocab = max(data_loader.word2index.values()) + 1
  n_aspect = 1 if args.context in ['sc2v', 'sc2v-mter'] else max(data_loader.aspect2index.values()) + 1
  context_word_units = args.unit
  lstm_hidden_units = IN_TO_OUT_UNITS_RATIO * args.unit
  target_word_units = IN_TO_OUT_UNITS_RATIO * args.unit
  cs = [data_loader.trimmed_word2count[w] for w in range(len(data_loader.trimmed_word2count))]
  loss_func = L.NegativeSampling(target_word_units, cs, NEGATIVE_SAMPLING_NUM, args.ns_power)
  loss_func.W.data[...] = 0
  if args.context == 'c2v':
    model = Context2Vec(args.gpu, n_vocab, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context in ['ac2v', 'sc2v', 'asc2v', 'sc2v-mter', 'asc2v-mter', 'aoc2v', 'rasc2v']:
    model = AspectSentiContext2Vec(args.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  elif args.context in ['c2vas']:
    model = Context2VecAspectSenti(args.gpu, n_vocab, n_aspect, context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout)
  return model

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  if args.gpu >= 0:
    cuda.check_cuda_available()
    cuda.get_device(args.gpu).use()
  set_random_seed(args.random_seed, (args.gpu,))
  export_params(args)
  src_aspect_score = SOURCE_ASPECT_SCORE[args.context] if args.context in SOURCE_ASPECT_SCORE else 'aspect_score_efm'
  data_loader = DataLoader(args, src_aspect_score)
  dump_vocab(os.path.join(args.out, args.vocab_file), data_loader.word2index)
  dump_vocab(os.path.join(args.out, args.aspect_file), data_loader.aspect2index)
  dump_vocab(os.path.join(args.out, args.opinion_file), data_loader.opinion2index)
  dump_json(data_loader.get_aspect_opinions(), os.path.join(args.out, args.aspect_opinions_file))

  train_iter, val_iter = get_dataset_iterator(args, data_loader)

  model = get_context_model(args, data_loader)

  optimizer = O.Adam()
  optimizer.setup(model)
  if args.gpu >= 0:
    model.to_gpu(args.gpu)

  updater = training.updaters.StandardUpdater(train_iter, optimizer, converter=convert, device=args.gpu)
  early_stop = triggers.EarlyStoppingTrigger(monitor='validation/main/loss', patients=args.patients, max_trigger=(args.epoch, 'epoch'))
  trainer = training.Trainer(updater, stop_trigger=early_stop, out=args.out)
  trainer.extend(extensions.Evaluator(val_iter, model, converter=convert, device=args.gpu))
  trainer.extend(extensions.LogReport())
  trainer.extend(extensions.PrintReport(['epoch', 'main/loss', 'validation/main/loss', 'elapsed_time']))
  trainer.extend(extensions.PlotReport(['main/loss', 'validation/main/loss'], x_key='epoch', file_name='loss.png'))
  trainer.extend(extensions.ProgressBar())
  trainer.extend(extensions.snapshot_object(model, args.model_file), trigger=triggers.MinValueTrigger('validation/main/loss'))
  trainer.run()

if __name__ == '__main__':
  main(parse_arguments())

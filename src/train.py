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
from chainer.training import extensions

from nn import Context2Vec
from util import readline_gzip
from random_seed import set_random_seed
from data_loader import DataLoader
from defs import NEGATIVE_SAMPLING_NUM, IN_TO_OUT_UNITS_RATIO

class SentenceByLengthIterator(chainer.dataset.Iterator):
  def __init__(self, dataset, batchsize, repeat=True, random_seed=0):
    self.dataset = dataset
    self.batchsize = batchsize
    self._repeat = repeat
    self.sent_lengths = list(dataset.keys())
    set_random_seed(random_seed)
    self.length_order = np.random.permutation(len(self.sent_lengths)).astype(np.int32)
    self.current_length_pos = 0
    self.current_df = np.array(self.dataset[self.sent_lengths[self.length_order[self.current_length_pos]]]).astype(np.int32)
    self.df_order = np.random.permutation(len(self.current_df)).astype(np.int32)
    self.current_position = 0
    self.epoch = 0
    self.is_new_epoch = False
    self.total_data_count = sum([len(sentences) for sentences in self.dataset.values()])
    self.current_data_count = 0

  def __next__(self):
    if not self._repeat and self.epoch > 0:
      raise StopIteration

    i = self.current_position
    i_end = i + self.batchsize
    position = self.df_order[i:i_end]
    next_batch = self.current_df.take(position, 0)
    if i_end >= len(self.df_order):
      self.current_length_pos += 1
      if self.current_length_pos >= len(self.length_order):
        np.random.shuffle(self.length_order)
        self.epoch += 1
        self.is_new_epoch = True
        self.current_length_pos = 0
        self.current_data_count = 0
      else:
        self.is_new_epoch = False
        self.current_data_count += len(position)
      self.current_df = np.array(self.dataset[self.sent_lengths[self.length_order[self.current_length_pos]]]).astype(np.int32)
      self.df_order = np.random.permutation(len(self.current_df)).astype(np.int32)
      self.current_position = 0
    else:
      self.is_new_epoch = False
      self.current_position = i_end
      self.current_data_count += self.batchsize

    return next_batch

  @property
  def epoch_detail(self):
    return self.epoch + float(self.current_data_count) / self.total_data_count

  def serializer(self, serializer):
    self.current_data_count = serializer('current_position', self.current_data_count)
    self.epoch = serializer('epoch', self.epoch)
    self.is_new_epoch - serializer('is_new_epoch', self.is_new_epoch)

def convert(batch, device):
  if device >= 0:
    batch = cuda.to_gpu(batch)
  return batch

def dump_vocab(filename, word2index):
  with open(filename, 'w') as f:
    for k, v in word2index.items():
      f.write('%s %d\n' % (k, v))

def get_min_loss_validation_epoch(log_filename):
  best_epoch = None
  min_loss = 100000000
  with open(log_filename) as f:
    log = json.load(f)

    for record in log:
      if record['validation/main/loss'] < min_loss:
        min_loss = record['validation/main/loss']
        best_epoch = record['epoch']

  return best_epoch

def export_params(args):
  with open('{}.params'.format(os.path.join(args.out, args.model_prefix)), 'w') as f:
    f.write('model_prefix\t{}\n'.format(args.model_prefix))
    f.write('model_type\t{}\n'.format('context2vec'))
    f.write('deep\t{}\n'.format(args.deep))
    f.write('unit\t{}\n'.format(args.unit))
    best_epoch = get_min_loss_validation_epoch(os.path.join(args.out, 'log'))
    f.write('best_epoch\t{}\n'.format(best_epoch))
    f.write('best_model_filename\t{}_epoch_{}\n'.format(args.model_prefix, best_epoch))
    f.write('vocab_filename\t{}\n'.format(args.vocab_file))
    f.write('#\t{}\n'.format(' '.join(sys.argv)))

def get_dataset(args, data_loader):
  train = data_loader.get_train_context2vec()
  test = data_loader.get_test_context2vec()
  return train, test

def get_context_model(args, data_loader):
  context_word_units = args.unit
  lstm_hidden_units = IN_TO_OUT_UNITS_RATIO * args.unit
  target_word_units = IN_TO_OUT_UNITS_RATIO * args.unit
  cs = [data_loader.trimmed_word2count[w] for w in range(len(data_loader.trimmed_word2count))]
  loss_func = L.NegativeSampling(target_word_units, cs, NEGATIVE_SAMPLING_NUM, args.ns_power)
  loss_func.W.data[...] = 0
  model = Context2Vec(args.deep, args.gpu, len(data_loader.word2index), context_word_units, lstm_hidden_units, target_word_units, loss_func, True, args.dropout, args.random_seed)
  return model

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('--indir', '-i', default='data/text_completion', help='Input directory')
  parser.add_argument('--trimfreq', '-tf', default=0, type=int, help='minimum frequency for word in training')
  parser.add_argument('--ns_power', '-p', default=0.75, type=float, help='Negative sampling power')
  parser.add_argument('--dropout', '-do', default=0.0, type=float, help='NN dropout')
  parser.add_argument('--vocab_file', '-v', default='vocab.dic', help='Vocabulary output filename')
  parser.add_argument('--model_prefix', '-m', default='model', help='Model output prefix filename')
  parser.add_argument('--gpu', '-g', type=int, default=-1, help='GPU ID (negative value indicates CPU)')
  parser.add_argument('--unit', '-u', type=int, default=300, help='Number of units')
  parser.add_argument('--batchsize', '-b', type=int, default=100, help='Number of examples in each mini-batch')
  parser.add_argument('--epoch', '-e', type=int, default=10, help='Number of sweeps over the dataset to train')
  parser.add_argument('--out', '-o', default='result', help='Directory to output the result')
  parser.add_argument('--resume', '-r', default='', help='Resume the training from snapshot')
  parser.add_argument('--debug', action='store_true', help='Use tiny datasets for quick run')
  parser.add_argument('--context', '-c', default='sc2v', choices=['c2v', 'sc2v'])
  parser.add_argument('--deep', '-deep', default=True, help='Use deep NN architecture')
  parser.add_argument('--random_seed', '-rs', type=int, default=1034, help='Random seed value')
  args = parser.parse_args()
  print('GPU:', args.gpu)
  print('# unit:', args.unit)
  print('# Minibatch-size:', args.batchsize)
  print('# epoch:', args.epoch)
  print('Seed value:', args.random_seed)
  print('Deep:', args.deep)
  print('Dropout:', args.dropout)
  print('Trimfreq:', args.trimfreq)
  print('NS power:', args.ns_power)
  print('Context:', args.context)
  print('Input directory:', args.indir)
  print('')
  return args

def main():
  args = parse_arguments()
  set_random_seed(args.random_seed)

  if args.gpu >= 0:
    cuda.check_cuda_available()
    cuda.get_device(args.gpu).use()

  data_loader = DataLoader(args.indir, args.trimfreq, args.gpu)
  train, test = get_dataset(args, data_loader)

  train_iter = SentenceByLengthIterator(train, args.batchsize, True, args.random_seed)
  test_iter = SentenceByLengthIterator(test, args.batchsize, False)

  model = get_context_model(args, data_loader)

  optimizer = O.Adam()
  optimizer.setup(model)
  if args.gpu >= 0:
    model.to_gpu(args.gpu)

  updater = training.updaters.StandardUpdater(train_iter, optimizer, converter=convert, device=args.gpu)
  trainer = training.Trainer(updater, (args.epoch, 'epoch'), out=args.out)
  trainer.extend(extensions.Evaluator(test_iter, model, converter=convert, device=args.gpu))
  trainer.extend(extensions.LogReport())
  trainer.extend(extensions.PrintReport(['epoch', 'main/loss', 'validation/main/loss', 'elapsed_time']))
  trainer.extend(extensions.ProgressBar())
  trainer.extend(extensions.snapshot_object(model, args.model_prefix + '_epoch_{.updater.epoch}'))
  trainer.run()

  vocab_file = os.path.join(args.out, args.vocab_file)
  dump_vocab(vocab_file, data_loader.word2index)
  export_params(args)

if __name__ == '__main__':
  main()

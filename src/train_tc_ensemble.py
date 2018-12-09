from defs import *
from random_seed import set_random_seed
from train import main as train_tc
from types import SimpleNamespace
import os
import json
import argparse
import shutil

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-n', '--num_of_attempt', type=int, default=5, help='Number of attempt')
  parser.add_argument('-i', '--indir', default='data', help='Input directory')
  parser.add_argument('-g', '--gpu', type=int, default=-1, help='GPU ID (negative value indicates CPU)')
  parser.add_argument('-u', '--unit', type=int, default=300, help='Number of units')
  parser.add_argument('-b', '--batchsize', type=int, default=32, help='Number of examples in each mini-batch')
  parser.add_argument('-e', '--epoch', type=int, default=100, help='Max number of sweeps over the dataset to train')
  parser.add_argument('-p', '--patients', type=int, default=10, help='Counts to let the early stopping trigger be patient')
  parser.add_argument('-o', '--out', default='result', help='Directory to output the result')
  parser.add_argument('-r', '--resume', default='', help='Resume the training from snapshot')
  parser.add_argument('-m', '--model', default='result/model.params', help='Model output params file (for resume training only)')
  parser.add_argument('-c', '--context', default='asc2v', choices=['c2v', 'ac2v', 'sc2v', 'asc2v', 'uiasc2v', 'sc2v-mter', 'asc2v-mter', 'aoc2v', 'rasc2v', 'c2vas'])
  parser.add_argument('-t', '--trimfreq', default=0, type=int, help='minimum frequency for word in training')
  parser.add_argument('-lr', '--learning_rate', type=float, default=0.001, help='Initial learning rate for RMSprop')
  parser.add_argument('-mr', '--min_learning_rate', type=float, default=0.00001, help='Initial learning rate for RMSprop')
  parser.add_argument('-sl', '--schedule_lr', action='store_true', help='Scheduling learning rate')
  parser.add_argument('-cl', '--custom_lr', action='store_true', help='Custom adaptive learning rate')
  parser.add_argument('-cr', '--cyclical_lr', action='store_true', help='Cyclical learning rate')
  parser.add_argument('-ss', '--stepsize', type=int, default=100, help='Cyclical learning rate')
  parser.add_argument('-lr_reduce', '--lr_reduce', type=float, default=0.1, help='Custom adaptive learning rate reduce factor')
  parser.add_argument('-lr_increase', '--lr_increase', type=float, default=0.1, help='Custom adaptive learning rate increase factor')
  parser.add_argument('-gc', '--grad_clip', default=None, type=float, help='if specified, clip l2 of the gradient to this value')
  parser.add_argument('-np', '--ns_power', default=0.75, type=float, help='Negative sampling power')
  parser.add_argument('-do', '--dropout', default=0.0, type=float, help='NN dropout')
  parser.add_argument('-rs', '--random_seed', type=int, default=None, help='Random seed value')
  parser.add_argument('-opt', '--optimizer', default='adam', choices=['adam', 'rmsprop', 'smorms3', 'rmspropgraves'], help='Optimizer')
  parser.add_argument('--amsgrad', action='store_true', help='Whether to use AMSGrad variant of Adam')
  args = parser.parse_args()
  return args

def main(args):
  if args.random_seed:
    set_random_seed(args.random_seed, (args.gpu,))
  args = SimpleNamespace(**args.__dict__)
  args.random_seed = None # for not to reset random seed
  attemptsArgs = []
  for i in range(1, args.num_of_attempt + 1):
    current_args = SimpleNamespace(**args.__dict__)
    current_args.out = os.path.join(current_args.out, 'attempt_{}'.format(i))
    attemptsArgs.append(current_args)
    train_tc(current_args)

  bestArgs = None
  best_train_loss = 10e8
  for attemptArgs in attemptsArgs:
    log_file = os.path.join(attemptArgs.out, LOG_FILENAME)
    with open(log_file) as f:
      log = json.load(f)
      val_losses = [ep['validation/main/loss'] for ep in log]
      train_losses = [ep['main/loss'] for ep in log]
      current_best_epoch = val_losses.index(min(val_losses))
      if best_train_loss > train_losses[current_best_epoch]:
        best_train_loss = train_losses[current_best_epoch]
        bestArgs = attemptArgs

  print('Best args:', bestArgs)
  print('Best loss:', best_train_loss)
  src_files = os.listdir(bestArgs.out)
  for file_name in src_files:
    full_file_name = os.path.join(bestArgs.out, file_name)
    if (os.path.isfile(full_file_name)):
      shutil.copy(full_file_name, args.out)


if __name__ == '__main__':
  main(parse_arguments())
import sys
import re
import six
import traceback
import argparse
from nltk.tokenize import word_tokenize
from chainer.backends import cuda
import numpy as np
from nltk.tokenize import word_tokenize
from model_reader import ModelReader
from eval_text_completion import predict_top_k
from util import to_one_hot
from defs import Toks

class ParseException(Exception):
  def __init__(self, str):
    super(ParseException, self).__init__(str)

opinion_exp = re.compile(r"(.*)\[(.*)\](.*)")
aspect_exp = re.compile(r"(.*)<(.*)>(.*)")
parans_exp = re.compile(r"[\[<](.*?)[>|\]]")

syntax = "Usage: <score> <sentence>. Ex: 3.8 the phone has [great] sound <quality>"

def parse_line(line):
  score = float(line[:line.find(' ')])
  sentence = line[line.find(' ')+1:].strip()
  opinion_pos = None
  aspect_pos = None
  opinion = None
  aspect = None
  opinion_segments = opinion_exp.match(sentence)
  if opinion_segments is not None:
    opinion_pos = len(word_tokenize(re.sub(parans_exp, r"\1", opinion_segments.group(1))))
    opinion = opinion_segments.group(2)
  aspect_segments = aspect_exp.match(sentence)
  if aspect_segments is not None:
    aspect_pos = len(word_tokenize(re.sub(parans_exp, r"\1", aspect_segments.group(1))))
    aspect = aspect_segments.group(2)
  tokens = word_tokenize(re.sub(parans_exp, r"\1", sentence))
  sentence_len = len(tokens)
  sentence = ' '.join(tokens)
  return sentence, sentence_len, score, opinion_pos, opinion, aspect_pos, aspect

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-g', '--gpu', default=-1, type=int, help='GPU device ID')
  parser.add_argument('-m', '--model', default='result/model.params', help='Model info filename')
  parser.add_argument('-k', '--top_k', type=int, default=5)
  args = parser.parse_args()
  print('')
  return args

def main():
  args = parse_arguments()
  if args.gpu >= 0:
    cuda.check_cuda_available()
    cuda.get_device(args.gpu).use()
  xp = cuda.cupy if args.gpu >= 0 else np

  top_k = args.top_k

  model_reader = ModelReader(args.model, args.gpu)
  w = model_reader.w
  word2index = model_reader.word2index
  index2word = model_reader.index2word
  aspect2index = model_reader.aspect2index
  opinion2index = model_reader.opinion2index
  model = model_reader.model
  candidate2wordindex = {o: word2index[o] for o in opinion2index.keys() if o in word2index}
  w_opion2index = xp.array([w[i] for i in candidate2wordindex.values()], dtype=xp.float32)
  index2candidate = {k: v for k, v in enumerate(candidate2wordindex.keys())}

  while True:
    try:
      line = six.moves.input('>> ')
      sentence, sentence_len, score, opinion_pos, opinion, aspect_pos, aspect = parse_line(line)
      if opinion == None or aspect == None:
        raise ParseException("Can't find opinion or aspect in the sentence")
      target_words = [opinion]
      sentence_v = [word2index[word] if word in word2index else Toks.UNK for word in sentence.strip().split()]
      if model_reader.params['model_type'] in ['c2v']:
        words, sim_scores, rank = predict_top_k((sentence_v, opinion_pos), target_words, w_opion2index, index2candidate, model, top_k)
      elif model_reader.params['model_type'] in ['ac2v', 'sc2v', 'asc2v', 'aoc2v', 'rasc2v', 'c2vas']:
        aspect_id = aspect2index[row['aspect']] if row['aspect'] in aspect2index else aspect2index['<UNK>']
        if rating_as_sentiment:
          score = float(row['overall'])
        else:
          score = float(row['score']) if len(row['score'].strip()) > 0 else 0.0
        if model_reader.params['model_type'] == 'ac2v':
          aspect_v = to_one_hot(aspect_id, n_aspect)
        elif model_reader.params['model_type'] == 'sc2v':
          aspect_v = [score]
        elif model_reader.params['model_type'] in ['asc2v', 'aoc2v', 'c2vas']:
          aspect_v = to_one_hot(aspect_id, n_aspect, score)
        elif model_reader.params['model_type'] == 'rasc2v':
          aspect_v = to_one_hot(np.random.choice(n_aspect), n_aspect, np.random.random(1).astype(np.float32) * 4 + 1) # score range from 1 to 5
        words, sim_scores, rank = predict_top_k((sentence_v, opinion_pos, aspect_v), target_words, w_opion2index, index2candidate, model, top_k)
      print(words)
    except EOFError: break
    except ParseException as e:
      print('ParseExcepption: {}'.format(e))
    except Exception:
      exc_type, exc_value, exc_traceback = sys.exc_info()
      print("*** print_tb:")
      traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
      print( "*** print_exception:")
      traceback.print_exception(exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)

if __name__ == '__main__':
  main()
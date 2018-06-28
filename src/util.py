import gzip
import re
import numpy as np
from collections import Counter
from nltk.tokenize import word_tokenize


OPINION_EXP = re.compile(r'(.*)<o>(.*?)</o>(.*)')
ASPECT_EXP = re.compile(r'(.*)<f>(.*?)</f>(.*)')
TAGGED_EXP = re.compile(r'<\w>(.*?)</\w>')
TARGET_EXP = re.compile(r'\[.*\]')

def readline_gzip(path):
  with gzip.open(path, 'rt') as f:
    for line in f:
      yield line

def readline(path):
  with open(path, 'r') as f:
    for line in f:
      yield line

def unique(sequence):
  '''
  Returns a unique list preserve the order of original list
  '''
  seen = set()
  return [x for x in sequence if not (x in seen or seen.add(x))]

def to_dict(values):
  value2index = {}
  for i, item in enumerate(unique(values)):
    value2index[item] = i
  return value2index

def save_dict(values, path):
  value2index = {}
  with open(path, 'w') as f:
    for i, item in enumerate(unique(values)):
      value2index[item] = i
      f.write('%s %d\n' % (item, i))
  return value2index

def load_dict(path, sep=' '):
  dic = {}
  with open(path, 'r') as f:
    for line in f:
      [item, index] = line.strip().split(sep)
      dic[item] = int(index)
  return dic

def save_count(values, path):
  counts = Counter()
  for v in values:
    counts[v] += 1
  with open(path, 'w') as f:
    for w, count in counts.most_common():
      f.write('%s %d\n' % (w, count))
  return counts

def load_count(path, sep=' '):
  counts = Counter()
  with open(path, 'r') as f:
    for line in f:
      [w, count] = line.strip().split(sep)
      counts[w] = int(count)
  return counts

def reverse_key(key_value):
  return {v:k for k, v in key_value.items()}

def parse_sentence(sentence):
  opinion_pos = None
  aspect_pos = None
  opinion = None
  aspect = None

  opinion_segments = OPINION_EXP.match(sentence)
  if opinion_segments is not None:
    opinion_pos = len(word_tokenize(re.sub(TAGGED_EXP, r"\1", opinion_segments.group(1))))
    opinion = opinion_segments.group(2)
  aspect_segments = ASPECT_EXP.match(sentence)
  if aspect_segments is not None:
    aspect_pos = len(word_tokenize(re.sub(TAGGED_EXP, r"\1", aspect_segments.group(1))))
    aspect = aspect_segments.group(2)
  tokens = word_tokenize(re.sub(TAGGED_EXP, r"\1", sentence))
  sentence_len = len(tokens)
  sentence = ' '.join(tokens)
  return sentence, sentence_len, opinion_pos, opinion, aspect_pos, aspect

def to_one_hot(idx, size):
  one_hot = np.zeros(size).astype(np.float32)
  one_hot[int(float(idx))] = 1
  return one_hot
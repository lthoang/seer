import gzip
import re
import numpy as np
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
      tokens = line.strip().split(sep)
      dic[tokens[0]] = tokens[1]
  return dic

def reverse_key(key_value):
  return {v:k for k, v in key_value.items()}

def parse_sentence(sentence):
  target_pos = None
  target_word = None
  sentence = sentence.strip()
  segments = OPINION_EXP.match(sentence)
  if segments is not None:
    seg_left = re.sub(TAGGED_EXP, r"\1", segments.group(1))
    target_word = segments.group(2)
    seg_right = re.sub(TAGGED_EXP, r"\1", segments.group(3))
    words_left = word_tokenize(seg_left)
    words_right = word_tokenize(seg_right)
    words = words_left + [target_word] + words_right
    target_pos = len(words_left)
    sentence = [word.lower() for word in words]
  else:
    sentence = sentence.split()
    for i, word in enumerate(sentence):
      if TARGET_EXP.match(word) != None:
        target_pos = i
        if word == '[]':
          word = None
        else:
          word = word[1:-1]
          target_word = word
        sentence[i] = word
  return sentence, target_pos, target_word

def parse_line(line):
  opinion_pos = None
  aspect_pos = None
  opinion = None
  aspect = None

  # get score
  score = float(line.split()[0])
  sentence = line.lower().split()[1:]
  for i, word in enumerate(sentence):
    opinion_segments = OPINION_EXP.match(word)
    aspect_segments = ASPECT_EXP.match(word)
    if opinion_segments is not None:
      opinion_pos = i
      opinion = opinion_segments.group(2)
      sentence[i] = opinion
    elif aspect_segments is not None:
      aspect_pos = i
      aspect = aspect_segments.group(2)
      sentence[i] = aspect
  return sentence, opinion_pos, opinion, aspect_pos, aspect, score

def to_one_hot(idx, size):
  one_hot = np.zeros(size).astype(np.float32)
  one_hot[int(float(idx))] = 1
  return one_hot
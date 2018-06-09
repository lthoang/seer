import numpy as np
import random
import os
import gzip

n_vocab = 300
n_opinion = 20
n_aspect = 20
n_sentences = 10000
sent_len = 30
train_ratio = .8

output_dir = 'data/dataset/example'
train_filename = 'train.txt.gz'
test_filename = 'test.txt.gz'
train_with_aspect_filename = 'train_with_aspect.txt.gz'
test_with_aspect_filename = 'test_with_aspect.txt.gz'

np.random.seed(0)
sequences = np.random.randint(n_opinion + n_aspect, n_vocab, size=(n_sentences, sent_len))
def gen_sent(seq=[5,6,7,8,9], opinion=1, aspect=3, i_opinion=2, i_aspect=4):
  sent = [str(i) for i in seq]
  sent[i_opinion] = '<o>{}</o>'.format(opinion)
  sent[i_aspect] = '<f>{}</f>'.format(aspect)
  return ' '.join(sent)

sentences = []
for seq in sequences:
  [i_opinion, i_aspect] = random.sample(range(0, sent_len), 2)
  opinion = np.random.randint(n_opinion)
  aspect = np.random.randint(n_opinion, n_opinion + n_aspect)
  sentence = gen_sent(seq, opinion, aspect, i_opinion, i_aspect)
  sentences.append(sentence)

aspect_scores = np.random.uniform(1.0, 3.5, n_sentences)

n_train = int(float(train_ratio * n_sentences))

with gzip.open(os.path.join(output_dir, train_filename), 'wt') as f:
  for sentence in sentences[:n_train]:
    f.write(sentence + '\n')

with gzip.open(os.path.join(output_dir, test_filename), 'wt') as f:
  for sentence in sentences[n_train:]:
    f.write(sentence + '\n')

with gzip.open(os.path.join(output_dir, train_with_aspect_filename), 'wt') as f:
  for score, sentence in zip(aspect_scores[:n_train], sentences[:n_train]):
    f.write(str(score) + ' ' + sentence + '\n')

with gzip.open(os.path.join(output_dir, test_with_aspect_filename), 'wt') as f:
  for score, sentence in zip(aspect_scores[n_train:], sentences[n_train:]):
    f.write(str(score) + ' ' + sentence + '\n')
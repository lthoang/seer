import argparse
import re
import os
import gzip
from itertools import groupby
import random
import pandas as pd

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-pos', '--positive_file', type=str, default='./dist/data/input.pos.txt.gz')
  parser.add_argument('-neg', '--negative_file', type=str, default='./dist/data/input.neg.txt.gz')
  parser.add_argument('-o', '--output_dir', type=str, default='./dist/data/sentences', help='Ouput directory')
  parser.add_argument('-r', '--split_ratio', type=str, default='.8,.1,.1', help="Train/val/test set split ratios. Default: 0.8, 0.1, 0.1")
  parser.add_argument('-t', '--task', type=str, default="all", help="Task to execute (including [pre, split, all])")
  parser.add_argument('-rs', '--random_seed', type=int, default=1034, help='Random seed value (default=1034)')
  return parser.parse_args()

def parse(path):
  with gzip.open(path, 'rt') as g:
    for l in g:
      yield l

def makedirs(path):
  if not os.path.exists(path):
    os.makedirs(path)

def marking_opinion_and_feature(sentence, opinion, feature):
  sentence = re.sub(re.compile("(^| )({})".format(opinion)), r"\1<o>\2</o>", sentence, 1)
  sentence = re.sub(re.compile("(^| )({})".format(feature)), r"\1<f>\2</f>", sentence, 1)
  sentence = re.sub(re.compile("<o>{}</o>".format(opinion)), "<o>{}</o>".format("-".join(opinion.split(" "))), sentence)
  sentence = re.sub(re.compile("<f>{}</f>".format(feature)), "<f>{}</f>".format("-".join(feature.split(" "))), sentence)
  sentence = re.sub(r"(<\w+?>[ \w]+)(</\w+?>)([-\w]+)", r"\1\3\2", sentence) # expand tags to mark compeleted word. Ex: <o>will</o>ing => <o>willing</o>
  return sentence

def preprocess_data(input_file, output_dir):
  print("Preprocessing data from file", input_file)
  makedirs(output_dir)
  output_file_name = os.path.join(output_dir, os.path.basename(os.path.splitext(input_file)[0]) + ".sentences.gz")
  output_file = gzip.open(output_file_name, "wt")
  current_f = ""
  current_o = ""
  for line in parse(input_file):
    s = line.split("\t")
    if s[0] == "f":
      current_f = s[2].strip()
    elif s[0] == "o":
      current_o = s[3].strip()
    elif s[0] in "c":
      sentence = re.sub(r"\(\d+\)$", "", s[-1]).strip() + "\n"
      sentence = marking_opinion_and_feature(sentence, current_o, current_f)
      output_file.write(sentence)
  output_file.close()
  print("Done preprocessing {}. Result saved at {}".format(input_file, output_file_name))
  return output_file_name

def get_opinions_and_sentences(path):
  opinions = []
  opinions_sentences = []
  for line in parse(path):
    opinion = re.findall(r"<o>(.+?)</o>", line)[0]
    if opinion not in opinions:
      opinions_sentences.append([])
      opinions.append(opinion)
    opinions_sentences[opinions.index(opinion)].append(line)
  return opinions, opinions_sentences 

def writeln_to_files(line, *files):
  for f in files:
    f.write(line)
    if not line.endswith('\n'):
      f.write('\n')

def split_data_to_files(opinions, opinions_sentences, intersect_opinions, train_ratio=0.8, validation_ratio=0.1, test_ratio=0.1, output_prefix="data", profile="pos", rand_seed=1034):
  splitted_file_name_pattern = output_prefix + "_{}_{}.gz"
  train_file = gzip.open(splitted_file_name_pattern.format(profile, "train"), "wt")
  val_file = gzip.open(splitted_file_name_pattern.format(profile, "val"), "wt")
  test_file = gzip.open(splitted_file_name_pattern.format(profile, "test"), "wt")
  filtered_file = gzip.open(splitted_file_name_pattern.format(profile, "filtered"), "wt")
  count_file = open(output_prefix + "_{}_count".format(profile), "w")
  opinions_file = open(output_prefix + "_{}_opinions".format(profile), "w")
  filtered_opinions_file = open(output_prefix + "_{}_filtered_opinions".format(profile), "w")
  filtered_opinions_count = 0
  filtered_sentences_count = 0
  for i, sentences in enumerate(opinions_sentences):
    writeln_to_files(opinions[i], opinions_file)
    l = len(sentences)
    test_count = int(test_ratio * l)
    val_count = int(validation_ratio * l)
    train_count = l - val_count - test_count
    if train_count > 0 and opinions[i] in intersect_opinions:
      random.seed(1034)
      random.shuffle(sentences)
      count_file.write("{} {} {} {}\n".format(opinions[i], train_count, val_count, test_count))
      for j in range(0, test_count):
        writeln_to_files(sentences[j], test_file)
      for j in range(test_count, test_count + val_count):
        writeln_to_files(sentences[j], val_file)
      for j in range(test_count + val_count, l):
        writeln_to_files(sentences[j], train_file)
    else:
      writeln_to_files(opinions[i], filtered_opinions_file)
      filtered_opinions_count += 1
      filtered_sentences_count += l
      for sentence in sentences:
        writeln_to_files(sentence, filtered_file)
  
  # close all opened resouces
  train_file.close()
  val_file.close()
  test_file.close()
  filtered_file.close()
  count_file.close()
  return filtered_opinions_count, filtered_sentences_count

def split_dataset(positive_file, negative_file, output_dir, train_ratio=0.8, validation_ratio=0.1, test_ratio=0.1, rand_seed=1034):
  print("Splitting datasets [{}, {}] into: train({}), validation({}), test({})".format(positive_file, negative_file, train_ratio, validation_ratio, test_ratio))
  output_prefix = os.path.join(output_dir, "data")

  info_file = open(output_prefix + "_info", "w")
  neg_opinions, neg_opinions_sentences = get_opinions_and_sentences(negative_file)
  writeln_to_files("Negative file: {}".format(positive_file), info_file)
  writeln_to_files("Total neg opinions: {}".format(len(neg_opinions)), info_file)
  neg_sentences = [item for sublist in neg_opinions_sentences for item in sublist]
  writeln_to_files("Total neg sentences: {}".format(len(neg_sentences)), info_file)

  pos_opinions, pos_opinions_sentences = get_opinions_and_sentences(positive_file)
  writeln_to_files("Positive file: {}".format(positive_file), info_file)
  writeln_to_files("Total pos opinions: {}".format(len(pos_opinions)), info_file)
  pos_sentences = [item for sublist in pos_opinions_sentences for item in sublist]
  writeln_to_files("Total pos sentences: {}".format(len(pos_sentences)), info_file)


  intersect_opinions = set(pos_opinions).intersection(neg_opinions)
  writeln_to_files("Total common opinions: {}".format(len(intersect_opinions)), info_file)

  filtered_opinions_count, filtered_sentences_count = split_data_to_files(neg_opinions, neg_opinions_sentences, intersect_opinions, train_ratio, validation_ratio, test_ratio, output_prefix, "neg", rand_seed)
  writeln_to_files("Total neg opinions filtered count: {}".format(filtered_opinions_count), info_file)
  writeln_to_files("Total neg sentences filtered count: {}".format(filtered_sentences_count), info_file)
  filtered_opinions_count, filtered_sentences_count = split_data_to_files(pos_opinions, pos_opinions_sentences, intersect_opinions, train_ratio, validation_ratio, test_ratio, output_prefix, "pos", rand_seed)
  writeln_to_files("Total pos opinions filtered count: {}".format(filtered_opinions_count), info_file)
  writeln_to_files("Total pos sentences filtered count: {}".format(filtered_sentences_count), info_file)
  print("Done spliting dataset. Result saved at directory {}".format(output_dir))

def main():
  args = parse_args()
  input_ratio = args.split_ratio.split(',')
  train_ratio, validation_ratio, test_ratio = float("%.2f" % float(input_ratio[0])), float("%.2f" % float(input_ratio[1])), float("%.2f" % float(input_ratio[2]))
  if args.task == 'pre':
    preprocess_data(args.positive_file, args.output_dir)
    preprocess_data(args.negative_file, args.output_dir)
  elif args.task == 'split':
    split_dataset(args.positive_file, args.negative_file, args.output_dir, train_ratio, validation_ratio, test_ratio, args.random_seed)
  elif args.task == 'all':
    pos_output_file = preprocess_data(args.positive_file, args.output_dir)
    neg_output_file = preprocess_data(args.negative_file, args.output_dir)
    split_dataset(pos_output_file, neg_output_file, args.output_dir, train_ratio, validation_ratio, test_ratio, args.random_seed)
  else:
    print("Invalid task. Available tasks are:", ["pre", "split", "all"])

if __name__ == '__main__':
  main()
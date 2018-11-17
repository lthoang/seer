import os

class Toks():
  UNK = 0
  BOS = 1 #beginning of sentence
  EOS = 2 #end of sentence

NEGATIVE_SAMPLING_NUM = 10
IN_TO_OUT_UNITS_RATIO = 2
TRAIN_FILENAME = 'train.csv'
VALIDATION_FILENAME = 'validation.csv'
TEST_FILENAME = 'test.csv'
SENTIRES_DIR = 'sentires'
SPLITTED_DIR = 'splitted'
REVIEW_DIR = 'review'
GROUPED_DIR = 'grouped_by_item'
FILTERED_FILE = 'filtered.csv'
SPLITTED_TRAIN_FILE = os.path.join(SPLITTED_DIR, TRAIN_FILENAME)
SPLITTED_VALIDATION_FILE = os.path.join(SPLITTED_DIR, VALIDATION_FILENAME)
SPLITTED_TEST_FILE = os.path.join(SPLITTED_DIR, TEST_FILENAME)
REVIEW_TRAIN_FILE = os.path.join(REVIEW_DIR, TRAIN_FILENAME)
REVIEW_VALIDATION_FILE = os.path.join(REVIEW_DIR, VALIDATION_FILENAME)
REVIEW_TEST_FILE = os.path.join(REVIEW_DIR, TEST_FILENAME)
USER_DICT_FILENAME = 'user.dic'
ITEM_DICT_FILENAME = 'item.dic'
ASPECT_DICT_FILENAME = 'aspect.dic'
OPINION_DICT_FILENAME = 'opinion.idc'
EFM_ARFF_FILENAME = 'efm.arff'
EFM_ARFF_TEST_FILENAME = 'efm.test.arff'
SENT_COUNTS_FILENAME = 's_counts'
WORD_COUNTS_FILENAME = 'w_counts'
ASPECT_COUNTS_FILENAME = 'a_counts'
TOTAL_COUNTS_FILENAME = 'totals'
OPINION_COUNTS_FILENAME = 'o_counts'
DATA_FIELD_NAMES = ['reviewerID', 'asin', 'overall', 'score', 'aspect_pos', 'aspect', 'opinion_pos', 'opinion', 'sentence', 'sentence_len', 'count']
RANKING_FILENAME = 'rankings.json'
FULL_TEST_RESULTS_FILENAME = 'full.json'
RESULT_FILENAME = 'results.csv'
HEADER_ARFF_EFM = "\
@RELATION user-item\n\n\
@ATTRIBUTE user NUMERIC\n\
@ATTRIBUTE item NUMERIC\n\
@ATTRIBUTE rating NUMERIC\n\
@ATTRIBUTE feature-sentiment STRING\n\n\
@DATA\n"
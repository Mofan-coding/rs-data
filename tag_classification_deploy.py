from PIL import Image
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from tqdm import tqdm
from os.path import join, exists
import sqlite3
import io
import skimage.io
import urllib.parse
import pickle
import random

import rasterio
import overpy
from overpy.exception import OverpassRuntimeError
from langdetect import detect, detect_langs

import torch
from PIL import Image
import open_clip
from open_clip import tokenizer
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity


tag_data_dir = '/home/ubuntu/projects/data/OSM_tags/tags_saved_separately'
start_index = 87
end_index = 87
batch_size = 400
device = "cuda" if torch.cuda.is_available() else "cpu"

def assemble_tag_text(k, v):
    k = str(k)
    v = str(v)
    k = k.replace('_', ' ').replace(':', ' ')
    v = v.replace('_', ' ')
    if v == 'yes':
        return k
    elif v == 'no':
        return 'no ' + k
    else:
        txt = k + ' of ' + v
        return txt


def predict_visibility_minibatch(model, classifier, tag_text_list, batch_size):
    """
    model: a CLIP model
    classifier: a sklearn classification model taking the text embedding as inputs
    """
    nbatches = len(tag_text_list) // batch_size
    rest = len(tag_text_list) % batch_size
    y_pred_all = []

    for i in tqdm(range(nbatches)):
        tag_text_batch = tag_text_list[i * batch_size: (i+1) * batch_size]
        text_tokens = tokenizer.tokenize(tag_text_batch).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_tokens).cpu().numpy()
        y_pred = classifier.predict(text_features)
        y_pred_all.append(y_pred)

    if rest > 0:
        tag_text_batch = tag_text_list[(i+1) * batch_size:]
        text_tokens = tokenizer.tokenize(tag_text_batch).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_tokens).cpu().numpy()
        y_pred = classifier.predict(text_features)
        y_pred_all.append(y_pred)
    
    y_pred_all = np.concatenate(y_pred_all, axis=0) # E.g., [0, 0, 1, 1, 0, 0, 0, 1, ...]
    
    return y_pred_all


# load CLIP model
model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-14', pretrained='laion2b_s32b_b82k',
                                                            device=device)

# load linear classifier
with open('results/tag_classification_LogReg_C_0.05_dataset_size_2000.pickle', 'rb') as f:
    lr = pickle.load(f)

error_list = []

for i in range(start_index, end_index + 1):
    print('Part:', i)
    fname = 'part_' + str(i) + '.csv'
    assert exists(join(tag_data_dir, fname))
    if error_list:
        print('IDs for files that are unable to open:', error_list)
        
    try:
        tag_data = pd.read_csv(join(tag_data_dir, fname))
    except pd.errors.ParserError:
        print('Unable to open:', i)
        error_list.append(i)
        continue
    
    tag_text_list = []
    print('Assembing text...')
    for i in tqdm(tag_data.index):
        k = tag_data.loc[i, 'key']
        v = tag_data.loc[i, 'value']
        txt = assemble_tag_text(k, v)
        tag_text_list.append(txt)
    
    print('Prediction...')
    y_pred_test = predict_visibility_minibatch(model, classifier=lr, tag_text_list=tag_text_list, 
                                               batch_size=batch_size)
    
    tag_data['visible_predicted'] = y_pred_test
    tag_data.to_csv(join(tag_data_dir, fname), index=False)

print('Done.')

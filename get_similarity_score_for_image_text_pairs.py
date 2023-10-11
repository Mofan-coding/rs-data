from PIL import Image
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from os.path import join, exists
import pickle
import time
from copy import deepcopy
import random

import torch
from src.open_clip.factory import create_model_and_transforms, get_tokenizer
from torch.utils.data import Dataset, DataLoader


data_csv_path = '/scratch/groups/ramr/clip-training/datasets/osm/OSM_20230805_5M_CaptionV2_NoNo_prefix_full_new.csv'
save_path = '/scratch/groups/ramr/clip-training/datasets/osm/similarity_scores_5M_L14_openai_p1.pickle'
load_old = True
model_arch_name = 'ViT-L-14'
ckpt_name = 'openai'
batch_size = 512

class CsvDataset_customized(Dataset):
    def __init__(self, df, transforms, img_key, caption_key, tokenizer=None, return_img_path=False):
        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        self.transforms = transforms
        self.tokenize = tokenizer
        self.return_img_path = return_img_path

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(Image.open(str(self.images[idx])))
        texts = self.tokenize([str(self.captions[idx])])[0]
        if self.return_img_path:
            return images, texts, str(self.images[idx])
        return images, texts
    
def random_seed(seed=42, rank=0):
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)
    
def get_sample_identifier(filepath):
    return '/'.join(filepath.split('/')[-2:])
    

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random_seed(42, 0)
    print(device)

    model, _, preprocess_val = create_model_and_transforms(
            model_arch_name,
            ckpt_name,
            device=device,
            output_dict=True,
        )

    tokenizer = get_tokenizer(model_arch_name)

    df = pd.read_csv(data_csv_path)
    df = df.iloc[0:len(df) // 2]
    print('# samples:', len(df))

    if load_old and exists(save_path):
        with open(save_path, 'rb') as f:
            score_dict = pickle.load(f)
        print('Loaded existing results. # completed samples:', len(score_dict))
    else:
        score_dict = dict()
        print('Initialize new results.')


    df = df[df['filepath'].apply(lambda x: get_sample_identifier(x) not in score_dict)]
    print('# samples to run:', len(df))

    dataset = CsvDataset_customized(
        df=df, 
        transforms=preprocess_val, 
        img_key='filepath', 
        caption_key='title', 
        tokenizer=tokenizer,
        return_img_path=True,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    model.eval()
    cnt = 0
    with torch.no_grad():
        for batch in tqdm(dataloader, unit_scale=batch_size):
            images, texts, img_paths = batch
            images = images.to(device=device)
            texts = texts.to(device=device)
            model_out = model(images, texts)
            image_features = model_out["image_features"]
            text_features = model_out["text_features"]
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            similarity = np.matmul(text_features.cpu().numpy(), image_features.cpu().numpy().T)
            pairwise_similarity = np.diag(similarity).tolist()
    #         pairwise_similarity = np.sum(text_features.cpu().numpy() * image_features.cpu().numpy(), axis=1).tolist()
            for p, s in zip(img_paths, pairwise_similarity):
                score_dict[get_sample_identifier(p)] = s
            if cnt > 0 and cnt % 200 == 0:
                with open(save_path, 'wb') as f:
                    pickle.dump(score_dict, f)
            cnt += 1

    with open(save_path, 'wb') as f:
        pickle.dump(score_dict, f)
    print('All done.')

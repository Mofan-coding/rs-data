import argparse
import pandas as pd
from tqdm import tqdm
from os.path import join

"""
Example:
python update_filepath_with_local_directory.py --old-dir /home/ubuntu/projects/data/wild/dataset \
--old-dir /home/ramr/data/osm \
--old-csv-path /home/ubuntu/projects/data/wild/data_csv/OSM_20230512_170K_CaptionV1_NoNo.csv \
--new-csv-path /home/ubuntu/projects/data/wild/data_csv/OSM_20230512_170K_CaptionV1_NoNo_new.csv \
--col-name filepath
"""

parser = argparse.ArgumentParser(description="Provide local directory to store images and csv save path")

parser.add_argument('--old-dir', type=str, default='/home/ubuntu/projects/data/wild/dataset', help='Old directory to store images, which has subfolders like images1, images2, etc.')
parser.add_argument('--new-dir', type=str, help='New directory to store images, which has subfolders like images1, images2, etc.')
parser.add_argument('--old-csv-path', type=str, help='Path of the old csv file to load')
parser.add_argument('--new-csv-path', type=str, help='Save path for the new csv file')
parser.add_argument('--col-name', type=str, default='filepath', help='Column name in the csv for file paths')

# Parse the arguments
args = parser.parse_args()

def update_filepath(df, col_name, old_dir, new_dir):
    if old_dir[-1] == '/':
        old_dir = old_dir[:-1]
    if new_dir[-1] == '/':
        new_dir = new_dir[:-1]
    df_new = df.copy()
    new_fpath_list = []
    for i in tqdm(df_new.index):
        fpath = df_new.loc[i, col_name]
        new_fpath_list.append(fpath.replace(old_dir, new_dir))
#         fname = fpath.split('/')[-1]
#         new_fpath_list.append(join(new_dir, fname))
    df_new[col_name] = new_fpath_list
    return df_new

if __name__ == '__main__':
    df = pd.read_csv(args.old_csv_path)
    df_new = update_filepath(df, args.col_name, args.old_dir, args.new_dir)
    df_new.to_csv(args.new_csv_path, index=False)
    print(f"Saved new csv file to {args.new_csv_path}")

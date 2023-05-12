import argparse
import pandas as pd
from tqdm import tqdm
from os.path import join

"""
Example:
python update_filepath_with_local_directory.py --local-dir /home/ramr/data/images1 \
--old-csv-path /home/ubuntu/projects/data/wild/data_csv/OSM_20230512_170K_CaptionV1_NoNo.csv \
--new-csv-path /home/ubuntu/projects/data/wild/data_csv/OSM_20230512_170K_CaptionV1_NoNo_new.csv \
--col-name filepath
"""

parser = argparse.ArgumentParser(description="Provide local directory to store images and csv save path")

parser.add_argument('--local-dir', type=str, help='Local directory to store images')
parser.add_argument('--old-csv-path', type=str, help='Path of the old csv file to load')
parser.add_argument('--new-csv-path', type=str, help='Save path for the new csv file')
parser.add_argument('--col-name', type=str, default='filepath', help='Column name in the csv for file paths')

# Parse the arguments
args = parser.parse_args()

def update_filepath(df, col_name, new_dir):
    df_new = df.copy()
    new_fpath_list = []
    for i in tqdm(df_new.index):
        fpath = df_new.loc[i, col_name]
        fname = fpath.split('/')[-1]
        new_fpath_list.append(join(new_dir, fname))
    df_new[col_name] = new_fpath_list
    return df_new

if __name__ == '__main__':
    df = pd.read_csv(args.old_csv_path)
    df_new = update_filepath(df, args.col_name, args.local_dir)
    df_new.to_csv(args.new_csv_path, index=False)
    print(f"Saved new csv file to {args.new_csv_path}")

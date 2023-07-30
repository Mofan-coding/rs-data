from PIL import Image
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from tqdm import tqdm
from os.path import join, exists
import io
import pickle
import random
import requests
from geopy.distance import geodesic, great_circle
import time
import imageio
from datetime import datetime
from dateutil import parser
from shapely.geometry import Polygon, LineString, Point, MultiPolygon, MultiLineString, MultiPoint, GeometryCollection
from shapely.errors import TopologicalError

from utils import *
import rasterio

img_dir = '/home/ubuntu/projects/data/wild/dataset/images_API_3'
meta_dir = '/home/ubuntu/projects/data/wild/dataset/meta_API_3'
save_path = '/home/ubuntu/projects/data/wild/dataset/surrounding_info_for_meta_API_3.pickle'
corpus_path_list = [
    '/home/ubuntu/projects/data/wild/checkpoint/exhaustive_search_Google_Bing_20230612/corpus.pickle',
    '/home/ubuntu/projects/data/wild/checkpoint/exhaustive_search_high_density_Google_Bing_20230613/corpus.pickle',
    '/home/ubuntu/projects/data/wild/checkpoint/exhaustive_search_high_density_Google_Bing_20230613/corpus_2.pickle',
]

for i in range(1, 21):
    corpus_path_list.append(
        '/home/ubuntu/projects/data/wild/checkpoint/exhaustive_search_Google_Bing_20230616/corpus_' + str(i) + '.pickle',
    )

load_old_results = True
min_frac_of_image = 0.01
min_frac_of_object = 0.1

earliest_year = 2014 # earliest year of images to consider
lat_ori, lon_ori = 90, -180
dlat, dlon = -0.01, 0.01
geo_transform = rasterio.Affine(0.01, 0, -180, 0, -0.01, 90) 
inv_geotransform = ~geo_transform

# Global configuration
# mapping between data source alias and collection name
src2cname = {
    "GM": "google",
    "BM": "bing",
}
cname2src = {src2cname[x]: x for x in src2cname}


# Functions
def zoom_level_to_resolution(zoom_level, lat):
    C = 156543.03392
    return C * np.cos(np.deg2rad(lat)) / (2. ** zoom_level)

def resolution_to_zoom_level(resolution, lat):
    C = 156543.03392
    return np.log2(C * np.cos(np.deg2rad(lat)) / resolution)

def is_target(obj, targeted_tags):
    """To be a target, the object must contain at least one tag in targeted_tags)"""
    for k in obj.tags:
        v = obj.tags[k]
        if k == 'location' and v == 'underground':
            return False
        if (k, v) in targeted_tags:
            return True
    return False


def get_required_resolutions(obj, targeted_tags):
    primary_tag = None
    max_total_count = 0
    required_resolution_dict = {}
    for k in obj.tags:
        v = obj.tags[k] 
        if (k, v) in targeted_tags:
            total_count, _, required_resolution = targeted_tags[(k, v)]
            required_resolution_dict[(k, v)] = required_resolution
            if total_count > max_total_count:
                max_total_count = total_count
                primary_tag = (k, v)
    return primary_tag, required_resolution_dict


def get_start_year(tags):
    """
    If find some tags relevant to start date, return the year of it.
    Else return None.
    tags: a dictionary
    """
    for k, v in tags.items():
        if k == 'year_of_construction' or k == 'construction_date' or k == 'start_date':
            try:
                parsed_date = parser.parse(v)
                return parsed_date.year
            except ValueError:
                pass
    return None


def get_object_info(obj, targeted_tag_dict):
    if type(obj) == EfficientNode:
        geometry = Point(obj.coord[1], obj.coord[0]) # lon, lat
        bbox = None
        obj_type = 'n'
    elif type(obj) == EfficientWay:
        geometry = LineString(list(zip(obj.lon_list, obj.lat_list)))
        bbox = None
        obj_type = 'w'
    elif type(obj) == EfficientArea:
        geometry = Polygon(list(zip(obj.lon_list, obj.lat_list)))
        bbox = (min(obj.lon_list), min(obj.lat_list),  max(obj.lon_list), max(obj.lat_list))
        obj_type = 'a'
    start_year = get_start_year(obj.tags)
    primary_tag, required_resolution_dict = get_required_resolutions(obj, targeted_tag_dict)
    required_resolution = required_resolution_dict[primary_tag]
    return obj_type, start_year, required_resolution, geometry, bbox


def in_bbox(obj_info, bbox_info, img_bbox, min_frac_of_image=0.01, min_frac_of_object=0.2, return_info=False):
    c, year, resolution = bbox_info
    obj_type, start_year, required_resolution, geometry, obj_bbox = obj_info
    if start_year is not None and year != 'all' and year <= start_year: # the object hasn't been constructed yet
        return False
    if obj_type != 'a' and resolution > required_resolution:
        return False
    if obj_type == 'n':
        return img_bbox.contains(geometry)
    elif obj_type == 'w':
        intersected_linestring = geometry.intersection(img_bbox)
        if type(intersected_linestring) == LineString:
            return len(intersected_linestring.coords.xy[0]) > 0
        elif type(intersected_linestring) == MultiLineString or type(intersected_linestring) == GeometryCollection:
            return len(intersected_linestring.geoms) > 0
        elif type(intersected_linestring) == Point:
            return img_bbox.contains(intersected_linestring)
        elif type(intersected_linestring) == MultiPoint:
            for p in intersected_linestring.geoms:
                if img_bbox.contains(p):
                    return True
                return False
        else:
            print(f'Unknown geometry type: {type(intersected_linestring)}. Skipped!')
#             raise ValueError(f'Unknown geometry type: {type(intersected_linestring)}')
    elif obj_type == 'a':
        lon_w, lat_s, lon_e, lat_n = img_bbox.bounds
        lon_w_obj, lat_s_obj, lon_e_obj, lat_n_obj = obj_bbox
        if lon_e_obj > lon_w and lon_e > lon_w_obj and lat_n_obj > lat_s and lat_n > lat_s_obj:
            try:
                inter = geometry.intersection(img_bbox)
            except TopologicalError:
                inter = geometry.buffer(0).intersection(img_bbox)
            intersected_area = inter.area * 100000.
            geometry_area = geometry.area * 100000.
            img_area = img_bbox.area * 100000.
            if img_area == 0:
                fraction_of_image = 0.
            else:
                fraction_of_image = intersected_area * 1. / img_area
            if geometry_area == 0:
                fraction_of_object = 0.
            else:
                fraction_of_object = intersected_area * 1. / geometry_area
            if fraction_of_image >= min_frac_of_image and fraction_of_object >= min_frac_of_object:
                if return_info:
                    return True, (fraction_of_image, fraction_of_object)
                else:
                    return True
            else:
                if return_info:
                    return False, (fraction_of_image, fraction_of_object)
                else:
                    return False
    return False


if __name__ == "__main__":
    df_target = pd.read_csv('results/proposed_tags_to_download_20230422_resolution_predicted_filtered.csv')
    
    # correct required resolutions for tags
    with open('results/tag_resolution_modification_for_Google_Bing.pickle', 'rb') as f:
        correction_dict = pickle.load(f)
    
    targeted_tag_dict = dict()
    for i in tqdm(df_target.index):
        k = df_target.loc[i, 'key']
        v = df_target.loc[i, 'value']
        required_resolution = df_target.loc[i, 'resolution_predicted']
        total_count = df_target.loc[i, 'count_all']
        target_num = df_target.loc[i, 'target_num']
        # modification for Google/Bing API
        if (k, v) in correction_dict:
            assert required_resolution == 1 and correction_dict[(k, v)] > 1
            required_resolution = correction_dict[(k, v)]
        targeted_tag_dict[(k, v)] = (total_count, target_num, required_resolution) # required info
    print('Number of targeted tags:', len(targeted_tag_dict), len(df_target))
    
    if load_old_results and exists(save_path):
        with open(save_path, 'rb') as f:
            bbox_dict = pickle.load(f)
        print('Loaded old results from', save_path)
        print('Number of collected bounding boxes for images:', len(bbox_dict))
    else:
        bbox_dict = {}
        for fname in tqdm(os.listdir(meta_dir)):
            if fname.endswith('pickle') and not fname.endswith('_unavailable.pickle'):
                with open(join(meta_dir, fname), 'rb') as f:
                    meta = pickle.load(f)
                lon_w, lat_s, lon_e, lat_n = meta['bbox']
                img_bbox = Polygon([[lon_w, lat_s], [lon_w, lat_n], [lon_e, lat_n], [lon_e, lat_s], [lon_w, lat_s]])
                bbox_oid, src, zoom_level = fname[:-7].split('_')
                year = 'all'
                c = src2cname[src]
                resolution = zoom_level_to_resolution(int(zoom_level), meta['center_lat'])
                bbox_info = (c, year, resolution)
                bbox_dict[join(meta_dir.split('/')[-1], fname)] = (bbox_info, img_bbox, dict())
        print('Initialized new bounding box dictionary.')
        print('Number of collected bounding boxes for images:', len(bbox_dict))
    
    
    grid_count_dict = {}
    grid2bbox_info = {} # grid -> a list of [fname, bbox, a set of surrounding object ids]
    obj_type_cnt = {x: 0 for x in ['w', 'n', 'a']}
    for fname in tqdm(bbox_dict):
        bbox_info, img_bbox, _ = bbox_dict[fname]
        obj_type = fname.split('/')[-1][0]
        obj_type_cnt[obj_type] += 1
    #     if obj_type != 'a':
    #         continue
        lon_w, lat_s, lon_e, lat_n = img_bbox.bounds

        lat = 0.5 * (lat_s + lat_n)
        lon = 0.5 * (lon_w + lon_e)
        y_list = []
        x_list = []
        for coord_lon, coord_lat in [(lon_w, lat_s), (lon_w, lat_n), (lon_e, lat_s), (lon_e, lat_n)]:
            y, x = inv_geotransform * (coord_lon, coord_lat)
            y, x = int(y), int(x)
            y_list.append(y)
            x_list.append(x)
        grid_count = 0
        for x in range(min(x_list), max(x_list)+1):
            for y in range(min(y_list), max(y_list)+1):
                if not (x, y) in grid2bbox_info:
                    grid2bbox_info[(x, y)] = []
                grid2bbox_info[(x, y)].append(fname)
                grid_count += 1
        # bbox center
        y, x = inv_geotransform * (lon, lat)
        y, x = int(y), int(x)
        if not (x, y) in grid2bbox_info:
            grid2bbox_info[(x, y)] = []
        grid2bbox_info[(x, y)].append(fname)
        assert (x, y) in grid2bbox_info
        if not grid_count in grid_count_dict:
            grid_count_dict[grid_count] = 0
        grid_count_dict[grid_count] += 1
    print('Number of 0.01x0.01 degree grids involved:', len(grid2bbox_info))
    
    for corpus_path in corpus_path_list:
        with open(corpus_path, 'rb') as f:
            corpus = pickle.load(f)
        print('Load corpus from', corpus_path, 'Corpus size:', len(corpus))
        for i, oid in tqdm(list(enumerate(corpus))):
            obj = corpus[oid]
            if not is_target(obj, targeted_tag_dict):
                continue
            obj_info = get_object_info(obj, targeted_tag_dict) # obj_type, start_year, required_resolution, geometry, bbox
            obj_type = obj_info[0]
            grids_to_explore = set()

            if obj_type == 'n':
                lat, lon = obj.coord
                y, x = inv_geotransform * (lon, lat) # (lat, lon) -> (x, y) in 0.01ºx0.01º grids
                y, x = int(y), int(x)
                grids_to_explore.add((x, y))
            elif obj_type == 'w':
                for lat, lon in zip(obj.lat_list, obj.lon_list):
                    y, x = inv_geotransform * (lon, lat) # (lat, lon) -> (x, y) in 0.01ºx0.01º grids
                    y, x = int(y), int(x)
                    grids_to_explore.add((x, y))
            else: # area
                lon_w, lat_s, lon_e, lat_n = obj_info[-1]
                y_list = []
                x_list = []
                for coord_lon, coord_lat in [(lon_w, lat_s), (lon_w, lat_n), (lon_e, lat_s), (lon_e, lat_n)]:
                    y, x = inv_geotransform * (coord_lon, coord_lat)
                    y, x = int(y), int(x)
                    y_list.append(y)
                    x_list.append(x)
                for x in range(min(x_list), max(x_list)+1):
                    for y in range(min(y_list), max(y_list)+1):
                        grids_to_explore.add((x, y))

            explored_fnames = set()
            for x, y in grids_to_explore:
                if (x, y) in grid2bbox_info:
                    for fname in grid2bbox_info[(x, y)]:
                        bbox_info, img_bbox, _ = bbox_dict[fname]
                        if oid != fname.split('/')[-1].split('_')[0] and fname not in explored_fnames and oid not in bbox_dict[fname][2]:
                            # (1) not the same as the center object and (2) not explored before and (3) not included in the surrounding before
                            if in_bbox(obj_info, bbox_info, img_bbox, min_frac_of_image=min_frac_of_image, min_frac_of_object=min_frac_of_object):
                                bbox_dict[fname][2][oid] = obj 
                            explored_fnames.add(fname)
        
        # save
        print('Saving...')
        with open(save_path, 'wb') as f:
            pickle.dump(bbox_dict, f)
        del corpus
    
    print("All done.")

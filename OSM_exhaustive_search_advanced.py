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
import skimage.transform
import random
import pickle
import imageio
from geopy.distance import geodesic, great_circle
import time

import rasterio
import overpy
from overpy.exception import OverpassRuntimeError

from utils import *

start_i = 18501
total_segments = 8
part = '_3'
remainder = 2
assert (int(part.strip('_')) - 1) % total_segments == remainder
skipped_indices = set()
subset_start, subset_end = 0, 160000 # not inclusive
grid_points_file_path = 'results/sampling/grid_points_involved_in_targeted_search_20230731_full.pickle'
final_result_save_path = '/home/ubuntu/projects/data/wild/checkpoint/exhaustive_search_20230731' # save ckpt & corpus
load_old_ckpt = True
intermediate_result_save_path = None # if specified, save pre-fitering results (which are very big)
print(part, subset_start, subset_end, total_segments, part, remainder, start_i)

earliest_year = 2014 # earliest year of images to consider
lat_ori, lon_ori = 90, -180
dlat, dlon = -0.01, 0.01
availability_map_dir = '/home/ubuntu/projects/data/wild/EarthEngine_image_availability_maps'

# resolution info for every image collection
with open(join(availability_map_dir, 'image_collection_meta_info.pickle'), 'rb') as f:
    meta_info = pickle.load(f)
    
# for each image collection, bands are ordered in the (R, G, B) order
bands_dict = {
    "USDA/NAIP/DOQQ": ['R', 'G', 'B'],
    "Germany/Brandenburg/orthos/20cm": ['R', 'G', 'B'],
    "Finland/SMK/V/50cm": ['R', 'G', 'B'],
    "ORTHO/Switzerland/SWISSIMAGE/10cm": ['R', 'G', 'B'],
    "SKYSAT/GEN-A/PUBLIC/ORTHO/RGB": ['R', 'G', 'B'],
    "Spain/PNOA/PNOA10": ['R', 'G', 'B'],
    "SKYSAT/GEN-A/PUBLIC/ORTHO/MULTISPECTRAL": ['R', 'G', 'B'],
    "COPERNICUS/S2_SR_HARMONIZED": ['B4', 'B3', 'B2'],
    "LANDSAT/LC08/C02/T1_TOA": ['B4', 'B3', 'B2'],
    "LANDSAT/LC09/C02/T1_TOA": ['B4', 'B3', 'B2'],
    "JAXA/ALOS/AVNIR-2/ORI": ['B3', 'B2', 'B1'],
}

# these image collections only have local coverage
collection_names = [
    "USDA/NAIP/DOQQ",
    "Germany/Brandenburg/orthos/20cm",
    "Finland/SMK/V/50cm",
    "ORTHO/Switzerland/SWISSIMAGE/10cm",
    "SKYSAT/GEN-A/PUBLIC/ORTHO/RGB",
    "Spain/PNOA/PNOA10",
    "SKYSAT/GEN-A/PUBLIC/ORTHO/MULTISPECTRAL",
]

# For each image collection and each year, get the set of 0.01ºx0.01º grids where images are available
print("Constructing high-resolution image availability maps:")
availability_map_dict = {} # For quickly obtaining availability information. Memory intensive.
Image.MAX_IMAGE_PIXELS = None  # Disable the limit

for collection_name in collection_names:
    folder = collection_name.replace('/', '__')
    print('Collection:', collection_name)
    availability_map_dict[collection_name] = {}
    
    for year in range(earliest_year, 2023):
        start_date = str(year) + '-01-01'
        end_date = str(year) + '-12-31'
        if exists(join(availability_map_dir, folder, str(year) + '.png')):
            availability_map = imageio.imread(join(availability_map_dir, folder, str(year) + '.png'))
            available_set = set(zip(*np.where(availability_map)))
            assert len(available_set) == availability_map.sum()
            availability_map_dict[collection_name][year] = available_set
            del availability_map
        
        elif exists(join(availability_map_dir, folder, str(year) + '_1.png')) and \
                exists(join(availability_map_dir, folder, str(year) + '_2.png')):
            availability_map_1 = imageio.imread(join(availability_map_dir, folder, str(year) + '_1.png'))
            available_set_1 = set(zip(*np.where(availability_map_1)))
            availability_map_2 = imageio.imread(join(availability_map_dir, folder, str(year) + '_2.png'))
            available_set_2 = set(zip(*np.where(availability_map_2)))
            available_set = available_set_1 | available_set_2
            availability_map_dict[collection_name][year] = available_set
            del availability_map_1
            del availability_map_2
        
    if exists(join(availability_map_dir, folder, 'all.png')):
        availability_map = imageio.imread(join(availability_map_dir, folder, 'all.png'))
        available_set = set(zip(*np.where(availability_map)))
        assert len(available_set) == availability_map.sum()
        availability_map_dict[collection_name]['all'] = available_set
        del availability_map
        
# assume these image collections have global coverage
collection_names_global = [
    "COPERNICUS/S2_SR_HARMONIZED",
    "LANDSAT/LC08/C02/T1_TOA",
    "LANDSAT/LC09/C02/T1_TOA",
]

# a dict mapping image collection and year to spatial resolution (meter)
resolution_info = {}
for collection_name in meta_info:
    resolution_info[collection_name] = {}
    for year in meta_info[collection_name]['resolution']:
        if type(year) == int and year < earliest_year:
            continue
        resolution = 0
        for band in bands_dict[collection_name]:
            resolution = max(meta_info[collection_name]['resolution'][year][band], resolution)
        resolution_info[collection_name][year] = resolution
        
# The image resolution is 0.2 instead of 0.6 (the meta information is wrong)
resolution_info['Germany/Brandenburg/orthos/20cm']['all'] = 0.2


def find_available_data_sources(bbox, available_image_collections, resolution_info,
                                img_side_length_min=100, img_side_length_max=1500, dist_func=geodesic):
    
    lon_w, lat_s, lon_e, lat_n = bbox
    width = 0.5 * (dist_func((lat_n, lon_w), (lat_n, lon_e)).meters +\
                   dist_func((lat_s, lon_w), (lat_s, lon_e)).meters) 
    height = dist_func((lat_s, lon_w), (lat_n, lon_w)).meters # in meters
    max_resolution = min(width / img_side_length_min, height / img_side_length_min)
    min_resolution = max(width / img_side_length_max, height / img_side_length_max)
#     print(width, height, min_resolution, max_resolution)

    available_collection_year_pairs = []
    for c in available_image_collections:
        for year in available_image_collections[c]:
            resolution = get_resolution_info(c, year, resolution_info)
            if  min_resolution <= resolution <= max_resolution:
                available_collection_year_pairs.append((c, year))
    
    return available_collection_year_pairs


def get_availability(x, y, availability_map_dict):
    """Given a grid point (0.01ºx0.01º), return the available collection names and corresponding years."""
    available_image_collections = {}
    for collection_name in availability_map_dict:
        for year in sorted(availability_map_dict[collection_name], reverse=True): # descending order of years
            available_grid_set = availability_map_dict[collection_name][year]
            # if image is available at four corners of the bbox, then we say image is available for this bbox
            available = True
            for row, col in [(x, y), (x+1, y), (x, y+1), (x+1, y+1)]:
                if (int(row), int(col)) not in available_grid_set:
                    available = False
                    break
    
            if available:
                if not collection_name in available_image_collections:
                    available_image_collections[collection_name] = []
                available_image_collections[collection_name].append(year)
    
    # assume the global coverage for Sentinel and Lansat
    for collection_name in collection_names_global:
        available_image_collections[collection_name] = []
        for year in range(earliest_year, 2023):
            available_image_collections[collection_name].append(year)
    
    return available_image_collections


def is_target(obj, targeted_tags):
    """To be a target, the object must contain at least one tag in targeted_tags)"""
    for k in obj.tags:
        v = obj.tags[k]
        if (k, v) in targeted_tags:
            return True
    return False


def get_bbox_centering_at(lat, lon, side_length_h=100, side_length_w=100):
    dlat0 = 8.9831528e-6  # dy=1m
    dlon0 = dlat0 / np.cos(np.deg2rad(lat))  # dx=1m
    dlat = side_length_h * dlat0 / 2
    dlon = side_length_w * dlon0 / 2
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def determine_bbox(obj, targeted_pixel_size=(224, 224), targeted_resolution=0.1):
    """
    obj: one of EfficientWay, EfficientArea, and EfficientNode
    targeted_pixel_size: targeted pixel size of image
    targeted_resolution: targeted 
    """
    if type(obj) == EfficientWay:
        selected_idx = len(obj) // 2
        lat = obj.lat_list[selected_idx]
        lon = obj.lon_list[selected_idx]
        return get_bbox_centering_at(lat, lon, side_length_h=targeted_pixel_size[0] * targeted_resolution,
                                     side_length_w=targeted_pixel_size[1] * targeted_resolution)
    
    elif type(obj) == EfficientArea:
        return (min(obj.lon_list), min(obj.lat_list),  max(obj.lon_list), max(obj.lat_list))
        
        
    elif type(obj) == EfficientNode:
        return get_bbox_centering_at(obj.coord[0], obj.coord[1], 
                                     side_length_h=targeted_pixel_size[0] * targeted_resolution,
                                     side_length_w=targeted_pixel_size[1] * targeted_resolution)
    
    raise ValueError("Illegal input type to determine bounding box!")
    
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


if __name__ == "__main__":
    with open(grid_points_file_path, 'rb') as f:
        sampled_xy = pickle.load(f)
    
#     sampled_xy = sampled_xy[2501:50000]
#     random.seed(27)
#     random.shuffle(sampled_xy)
#     for kk in [0, 1, 3, 10, 66, 324, 5345]:
#         print(sampled_xy[kk])
    
    if subset_start is not None and subset_end is not None:
        sampled_xy = sampled_xy[subset_start: subset_end]
        print('Subsetting. Subset size:', len(sampled_xy))
        
    if total_segments is not None and total_segments > 1:
        sampled_xy = [grid for i, grid in enumerate(sampled_xy) if i % total_segments == remainder]
        print('Segmenting. Subset size:', len(sampled_xy))
        
    df_target_num_sub = pd.read_csv('results/proposed_tags_to_download_20230422_resolution_predicted_filtered.csv')
    targeted_tag_dict = dict()
    for i in df_target_num_sub.index:
        k = df_target_num_sub.loc[i, 'key']
        v = df_target_num_sub.loc[i, 'value']
        required_resolution = df_target_num_sub.loc[i, 'resolution_predicted']
        total_count = df_target_num_sub.loc[i, 'count_all']
        target_num = df_target_num_sub.loc[i, 'target_num']
        targeted_tag_dict[(k, v)] = (total_count, target_num, required_resolution) # required info
        
    if load_old_ckpt and exists(join(final_result_save_path, 'ckpt' + part + '.pickle')) and exists(join(final_result_save_path, 'corpus' + part + '.pickle')):
        with open(join(final_result_save_path, 'ckpt' + part + '.pickle'), 'rb') as f:
            ckpt = pickle.load(f)
        with open(join(final_result_save_path, 'corpus' + part + '.pickle'), 'rb') as f:
            corpus = pickle.load(f)
        print('Loaded existing checkpoints.')
        print('# existing covered objects:', len(corpus), '# existing covered tags', len(ckpt))
    else:
        # initialize corpus and ckpt
        corpus = dict() # obj.id -> obj
        ckpt = dict() # tag -> a set of obj.id
        print('Initialized new checkpoint.')
    
    api = overpy.Overpass()
    
    error_i_set = set()
    
    for i in tqdm(range(start_i, len(sampled_xy))):
        if i in skipped_indices:
            print('Skipped:', i, 'Skip filtering step')
            continue
        x, y = sampled_xy[i] # x -> lat, y -> lon
        grid = (x, y)
        lat_n = lat_ori + dlat * x
        lat_s = lat_ori + dlat * (x + 1)
        lon_w = lon_ori + dlon * y
        lon_e = lon_ori + dlon * (y + 1)
        grid_bbox = (lat_s, lon_w, lat_n, lon_e)

        try:
            relations, ways, nodes = get_relation_way_node(api, grid_bbox, None, print_query=False)
            # save intermediate results
            if intermediate_result_save_path is not None:
                results = {'nodes': nodes, 'ways': ways, 'relations': relations}
                fname = str(x) + '_' + str(y) + '.pickle'
                with open(join(intermediate_result_save_path, fname), 'wb') as f:
                    pickle.dump(results, f)

        except OverpassRuntimeError:
            error_i_set.add(i)
            print('OverpassRuntimeError:', i, 'Skip filtering step')
            continue
        
        except TimeoutError:
            error_i_set.add(i)
            print('TimeoutError:', i, 'Skip filtering step')
            continue

        ##### filtering step
        available_image_collections = get_availability(x, y, availability_map_dict)

        # Note: skip relations for now!
        for way in ways:
            if not is_target(way, targeted_tag_dict): # skip non-target objects
                continue
            if 'location' in way.tags and way.tags['location'] == 'underground': # underground objects are invisible
                continue
            if is_area(way): # the way is closed (first node == last node)
                a = EfficientArea(way)
                obj_bbox = determine_bbox(a)
                available_collection_year_pairs = find_available_data_sources(obj_bbox, available_image_collections, 
                                                                              resolution_info,
                                                                              img_side_length_min=75, 
                                                                              img_side_length_max=1000, 
                                                                              dist_func=great_circle)
                primary_tag, tag_required_resolutions = get_required_resolutions(a, targeted_tag_dict)
                for c, year in available_collection_year_pairs:
                    for tag in tag_required_resolutions:
                        # for an area, as long as an tag is a targeted one, include it 
                        # i.e., no matter what its required resolution is.
                        if not tag in ckpt:
                            ckpt[tag] = {}
                        if not a.id in ckpt[tag]:
                            ckpt[tag][a.id] = {'status': 0}
                        if not c in ckpt[tag][a.id]:
                            ckpt[tag][a.id][c] = {}
                        ckpt[tag][a.id][c][year] = 0

                if available_collection_year_pairs:
                    a.grid = grid
                    corpus[a.id] = a

            else: # the way is not closed (first node != last node)
                available_collection_year_pairs = []
                w = EfficientWay(way, bbox=grid_bbox)
                if w.id is not None: # within grid_bbox
                    primary_tag, tag_required_resolutions = get_required_resolutions(w, targeted_tag_dict)
                    required_resolution_primary = tag_required_resolutions[primary_tag]
                    for c in available_image_collections:
                        for year in available_image_collections[c]:
                            resolution = get_resolution_info(c, year, resolution_info)
                            if resolution <= required_resolution_primary: # primary tag must be visible at this resolution
                                available_collection_year_pairs.append((c, year))
                                for tag in tag_required_resolutions:
                                    if resolution <= tag_required_resolutions[tag]:
                                        if not tag in ckpt:
                                            ckpt[tag] = {}
                                        if not w.id in ckpt[tag]:
                                            ckpt[tag][w.id] = {'status': 0}
                                        if not c in ckpt[tag][w.id]:
                                            ckpt[tag][w.id][c] = {}
                                        ckpt[tag][w.id][c][year] = 0

                if available_collection_year_pairs:
                    w.grid = grid
                    corpus[w.id] = w

        for node in nodes:
            if not is_target(node, targeted_tag_dict): # skip non-target objects
                continue
            if 'location' in node.tags and node.tags['location'] == 'underground': # underground objects are invisible
                continue
            available_collection_year_pairs = []
            n = EfficientNode(node, bbox=grid_bbox)
            if n.id is not None: # within grid_bbox
                primary_tag, tag_required_resolutions = get_required_resolutions(n, targeted_tag_dict)
                required_resolution_primary = tag_required_resolutions[primary_tag]
                for c in available_image_collections:
                    for year in available_image_collections[c]:
                        resolution = get_resolution_info(c, year, resolution_info)
                        if resolution <= required_resolution_primary: # primary tag must be visible at this resolution
                            available_collection_year_pairs.append((c, year))
                            for tag in tag_required_resolutions:
                                if resolution <= tag_required_resolutions[tag]:
                                    if not tag in ckpt:
                                        ckpt[tag] = {}
                                    if not n.id in ckpt[tag]:
                                        ckpt[tag][n.id] = {'status': 0}
                                    if not c in ckpt[tag][n.id]:
                                        ckpt[tag][n.id][c] = {}
                                    ckpt[tag][n.id][c][year] = 0 

            if available_collection_year_pairs:
                n.grid = grid
                corpus[n.id] = n

        # save results periodically
        if i > 0 and i % 500 == 0:
            print('Step:', i, '# objects covered:', len(corpus), '# tags covered:', len(ckpt))
            with open(join(final_result_save_path, 'ckpt' + part + '.pickle'), 'wb') as f:
                pickle.dump(ckpt, f)
            with open(join(final_result_save_path, 'corpus' + part + '.pickle'), 'wb') as f:
                pickle.dump(corpus, f)
    #     break

    print('Final save:', '# objects covered:', len(corpus), '# tags covered:', len(ckpt))
    with open(join(final_result_save_path, 'ckpt' + part + '.pickle'), 'wb') as f:
        pickle.dump(ckpt, f)
    with open(join(final_result_save_path, 'corpus' + part + '.pickle'), 'wb') as f:
        pickle.dump(corpus, f)
    print('All done.')
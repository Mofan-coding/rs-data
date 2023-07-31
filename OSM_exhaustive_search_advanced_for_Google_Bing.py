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
import http

import rasterio
import overpy
from overpy.exception import OverpassRuntimeError, OverpassBadRequest, OverpassUnknownContentType

from utils import *

start_i = 12501
total_segments = 4
part = '_20'
remainder = 3
skipped_indices = set([])
subset_start, subset_end = None, None # not inclusive
grid_points_file_path = 'results/sampling/grid_points_involved_in_targeted_search_20230616.pickle'
final_result_save_path = '/home/ubuntu/projects/data/wild/checkpoint/exhaustive_search_Google_Bing_20230616' # save ckpt & corpus
load_old_ckpt = True
intermediate_result_save_path = None # if specified, save pre-fitering results (which are very big)
print(part, subset_start, subset_end, total_segments, part, remainder)

lat_ori, lon_ori = 90, -180
dlat, dlon = -0.01, 0.01

def is_target(obj, targeted_tags):
    """To be a target, the object must contain at least one tag in targeted_tags)"""
    for k in obj.tags:
        v = obj.tags[k]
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


def zoom_level_to_resolution(zoom_level, lat):
    C = 156543.03392
    return C * np.cos(np.deg2rad(lat)) / (2. ** zoom_level)

def resolution_to_zoom_level(resolution, lat):
    C = 156543.03392
    return np.log2(C * np.cos(np.deg2rad(lat)) / resolution)


def determine_coords(obj):
    """
    For a way, return the (lat, lon) at the middle point.
    For an area, return its bbox.
    For a node, return its (lat, lon).
    """
    if type(obj) == EfficientWay:
        selected_idx = len(obj) // 2
        lat = obj.lat_list[selected_idx]
        lon = obj.lon_list[selected_idx]
        return (lat, lon)
    elif type(obj) == EfficientArea:
        return (min(obj.lon_list), min(obj.lat_list),  max(obj.lon_list), max(obj.lat_list))
    elif type(obj) == EfficientNode:
        return obj.coord
    raise ValueError("Illegal input type!")


def get_appropriate_zoom_levels(obj, targeted_tags, img_side_length_min=100, img_side_length_max=640, 
                                dist_func=geodesic):
    zoom_level_dict = {}
    if not is_target(obj, targeted_tags):
        return zoom_level_dict
    coords = determine_coords(obj)
    primary_tag, tag_required_resolutions = get_required_resolutions(obj, targeted_tags)
    
    if len(coords) == 2: # ways or nodes
        center_lat = coords[0]
        required_resolution_primary = tag_required_resolutions[primary_tag]
        for source in ['google', 'bing']:
            for z in range(1, 22):
                resolution = zoom_level_to_resolution(z, center_lat)
                if resolution <= required_resolution_primary: # primary tag must be visible at this resolution
                    for tag in tag_required_resolutions:
                        if resolution <= tag_required_resolutions[tag]:
                            if not tag in zoom_level_dict:
                                zoom_level_dict[tag] = {}
                            if not source in zoom_level_dict[tag]:
                                zoom_level_dict[tag][source] = []
                            zoom_level_dict[tag][source].append(z)
    
    else: # area
        lon_w, lat_s, lon_e, lat_n = coords
        center_lat = 0.5 * (lat_s + lat_n)
        width = 0.5 * (dist_func((lat_n, lon_w), (lat_n, lon_e)).meters +\
                   dist_func((lat_s, lon_w), (lat_s, lon_e)).meters) 
        height = dist_func((lat_s, lon_w), (lat_n, lon_w)).meters # in meters
        max_resolution = min(width / img_side_length_min, height / img_side_length_min)
        min_resolution = max(width / img_side_length_max, height / img_side_length_max)
        for tag in tag_required_resolutions:
            # for an area, as long as an tag is a targeted one, include it 
            # i.e., no matter what its required resolution is.
            for source in ['google', 'bing']:
                for z in range(1, 22):
                    resolution = zoom_level_to_resolution(z, center_lat)
                    if min_resolution <= resolution <= max_resolution:
                        if not tag in zoom_level_dict:
                            zoom_level_dict[tag] = {}
                        if not source in zoom_level_dict[tag]:
                            zoom_level_dict[tag][source] = []
                        zoom_level_dict[tag][source].append(z)
    return zoom_level_dict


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
    
    with open('results/tag_resolution_modification_for_Google_Bing.pickle', 'rb') as f:
        correction_dict = pickle.load(f)
    
    cnt = 0
    df_target_num_sub = pd.read_csv('results/proposed_tags_to_download_20230422_resolution_predicted_filtered.csv')
    targeted_tag_dict = dict()
    for i in tqdm(df_target_num_sub.index):
        k = df_target_num_sub.loc[i, 'key']
        v = df_target_num_sub.loc[i, 'value']
        required_resolution = df_target_num_sub.loc[i, 'resolution_predicted']
        total_count = df_target_num_sub.loc[i, 'count_all']
        target_num = df_target_num_sub.loc[i, 'target_num']
        # modification for Google/Bing API
        if (k, v) in correction_dict:
            assert required_resolution == 1 and correction_dict[(k, v)] > 1
            required_resolution = correction_dict[(k, v)]
            cnt += 1
        targeted_tag_dict[(k, v)] = (total_count, target_num, required_resolution) # required info
    print('Number of tags for which resolution is modified:', cnt)
        
    if load_old_ckpt and exists(join(final_result_save_path, 'ckpt' + part + '.pickle')) and exists(join(final_result_save_path, 'corpus' + part + '.pickle')):
        with open(join(final_result_save_path, 'ckpt' + part + '.pickle'), 'rb') as f:
            ckpt = pickle.load(f)
        with open(join(final_result_save_path, 'corpus' + part + '.pickle'), 'rb') as f:
            corpus = pickle.load(f)
        print('Loaded existing checkpoints.')
        print('# existing covered objects:', len(corpus), '# existing covered tags:', len(ckpt))
    else:
        # initialize corpus and ckpt
        corpus = dict() # obj.id -> obj
        ckpt = dict() # tag -> a set of obj.id
        print('Initialized new checkpoint.')
    
    api = overpy.Overpass(url='https://maps.mail.ru/osm/tools/overpass/api/interpreter')
#     api = overpy.Overpass()
    
    error_i_set = set()
    
    for i in tqdm(range(start_i, len(sampled_xy))):
        x, y = sampled_xy[i] # x -> lat, y -> lon
        grid = (x, y)
        lat_n = lat_ori + dlat * x
        lat_s = lat_ori + dlat * (x + 1)
        lon_w = lon_ori + dlon * y
        lon_e = lon_ori + dlon * (y + 1)
        grid_bbox = (lat_s, lon_w, lat_n, lon_e)
        
        success = False
        try:
            relations, ways, nodes = get_relation_way_node(api, grid_bbox, None, print_query=False)
            # save intermediate results
            if intermediate_result_save_path is not None:
                results = {'nodes': nodes, 'ways': ways, 'relations': relations}
                fname = str(x) + '_' + str(y) + '.pickle'
                with open(join(intermediate_result_save_path, fname), 'wb') as f:
                    pickle.dump(results, f)
            success = True

        except OverpassRuntimeError:
            error_i_set.add(i)
            print('OverpassRuntimeError:', i, 'Skip filtering step')
            continue
            
        except OverpassBadRequest:
            error_i_set.add(i)
            print('OverpassBadRequest:', i, 'Skip filtering step')
            continue
            
        except OverpassUnknownContentType:
            error_i_set.add(i)
            print('OverpassUnknownContentType:', i, 'Skip filtering step')
            continue
            
        except http.client.IncompleteRead:
            error_i_set.add(i)
            print('IncompleteRead:', i, 'Skip filtering step')
            continue
            
        except TimeoutError:
            error_i_set.add(i)
            print('TimeoutError:', i, 'Skip filtering step')
            continue
        
        except ConnectionResetError:
            print('Connection Reset Error. Waiting and then retry:', i)
            time.sleep(5)
            try:
                relations, ways, nodes = get_relation_way_node(api, grid_bbox, None, print_query=False)
                # save intermediate results
                if intermediate_result_save_path is not None:
                    results = {'nodes': nodes, 'ways': ways, 'relations': relations}
                    fname = str(x) + '_' + str(y) + '.pickle'
                    with open(join(intermediate_result_save_path, fname), 'wb') as f:
                        pickle.dump(results, f)
                success = True
            except:
                error_i_set.add(i)
                print('Retried and fail again. Skip it:', i)
                
        if not success:
            continue

        ##### filtering step
        # Note: skip relations for now!
        for way in ways:
            if not is_target(way, targeted_tag_dict): # skip non-target objects
                continue
            if 'location' in way.tags and way.tags['location'] == 'underground': # underground objects are invisible
                continue
            if is_area(way): # the way is closed (first node == last node)
                obj = EfficientArea(way)
            else:
                obj = EfficientWay(way, bbox=grid_bbox)
            if obj.id is None: # not within grid_bbox
                continue
            available_zoom_levels = get_appropriate_zoom_levels(obj, targeted_tag_dict, 
                                                                img_side_length_min=100, img_side_length_max=590, 
                                                                dist_func=great_circle)
            if available_zoom_levels:
                obj.grid = grid
                corpus[obj.id] = obj
                for tag in available_zoom_levels:
                    if not tag in ckpt:
                        ckpt[tag] = {}
                    ckpt[tag][obj.id] = available_zoom_levels[tag]

        for node in nodes:
            if not is_target(node, targeted_tag_dict): # skip non-target objects
                continue
            if 'location' in node.tags and node.tags['location'] == 'underground': # underground objects are invisible
                continue
            obj = EfficientNode(node, bbox=grid_bbox)
            if obj.id is None: # not within grid_bbox
                continue
            available_zoom_levels = get_appropriate_zoom_levels(obj, targeted_tag_dict, 
                                                                img_side_length_min=100, img_side_length_max=590, 
                                                                dist_func=great_circle)
            if available_zoom_levels:
                obj.grid = grid
                corpus[obj.id] = obj
                for tag in available_zoom_levels:
                    if not tag in ckpt:
                        ckpt[tag] = {}
                    ckpt[tag][obj.id] = available_zoom_levels[tag]

        # save results periodically
        if i > 0 and i % 500 == 0:
            print('Step:', i, '# objects covered:', len(corpus), '# tags covered:', len(ckpt))
            with open(join(final_result_save_path, 'ckpt' + part + '.pickle'), 'wb') as f:
                pickle.dump(ckpt, f)
            with open(join(final_result_save_path, 'corpus' + part + '.pickle'), 'wb') as f:
                pickle.dump(corpus, f)

    print('Final save:', '# objects covered:', len(corpus), '# tags covered:', len(ckpt))
    with open(join(final_result_save_path, 'ckpt' + part + '.pickle'), 'wb') as f:
        pickle.dump(ckpt, f)
    with open(join(final_result_save_path, 'corpus' + part + '.pickle'), 'wb') as f:
        pickle.dump(corpus, f)
    print('All done.')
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
import signal

import rasterio
import overpy
from overpy.exception import OverpassRuntimeError, OverpassBadRequest, OverpassUnknownContentType

from utils import *

# config
count_cutoff = 10000
max_try = 100000000
result_save_path = '/home/ubuntu/projects/data/wild/checkpoint/targeted_search_Google_Bing_20230615'
part = '_6'
total_segments = 3
remainder = 1
load_old_ckpt = True
start_i = 0

print(part, remainder, '/', total_segments, start_i)

earliest_year = 2014 # earliest year of images to consider
lat_ori, lon_ori = 90, -180
dlat, dlon = -0.01, 0.01
geo_transform = rasterio.Affine(0.01, 0, -180, 0, -0.01, 90) 
inv_geotransform = ~geo_transform


def get_available_grid_points(required_resolution, tag_dist_map=None):
    if required_resolution >= 10: # global coverage
        if tag_dist_map is None:
            return np.ones([180, 360])
        else:
            return tag_dist_map
    
    if tag_dist_map is None:
        return resolution2availability_map[required_resolution]
    else:
        return resolution2availability_map[required_resolution] & tag_dist_map


def timeout(seconds, error_message='Function call timed out'):
    def decorator(func):
        def _handle_timeout(signum, frame):
            raise TimeoutError(error_message)

        def wrapper(*args, **kwargs):
            signal.signal(signal.SIGALRM, _handle_timeout)
            signal.alarm(seconds)
            try:
                result = func(*args, **kwargs)
            finally:
                signal.alarm(0)
            return result

        return wrapper
    return decorator

@timeout(70)
def targeted_search(selected_tags, search_whole_world=False, grid_point=None):
    if search_whole_world == True or grid_point is None:
        grid_bbox = (-90, -180, 90, 180)
        return get_relation_way_node(api, grid_bbox, selected_tags, print_query=False)
    
    x, y = grid_point
    lat_n = lat_ori - 1. * x
    lat_s = lat_ori - 1. * (x + 1)
    lon_w = lon_ori + 1. * y
    lon_e = lon_ori + 1. * (y + 1)
    grid_bbox = (lat_s, lon_w, lat_n, lon_e)
    return get_relation_way_node(api, grid_bbox, selected_tags, print_query=False)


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


def collect_visible_objects_for_Google_Bing(k, v, required_resolution, relations, ways, nodes, corpus, ckpt):
    """
    Update corpus and ckpt in-place. 
    """
    target_tags = [(k, v)]
    if (k, v) not in ckpt:
        ckpt[(k, v)] = set()

    # Note: skip relations for now!
    for way in ways:
        if not is_target(way, target_tags): # skip non-target objects
            continue
        if 'location' in way.tags and way.tags['location'] == 'underground': # underground objects are invisible
            continue
        if is_area(way): # the way is closed (first node == last node)
            a = EfficientArea(way)
            if a.id not in corpus and a.id not in downloaded_obj_set:
                corpus[a.id] = a
                ckpt[(k, v)].add(a.id)

        else: # the way is not closed (first node != last node)
            w = EfficientWay(way)
            if w.id not in corpus and w.id not in downloaded_obj_set:
#                     if len(w) >= 100:
#                         print('Long way:', len(w))
                corpus[w.id] = w
                ckpt[(k, v)].add(w.id)

    for node in nodes:
        if not is_target(node, [(k, v)]): # skip non-target objects
            continue
        if 'location' in node.tags and node.tags['location'] == 'underground': # underground objects are invisible
            continue
        n = EfficientNode(node)
        if n.id not in corpus and n.id not in downloaded_obj_set:
            corpus[n.id] = n
            ckpt[(k, v)].add(n.id)
            
            
if __name__ == "__main__":
    augment_rate = 4. # if the count of objects per tag surpass augment_rate * target numbers, then stop populating
    df_target = pd.read_csv('results/proposed_tags_to_download_20230422_resolution_predicted_filtered.csv')
    df_target = df_target.sort_values(['count_all', 'key', 'value'])
    df_target = df_target.reset_index(drop=True)
    
    # objects used in the training and validation sets
    data_dir = '/home/ubuntu/projects/data/wild/dataset'
    downloaded_obj_set = set()
    for folder in ['meta2', 'meta3', 'meta_val', 'meta_val_2']:
        meta_dir = join(data_dir, folder)
        for fname in tqdm(os.listdir(meta_dir)):
            if fname.endswith('pickle'):
                if fname.endswith('_unavailable.pickle'):
                    continue
                meta_path = join(meta_dir, fname)
                with open(meta_path, 'rb') as f:
                    meta = pickle.load(f)
                downloaded_obj_set.add(meta['center'].id)
                for oid in meta['surroundings']:
                    downloaded_obj_set.add(oid)
    print('# objects already used in the previous training and validation sets:', len(downloaded_obj_set))
    
    # correct required resolutions for tags
    with open('results/tag_resolution_modification_for_Google_Bing.pickle', 'rb') as f:
        correction_dict = pickle.load(f)
        
    cnt = 0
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
            cnt += 1
        targeted_tag_dict[(k, v)] = (total_count, target_num, required_resolution) # required info
        
    # geospatial distribution map for each tag (so far only consider tags with count_all >= 1000)
    with open('/home/ubuntu/projects/data/OSM_tags/tag_distribution_maps.pickle', 'rb') as f:
        tag_dist_map_dict = pickle.load(f)
        
    if load_old_ckpt and exists(join(result_save_path, 'ckpt' + part + '.pickle')) and exists(join(result_save_path, 'corpus' + part + '.pickle')):
        with open(join(result_save_path, 'ckpt' + part + '.pickle'), 'rb') as f:
            ckpt = pickle.load(f)
        with open(join(result_save_path, 'corpus' + part + '.pickle'), 'rb') as f:
            corpus = pickle.load(f)
        print('Loaded existing checkpoints.')
    else:
        # initialize corpus and ckpt
        corpus = dict() # obj.id -> obj
        ckpt = dict() # tag -> a set of obj.id
        print('Initialized new checkpoint.')
    
    # initialize state dict
    with open(join(result_save_path, 'init_status_dict.pickle'), 'rb') as f:
        status_dict = pickle.load(f)
        
    ####### This determine the task!!! #######
    tags_to_explore = []
#     for i in df_target[(df_target['count_all'] >= 100) & (df_target['count_all'] <= 2e6)].index:
    for i in df_target[(df_target['count_all'] >= 10) & (df_target['count_all'] < 100)].index:
        k = df_target.loc[i, 'key']
        v = df_target.loc[i, 'value']
    #     if (k, v) in covered_tags:
    #         continue
        if (k, v) in status_dict and status_dict[(k, v)] > 0:
            tags_to_explore.append((k, v))
    random.seed(27)
    random.shuffle(tags_to_explore)
    
    tags_to_explore_sub = []
    # for different parts
    for i, tag in enumerate(tags_to_explore):
        if i % total_segments == remainder:
            tags_to_explore_sub.append(tag)
    print('Total number of tags to explore:', len(tags_to_explore_sub))
    #################################################
    
    api = overpy.Overpass()
    error_set = set()
    
    progress_bar = tqdm(range(start_i, len(tags_to_explore_sub)))
    
    for j in progress_bar:
        k, v = tags_to_explore_sub[j]
        total_count, _, required_resolution = targeted_tag_dict[(k, v)]
        remaining_amount = status_dict[(k, v)]
        if total_count < count_cutoff: # total object count is not huge, so search the whole world
            success = True
            try:
                relations, ways, nodes = targeted_search(selected_tags=[{k: v}], search_whole_world=True)
            except OverpassRuntimeError:
                error_set.add((k, v))
                print('OverpassRuntimeError:', (k, v), 'Skip filtering step')
                success = False
            except TimeoutError as te:
                error_set.add((k, v))
                print('TimeoutError:', (k, v), te, 'Skip filtering step')
                success = False
            except OverpassBadRequest as re:
                print('OverpassBadRequest:', (k, v), re, 'Skip filtering step')
                success = False
            except OverpassUnknownContentType as ue:
                print('OverpassUnknownContentType:', (k, v), ue, 'Skip filtering step')
                success = False
            if success:
                collect_visible_objects_for_Google_Bing(k, v, required_resolution, relations, ways, nodes, corpus, ckpt)
                progress_bar.set_description(f"{(k, v)}, Got: {len(ckpt[k, v])}, Left: {remaining_amount - len(ckpt[k, v])}")
        else:
            if (k, v) in tag_dist_map_dict:
                available_grids = get_available_grid_points(100, tag_dist_map=tag_dist_map_dict[(k, v)])
    #         else:
    #             available_grids = get_available_grid_points(100, tag_dist_map=None)
                available_grids = list(zip(*np.where(available_grids)))
                random.shuffle(available_grids)
                total_try = min(len(available_grids), max_try)
                progress_bar.set_description(f"Checking {total_try} grids...")
                for i in range(total_try): # restrict the maximum number of tries
                    try:
                        relations, ways, nodes = targeted_search(selected_tags=[{k: v}], grid_point=available_grids[i])
                    except OverpassRuntimeError:
                        print('OverpassRuntimeError:', (k, v), 'at grid point', available_grids[i] ,'Skip filtering step')
                        continue
                    except TimeoutError as te:
                        print('TimeoutError:', (k, v), 'at grid point', available_grids[i] ,'Skip filtering step')
                        continue
                    except OverpassBadRequest as re:
                        print('OverpassBadRequest:', (k, v), 'at grid point', available_grids[i], 'Skip filtering step')
                        continue
                    except OverpassUnknownContentType as ue:
                        print('OverpassUnknownContentType:', (k, v), 'at grid point', available_grids[i], 'Skip filtering step')
                        continue
                    collect_visible_objects_for_Google_Bing(k, v, required_resolution, relations, ways, nodes, corpus, ckpt)
                    if i >= 3 and len(ckpt[k, v]) > remaining_amount: # early stop
                        break
            else:
                print('Skip', (k, v), 'because its tag distribution map is not available.')
            if (k, v) in ckpt:
                progress_bar.set_description(f"{(k, v)}, Got: {len(ckpt[(k, v)])}, Left: {remaining_amount - len(ckpt[(k, v)])}")
        progress_bar.refresh()
        
        # save results periodically
        if j > 0 and j % 200 == 0:
            print('Step:', j, '# objects covered:', len(corpus), '# tags covered:', len(ckpt))
            with open(join(result_save_path, 'ckpt' + part + '.pickle'), 'wb') as f:
                pickle.dump(ckpt, f)
            with open(join(result_save_path, 'corpus' + part + '.pickle'), 'wb') as f:
                pickle.dump(corpus, f)

    print('Final save:', '# objects covered:', len(corpus), '# tags covered:', len(ckpt))
    with open(join(result_save_path, 'ckpt' + part + '.pickle'), 'wb') as f:
        pickle.dump(ckpt, f)
    with open(join(result_save_path, 'corpus' + part + '.pickle'), 'wb') as f:
        pickle.dump(corpus, f)
    print('All done.')
    
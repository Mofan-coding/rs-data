import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from os.path import join, exists
import io
import urllib.parse
import random
import pickle
import imageio
from geopy.distance import geodesic, great_circle
import time
import signal

import rasterio
import overpy
from overpy.exception import OverpassRuntimeError, OverpassBadRequest

from utils import *

# configs
count_cutoff = 10000
max_try = 100000000
result_save_path = '/home/ubuntu/projects/data/wild/checkpoint/targeted_search_20230730' # save ckpt & corpus
total_partitions = 4
part = '_7'
part_id = int(part.strip('_')) - 4
load_old_ckpt = True
start_i = 3401
print(part, part_id, start_i)

earliest_year = 2014 # earliest year of images to consider
lat_ori, lon_ori = 90, -180
dlat, dlon = -0.01, 0.01
geo_transform = rasterio.Affine(0.01, 0, -180, 0, -0.01, 90) 
inv_geotransform = ~geo_transform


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


# low-res availability map (1º x 1º)
lowres_availability_map_dict = {}
lowres_map_dir = '/home/ubuntu/projects/data/wild/EarthEngine_image_availability_maps/lowres'
for c in collection_names:
    lowres_availability_map_dict[c] = {}
    folder = c.replace('/', '__')
    for year in range(earliest_year, 2023):
        if exists(join(lowres_map_dir, folder, str(year) + '.npy')):
            lowres_availability_map_dict[c][year] = np.load(join(lowres_map_dir, folder, str(year) + '.npy'))
    if exists(join(lowres_map_dir, folder, 'all.npy')):
        lowres_availability_map_dict[c]['all'] = np.load(join(lowres_map_dir, folder, 'all.npy'))
        
        
# high-res availability map (0.01ºx0.01º)
# For each image collection and each year, get the set of 0.01ºx0.01º grids where images are available
print("Constructing high-resolution image availability maps:")
availability_map_dir = '/home/ubuntu/projects/data/wild/EarthEngine_image_availability_maps'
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

# resolution info for every image collection
with open(join(availability_map_dir, 'image_collection_meta_info.pickle'), 'rb') as f:
    meta_info = pickle.load(f)
    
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

# required resolution -> a binary array of size (180, 360) indicating whether images are available at each location 
# with the required resolution.
resolution2availability_map = {}
for required_resolution in [0.1, 0.2, 0.6, 1]:
    availability_map = np.zeros([180, 360]).astype(np.uint8)
    for c in lowres_availability_map_dict:
        for year in lowres_availability_map_dict[c]:
            resolution = get_resolution_info(c, year, resolution_info)
            if resolution <= required_resolution:
                availability_map = availability_map | np.uint8(lowres_availability_map_dict[c][year] > 0)
    resolution2availability_map[required_resolution] = availability_map
    
    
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


@timeout(100)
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


def is_visible(coords, resolution_info, availability_map_dict, required_resolution=None,
               img_side_length_min=None, img_side_length_max=None, dist_func=great_circle):
    if len(coords) == 4: # for area
        assert img_side_length_min is not None and img_side_length_max is not None
        # bbox center
        lon_w, lat_s, lon_e, lat_n = coords
        lat = 0.5 * (lat_s + lat_n)
        lon = 0.5 * (lon_w + lon_e)
        width = 0.5 * (dist_func((lat_n, lon_w), (lat_n, lon_e)).meters +\
                   dist_func((lat_s, lon_w), (lat_s, lon_e)).meters) 
        height = dist_func((lat_s, lon_w), (lat_n, lon_w)).meters # in meters
        ub = min(width / img_side_length_min, height / img_side_length_min)
        lb = max(width / img_side_length_max, height / img_side_length_max)
        
    if len(coords) == 2: # for way/node
        assert required_resolution is not None 
        lat, lon = coords
        lb, ub = 0, required_resolution # lower/upper bounds of resolution
    
    if lb <= 10 <= ub: # Sentinel (assuming global coverage)
        return True, 'Sentinel'
    if lb <= 30 <= ub: # Landsat (assuming global coverage)
        return True, 'Landsat'
    
    y, x = inv_geotransform * (lon, lat) # (lat, lon) -> (x, y) in 0.01ºx0.01º grids
    y, x = int(y), int(x)
    
    for c in availability_map_dict:
        for year in availability_map_dict[c]: # descending order of years
            resolution = get_resolution_info(c, year, resolution_info)
            if not lb <= resolution <= ub:
                continue
            if (x, y) in availability_map_dict[c][year]:
                return True, c
    
    return False, None


def collect_visible_objects(k, v, required_resolution, relations, ways, nodes, corpus, ckpt):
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
            obj_bbox = determine_bbox(a)
            visibility, c = is_visible(obj_bbox, resolution_info, availability_map_dict, 
                                    img_side_length_min=75, 
                                    img_side_length_max=1000, 
                                    dist_func=great_circle)
            if visibility:
                if a.id not in corpus and a.id not in downloaded_obj_set:
                    corpus[a.id] = a
                    ckpt[(k, v)].add(a.id)

        else: # the way is not closed (first node != last node)
            w = EfficientWay(way)
            selected_idx = len(w) // 2
            lat = w.lat_list[selected_idx]
            lon = w.lon_list[selected_idx]
            visibility, c = is_visible([lat, lon], resolution_info, availability_map_dict, 
                                    required_resolution=required_resolution,
                                    dist_func=great_circle)
            
            if visibility:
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
        visibility, c = is_visible(n.coord, resolution_info, availability_map_dict, 
                                required_resolution=required_resolution,
                                dist_func=great_circle)
            
        if visibility:
            if n.id not in corpus and n.id not in downloaded_obj_set:
                corpus[n.id] = n
                ckpt[(k, v)].add(n.id)
                

if __name__ == "__main__":
#     augment_rate = 1.4 # if the count of objects per tag surpass augment_rate * target numbers, then stop populating
    df_target = pd.read_csv('results/proposed_tags_to_download_20230422_resolution_predicted_filtered.csv')
    df_target = df_target.sort_values(['count_all', 'key', 'value'])
    df_target = df_target.reset_index(drop=True)
    
#     # objects that are already covered
#     with open('/home/ubuntu/projects/data/wild/checkpoint/task_files/downloading_task_20230509.pickle', 'rb') as f:
#         task_list = pickle.load(f)
#     downloaded_obj_set = set([x[0] for x in task_list])
    # objects used in the training and validation sets
    with open('/home/ubuntu/projects/data/wild/dataset/covered_obj_id_for_2_3_val_val2.pickle', 'rb') as f:
        downloaded_obj_set = pickle.load(f)
    print('# objects used in the training and validation sets:', len(downloaded_obj_set))

    targeted_tag_dict = dict()
    for i in df_target.index:
        k = df_target.loc[i, 'key']
        v = df_target.loc[i, 'value']
        required_resolution = df_target.loc[i, 'resolution_predicted']
        total_count = df_target.loc[i, 'count_all']
        target_num = df_target.loc[i, 'target_num']
        targeted_tag_dict[(k, v)] = (total_count, target_num, required_resolution) # required info
        
    # geospatial distribution map for each tag (so far only consider tags with count_all >= 1000)
    with open('/home/ubuntu/projects/data/OSM_tags/tag_distribution_maps.pickle', 'rb') as f:
        tag_dist_map_dict = pickle.load(f)
        
    if load_old_ckpt and exists(join(result_save_path, 'ckpt' + part + '.pickle')) and exists(join(result_save_path, 'corpus' + part + '.pickle')):
        with open(join(result_save_path, 'ckpt' + part + '.pickle'), 'rb') as f:
            ckpt = pickle.load(f)
        with open(join(result_save_path, 'corpus' + part + '.pickle'), 'rb') as f:
            corpus = pickle.load(f)
        print('Loaded existing checkpoints')
    else:
        # initialize corpus and ckpt
        corpus = dict() # obj.id -> obj
        ckpt = dict() # tag -> a set of obj.id
        print('Initialized new checkpoint.')
        
#     # initialize state dict
#     status_dict = {}
#     for i in tqdm(df_target.index):
#         k = df_target.loc[i, 'key']
#         v = df_target.loc[i, 'value']
#         count_all = df_target.loc[i, 'count_all']
#         target_num = df_target.loc[i, 'target_num']
#         status_dict[(k, v)] = round(min(count_all, augment_rate * target_num))
    
#     # reduce the remaining amount in status_dict
#     tag_dict = {}
#     for oid, info in tqdm(task_list):
#         _, _, tags = info
#         tag_dict[oid] = info
#         for tag in tags:
#             status_dict[tag] -= 1

    with open(join(result_save_path, 'init_status_dict.pickle'), 'rb') as f:
        status_dict = pickle.load(f)
    
    ####### This determine the task!!! #######
    tags_to_explore = []
#     for i in df_target[(df_target['count_all'] >= 100) & (df_target['count_all'] < 2e6)].index:
    for i in df_target[(df_target['count_all'] >= 10) & (df_target['count_all'] < 100)].index:
        k = df_target.loc[i, 'key']
        v = df_target.loc[i, 'value']
        if (k, v) in status_dict and status_dict[(k, v)] > 0:
            tags_to_explore.append((k, v))
    random.seed(27)
    random.shuffle(tags_to_explore)
    # partition
    tags_to_explore = tags_to_explore[part_id * len(tags_to_explore) // total_partitions: (part_id+1) * len(tags_to_explore) // total_partitions]
    print('Total number of tags to explore:', len(tags_to_explore))
    ##########################################
    
    
    # reduce the remaining amount in status_dict from existing ckpt
    for k, v in status_dict:
        if (k, v) in ckpt:
            status_dict[(k, v)] = status_dict[(k, v)] - len(ckpt[(k, v)])
            
    api = overpy.Overpass()
#     api = overpy.Overpass(url='https://maps.mail.ru/osm/tools/overpass/api/interpreter')
    error_set = set()
    
#     tags_to_explore = [tag for tag in ckpt if status_dict[tag] > 0 and targeted_tag_dict[tag][0] >= count_cutoff]
#     print('Total number of tags to explore (Actual):', len(tags_to_explore))
    progress_bar = tqdm(range(start_i, len(tags_to_explore)))
    for j in progress_bar:
        k, v = tags_to_explore[j]
        total_count, _, required_resolution = targeted_tag_dict[(k, v)]
        remaining_amount = status_dict[(k, v)]
        if remaining_amount <= 0:
            continue
        if total_count < count_cutoff: # total object count is not huge, so search the whole world
#             continue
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
            if success:
                collect_visible_objects(k, v, required_resolution, relations, ways, nodes, corpus, ckpt)
                progress_bar.set_description(f"{(k, v)}, Got: {len(ckpt[(k, v)])}, Left: {remaining_amount - len(ckpt[(k, v)])}")
        else:
            if (k, v) in tag_dist_map_dict:
                available_grids = get_available_grid_points(required_resolution, tag_dist_map=tag_dist_map_dict[(k, v)])
            else:
                available_grids = get_available_grid_points(required_resolution, tag_dist_map=None)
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
                collect_visible_objects(k, v, required_resolution, relations, ways, nodes, corpus, ckpt)
                if i >= 3 and len(ckpt[(k, v)]) > remaining_amount: # early stop
                    break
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

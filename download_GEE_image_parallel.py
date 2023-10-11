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
import time
import imageio
from datetime import datetime

from utils import *
from image_download_utils import *

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import ee
from ee.ee_exception import EEException

ee.Initialize()
print('Google Earth Engine initialized.')

#################### configurations ####################
num_workers = 40
download_task_fpath = '/home/ubuntu/projects/data/wild/checkpoint/task_files/downloading_task_20230802/downloading_task_20230802_p1.pickle'
img_save_dir = '/home/ubuntu/projects/data/wild/dataset/images4'
meta_save_dir = '/home/ubuntu/projects/data/wild/dataset/meta4'
random_bbox_prob = 0.8 # use random bbox with a probability random_bbox_prob.
random_bbox_prob_lowres = 0.55 # specific prob for low-res sources (Sentinel, Landsat)
img_format = '.jpg' # dot must be included!
assert img_format[0] == '.'
print(download_task_fpath)
print(img_save_dir)
print(meta_save_dir)

random_bbox_generator = RandomBBoxGenerator(
    mean_side_length=224,
    std_dev_for_point=50,
    std_dev_for_area=200,
    max_side_length_for_point=300,
    min_side_length_for_point=168,
    max_side_length_for_area=1500,
    min_side_length_for_area=150,
    alpha=1.5,
    beta=0.25,
    max_ratio_for_area=2,
    min_fraction_for_point=1/3,
    n_try=20,
)

deterministic_bbox_generator = DeterministicBBoxGenerator(side_length=224)

##### fixed configurations #####
earliest_year = 2014 # earliest year of images to consider
lat_ori, lon_ori = 90, -180
dlat, dlon = -0.01, 0.01

availability_map_dir = '/home/ubuntu/projects/data/wild/EarthEngine_image_availability_maps'

# resolution info for every image collection
with open(join(availability_map_dir, 'image_collection_meta_info.pickle'), 'rb') as f:
    meta_info = pickle.load(f)

# mapping between data source alias and collection name
src2cname = {
    "US": "USDA/NAIP/DOQQ",
    "DE": "Germany/Brandenburg/orthos/20cm",
    "FI": "Finland/SMK/V/50cm",
    "CH": "ORTHO/Switzerland/SWISSIMAGE/10cm",
    "ES": "Spain/PNOA/PNOA10",
    "P3": "SKYSAT/GEN-A/PUBLIC/ORTHO/RGB",
    "P5": "SKYSAT/GEN-A/PUBLIC/ORTHO/MULTISPECTRAL",
    "S2": "COPERNICUS/S2_SR_HARMONIZED",
    "L8": "LANDSAT/LC08/C02/T1_TOA",
    "L9": "LANDSAT/LC09/C02/T1_TOA",
    "JP": "JAXA/ALOS/AVNIR-2/ORI",
}
cname2src = {src2cname[x]: x for x in src2cname}

# mapping year to string: e.g., 2014 -> "14"
year2str = {}
for year in range(2000, 2023):
    year2str[year] = str(year)[-2:]
year2str['all'] = ''
str2year = {year2str[x]: x for x in year2str}

# weights for random sampling
cname2weight = {
    'USDA/NAIP/DOQQ': 8.,
    'Germany/Brandenburg/orthos/20cm': 8.,
    'Finland/SMK/V/50cm': 8.,
    'ORTHO/Switzerland/SWISSIMAGE/10cm': 8.,
    'Spain/PNOA/PNOA10': 8.,
    'SKYSAT/GEN-A/PUBLIC/ORTHO/RGB': 8.,
    'SKYSAT/GEN-A/PUBLIC/ORTHO/MULTISPECTRAL': 4.,
    'COPERNICUS/S2_SR_HARMONIZED': 2.,
    'LANDSAT/LC08/C02/T1_TOA': 0.8,
    'LANDSAT/LC09/C02/T1_TOA': 0.2,
    'JAXA/ALOS/AVNIR-2/ORI': 2.,
}
year2weight = {}
w = 1.0
for year in range(2012, 2024):
    year2weight[year] = w
    w *= 2
year2weight['all'] = 1.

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

# for each image collection, lower and upper bound for image pixel value clipping
# They follow the demo of Google Earth Engine
clip_bound_dict = {
    "USDA/NAIP/DOQQ": (0, 255),
    "Germany/Brandenburg/orthos/20cm": (0, 255),
    "Finland/SMK/V/50cm": (0, 255),
    "ORTHO/Switzerland/SWISSIMAGE/10cm": (0, 255),
    "SKYSAT/GEN-A/PUBLIC/ORTHO/RGB": (0, 255),
    "Spain/PNOA/PNOA10": (0, 255),
    "SKYSAT/GEN-A/PUBLIC/ORTHO/MULTISPECTRAL": (200, 6000),
    "COPERNICUS/S2_SR_HARMONIZED": (0, 0.3),
    "LANDSAT/LC08/C02/T1_TOA": (0, 0.3),
    "LANDSAT/LC09/C02/T1_TOA": (0, 0.3),
    "JAXA/ALOS/AVNIR-2/ORI": (0, 0.3),
}

##### create image collection instances #####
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

collection_dict = {} # store all image collections in a dict

for collection_name in collection_names:
    folder = collection_name.replace('/', '__')
    print('Collection:', collection_name)
    collection = ee.ImageCollection(collection_name)
    collection_dict[collection_name] = {}
    
    for year in range(earliest_year, 2023):
        start_date = str(year) + '-01-01'
        end_date = str(year) + '-12-31'
        if exists(join(availability_map_dir, folder, str(year) + '.png')):
            collection_dict[collection_name][year] = collection.filterDate(start_date, end_date)
        
        elif exists(join(availability_map_dir, folder, str(year) + '_1.png')) and \
                exists(join(availability_map_dir, folder, str(year) + '_2.png')):
            collection_dict[collection_name][year] = collection.filterDate(start_date, end_date)
        
    if exists(join(availability_map_dir, folder, 'all.png')):
        collection_dict[collection_name]['all'] = collection
        
# assume these image collections have global coverage
collection_names_global = [
    "COPERNICUS/S2_SR_HARMONIZED",
    "LANDSAT/LC08/C02/T1_TOA",
    "LANDSAT/LC09/C02/T1_TOA",
]

for collection_name in collection_names_global:
    print('Collection:', collection_name)
    collection = ee.ImageCollection(collection_name)
    collection_dict[collection_name] = {}
    for year in range(earliest_year, 2023):
        start_date = str(year) + '-01-01'
        end_date = str(year) + '-12-31'
        if "LANDSAT" in collection_name:
            cloud_cover_pct = 'CLOUD_COVER'
            # filter out cloudy images
            filtered_collection = collection.filterDate(start_date, end_date).filter(ee.Filter.lt(cloud_cover_pct, 
                                                                                                  10))
            # filter out snowy images
            filtered_collection = filtered_collection.map(filter_snowy_images)
            filtered_collection = filtered_collection.filterMetadata('snow_proportion', 'less_than', 0.5)
            
        elif "S2_" in collection_name:
            cloud_cover_pct = 'CLOUDY_PIXEL_PERCENTAGE'
            # filter out cloudy images
            filtered_collection = collection.filterDate(start_date, end_date).filter(ee.Filter.lt(cloud_cover_pct, 
                                                                                                  10))
            # filter out snowy images
            filtered_collection = filtered_collection.filter(ee.Filter.lt('SNOW_ICE_PERCENTAGE', 20))
        else:
            raise
        collection_dict[collection_name][year] = filtered_collection
        
        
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
        
# For the germany data, we need to use ee.Image instead of ee.ImageCollection
# Also, the image resolution is 0.2 instead of 0.6 (the meta information is wrong)
collection_dict['Germany/Brandenburg/orthos/20cm']['all'] = ee.Image('Germany/Brandenburg/orthos/20cm')
resolution_info['Germany/Brandenburg/orthos/20cm']['all'] = 0.2

#################### define functions ####################

def get_image(bbox, collection_name, year, collection_dict, bands=['R', 'G', 'B'], scale=1, 
             return_exact_date=False, loop_until=False):
    """
    Given a bounding box and an image collection, retrieve an image from that image
    collection. 
    """
    region = ee.Geometry.Rectangle(*bbox)
    image_collection = collection_dict[collection_name][year]
    
    if collection_name == 'Germany/Brandenburg/orthos/20cm':
        url = image_collection.getDownloadUrl({
                'bands': bands,
                'region': region, 
                'scale': scale,
                'format': 'NPY'
            })
        response = requests.get(url)
        data = np.load(io.BytesIO(response.content))
        data = np.array(data.tolist())
        if data.max() > 0: # valid image (i.e., not completely black)
            if return_exact_date:
                return data, (None, None, None, None, None) # no date info available for this collection
            else:
                return data, (None) # no date info available for this collection
    
    else:
        filtered_collection = image_collection.filterBounds(region)
        if loop_until:
            # if loop_until == True, check all images in the filtered collection until a valid image is found
            collection_size = filtered_collection.size()
            image_list = filtered_collection.toList(collection_size)
            total_image_cnt = collection_size.getInfo()
#             print('Total image count of', collection_name, ':', total_image_cnt)
            for i in range(total_image_cnt):
                try:
                    img = ee.Image(image_list.get(i))
                    url = img.getDownloadUrl({
                        'bands': bands,
                        'region': region, 
                        'scale': scale,
                        'format': 'NPY'
                    })
                    response = requests.get(url)
                    data = np.load(io.BytesIO(response.content))
                    data = np.array(data.tolist())
                    if data.max() > 0: # a valid image is found (i.e., not completely black)
                        if return_exact_date:
                            acquisition_time_millis = img.get('system:time_start') # in milliseconds
                            acquisition_time = datetime.fromtimestamp(acquisition_time_millis.getInfo() / 1000)
                            exact_date = (acquisition_time.year, acquisition_time.month, acquisition_time.day, 
                                          acquisition_time.hour, acquisition_time.minute)
                            return data, exact_date
                        else:
                            return data, (year)
                
                except KeyboardInterrupt:
                    # Handle the KeyboardInterrupt exception
                    print("KeyboardInterrupt occurred, exiting...")
                    raise

                except Exception as e:
                    print(f"An error occurred during looping: {e}")
        
        else:
            # if loop_until == False, just return the first image, which can save a lot of time
            try:
                img = filtered_collection.first()                
                url = img.getDownloadUrl({
                    'bands': bands,
                    'region': region, 
                    'scale': scale,
                    'format': 'NPY'
                })
                response = requests.get(url)
                data = np.load(io.BytesIO(response.content))
                data = np.array(data.tolist())
                if data.max() > 0: # valid image (i.e., not completely black)
                    if return_exact_date:
                        acquisition_time_millis = img.get('system:time_start') # in milliseconds
                        acquisition_time = datetime.fromtimestamp(acquisition_time_millis.getInfo() / 1000)
                        exact_date = (acquisition_time.year, acquisition_time.month, acquisition_time.day, 
                                      acquisition_time.hour, acquisition_time.minute)
                        return data, exact_date
                    else:
                        return data, (year)

            except KeyboardInterrupt:
                # Handle the KeyboardInterrupt exception
                print("KeyboardInterrupt occurred, exiting...")
                raise

            except Exception as e:
                print(f"An error occurred when retrieving the first image: {e}")

    return None, None


def get_image_from_coords(coords, available_collection_years, bbox_generator, 
                          zoom_in_only=False, zoom_out_only=False, try_once=False):
    """
    coords: (lat, lon) for Way/Node. bbox for Area.
    available_collection_years: a dict. collection_name -> a list of available years
    bbox_generator: an instance of either RandomBBoxGenerator or DeterministicBBoxGenerator
    try_once: if True, try only one (collection_name, year) combination. Else, try every combinations until found
    """
    available_collections = list(available_collection_years)
    n_trials = 0
    resolution2bbox = {} # cache for bbox (randomly generating bbox is time-consuming)
    while len(available_collections) > 0:
        c = random.choices(available_collections, weights=[cname2weight[x] for x in available_collections], k=1)[0]
        available_years = available_collection_years[c]
        while len(available_years) > 0:
            year = random.choices(available_years, weights=[year2weight[x] for x in available_years], k=1)[0]
            resolution = get_resolution_info(c, year, resolution_info)
            if resolution in resolution2bbox:
                bbox = resolution2bbox[resolution]
            else:
                bbox = bbox_generator.get_bbox(coords, resolution, zoom_in_only=zoom_in_only, 
                                               zoom_out_only=zoom_out_only)
                resolution2bbox[resolution] = bbox
            loop_until = 'SKYSAT' in c
            return_exact_date = 'NAIP' in c or 'SKYSAT' in c or 'LANDSAT' in c or 'S2_SR' in c
            img, acquisition_time = get_image(bbox, c, year, collection_dict, bands=bands_dict[c], 
                                              scale=resolution, return_exact_date=return_exact_date, 
                                              loop_until=loop_until)
            n_trials += 1
            if img is not None or try_once:
                if n_trials == 1:
                    success_code = 'Tried once and found'
                else:
                    success_code = 'Tried many times and found'
#                 print('# trials:', n_trials, ', Found:)')
                clip_low, clip_high = clip_bound_dict[c]
                img = image_scaling(img, c, clip_low=clip_low, clip_high=clip_high)
                return img, acquisition_time, (c, year, bbox), success_code
            available_years.remove(year)
        available_collections.remove(c)
#     print('# trials:', n_trials, ', Still not found:(')
    
    if n_trials == 1:
        success_code = 'Tried once and not found'
    else:
        success_code = 'Tried many times and not found'
    return None, None, None, success_code


def is_downloaded(oid, available_collection_years, meta_save_dir):
    """If the meta file exists downloaded, then it is downloaded."""
    for c in available_collection_years:
        for year in available_collection_years[c]:
            fname = oid + '_' + cname2src[c] + '_' + year2str[year] + '.pickle'
            if exists(join(meta_save_dir, fname)):
                return True
    if exists(join(meta_save_dir, oid + '_unavailable.pickle')): # if unavailable, still considered as downloaded
        return True
    return False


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


def download_image_from_coords(tup):
    if now_quit == True:
        return "!!QUIT!!"
    oid, obj, available_collection_years = tup
    coords = determine_coords(obj) # len(coords)==2 for Way and Node, len(coords)==4 for Area
    zoom_in_only, zoom_out_only = determine_zoom_in_out(obj.tags)
    lowres_only = True
    for c in available_collection_years:
        if c not in ["COPERNICUS/S2_SR_HARMONIZED", "LANDSAT/LC08/C02/T1_TOA", "LANDSAT/LC09/C02/T1_TOA"]:
            lowres_only = False
            break
    
    if lowres_only:
        p = random_bbox_prob_lowres
    else:
        p = random_bbox_prob
    
    if random.random() < p:
        img, acquisition_time, meta, _ = get_image_from_coords(coords, available_collection_years, 
                                                               random_bbox_generator, 
                                                               zoom_in_only=zoom_in_only, 
                                                               zoom_out_only=zoom_out_only, 
                                                               try_once=False)
    else:
        img, acquisition_time, meta, _ = get_image_from_coords(coords, available_collection_years, 
                                                               deterministic_bbox_generator, 
                                                               zoom_in_only=zoom_in_only, 
                                                               zoom_out_only=zoom_out_only, 
                                                               try_once=False)
    if img is not None:
        c, year, bbox = meta
        meta_info = {"bbox": bbox, "time": acquisition_time, "center": obj}
        fname = oid + '_' + cname2src[c] + '_' + year2str[year]
        imageio.imwrite(join(img_save_dir, fname + img_format), img)
        with open(join(meta_save_dir, fname + '.pickle'), 'wb') as f:
            pickle.dump(meta_info, f)
    else: # if no image is available, save a None variable into a pickle file
        fname = oid + '_unavailable'
        with open(join(meta_save_dir, fname + '.pickle'), 'wb') as f:
            pickle.dump(None, f)
    
    return fname
            

#################### program start ####################
if __name__ == "__main__":
    
    print('Program now starts ...')
    with open(download_task_fpath, 'rb') as f:
        task_list = pickle.load(f)
    print("Total # objects to be downloaded:", len(task_list))

    task_list_remaining = []
    for oid, obj, available_collection_years in tqdm(task_list):
        downloaded = is_downloaded(oid, available_collection_years, meta_save_dir)
        if not downloaded:
            task_list_remaining.append((oid, obj, available_collection_years))

    print("# remaining objects to be downloaded:", len(task_list_remaining))
    print("# workers:", num_workers)


    # executor_cls = ProcessPoolExecutor
    executor_cls = ThreadPoolExecutor

    # Download images and handle keyboard interrupts
    now_quit = False
    try:
        with executor_cls(max_workers=num_workers) as executor:
            futures = {executor.submit(download_image_from_coords, tup): tup for tup in task_list_remaining}
            # Wrap the as_completed iterator with tqdm for progress bar
            progress_bar = tqdm(as_completed(futures), total=len(task_list_remaining), unit="objects")

            for future in progress_bar:
                oid = futures[future][0]
                try:
                    result = future.result()
    #                 print(f"Got {result}")
                    progress_bar.set_description(f"Got {result}")
    #                 progress_bar.refresh()
                except Exception as e:
                    print(f"Failed to download {oid} due to {e}")
                finally:
                    progress_bar.refresh()
    except KeyboardInterrupt:
        print("Keyboard interrupt detected, shutting down workers...")
    #     executor.shutdown(wait=False)
        now_quit = True
        print("Workers terminated")

    print("All done.")

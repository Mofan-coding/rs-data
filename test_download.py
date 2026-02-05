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

##### fixed configurations #####
earliest_year = 2014 # earliest year of images to consider
lat_ori, lon_ori = 90, -180
dlat, dlon = -0.01, 0.01
availability_map_dir = "EarthEngine_image_availability_maps"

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



import imageio
from pathlib import Path
from datetime import datetime

# ----------------- config -----------------
collection_name = 'COPERNICUS/S2_SR_HARMONIZED'
year = 2021

SAVE_DIR = Path('/scratch/groups/smfletch/Mofan_RS')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

STEP_DEG = 0.01
#START_LAT, START_LON = -90.0, -180.0
START_LAT, START_LON = 37.420094, -122.183164
Y_TILES = 10   # rows (latitude)
X_TILES = 10  # cols (longitude)
# ------------------------------------------

def to_datestr(exact_date):
    """Return YYYYMMDD or '00000000'."""
    if exact_date is None:
        return "00000000"
    try:
        # tuple like (2021, 1, 9, 11, 4)
        if isinstance(exact_date, tuple) and len(exact_date) >= 3:
            y, m, d = exact_date[:3]
            return f"{int(y):04d}{int(m):02d}{int(d):02d}"
        # datetime
        if isinstance(exact_date, datetime):
            return exact_date.strftime("%Y%m%d")
        # string
        if isinstance(exact_date, str):
            for fmt in ("%Y-%m-%d","%Y/%m/%d","%Y-%m-%dT%H:%M:%S","%Y/%m/%d %H:%M:%S"):
                try:
                    return datetime.strptime(exact_date[:19], fmt).strftime("%Y%m%d")
                except Exception:
                    pass
            digits = "".join(ch for ch in exact_date if ch.isdigit())
            return digits[:8] if len(digits) >= 8 else "00000000"
        # ee.Date (duck-typed); avoid server roundtrip—skip if not tuple/datetime/str
        if hasattr(exact_date, 'format') and hasattr(exact_date, 'getInfo'):
            # If you really need the exact day, convert inside get_image and return a tuple.
            return "00000000"
    except Exception:
        pass
    return "00000000"

saved = skipped = 0

for y_idx in tqdm(list(range(Y_TILES))):
    
    lat1 = START_LAT + y_idx * STEP_DEG
    lat2 = lat1 + STEP_DEG

    for x_idx in range(X_TILES):
        lon1 = START_LON + x_idx * STEP_DEG
        lon2 = lon1 + STEP_DEG
        bbox = [lon1, lat1, lon2, lat2]

        # 1) Try to get an image. If None → skip.
        try:
            img, exact_date = get_image(
                bbox,
                collection_name,
                year,
                collection_dict,
                bands=bands_dict[collection_name],
                scale=1,
                return_exact_date=True
            )
        except Exception:
            skipped += 1
            continue

        if img is None:
            skipped += 1
            continue

        # 2) Try scale → save; any error → skip (no sampling/probing)
        try:
            clip_low, clip_high = clip_bound_dict[collection_name]
            img = image_scaling(img, collection_name, clip_low=clip_low, clip_high=clip_high)

            datestr = to_datestr(exact_date)
            if datestr == "00000000":
                skipped += 1
                continue

            out_path = SAVE_DIR / f"{x_idx}_{y_idx}_{datestr}.jpg"
            imageio.imsave(str(out_path), img)
            saved += 1

        except Exception:
            skipped += 1
            continue
print(skipped)
print(f"Saved: {saved} | Skipped: {skipped}")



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

import geopandas as gpd
from shapely.geometry import Point
from threading import Lock

OCEAN_SHP = "water_polygons.shp"  # 

    
print("Loading ocean polygons ...")
ocean_polygons = gpd.read_file(OCEAN_SHP)
print("Ocean polygons loaded.")



GEOS_LOCK = Lock()

def is_ocean(lat, lon):
    """Return True if point is in ocean (NOT lake)."""
    p = Point(lon, lat)
    # shapely / GEOS 不是线程安全的，这里加锁保护
    with GEOS_LOCK:
        return ocean_polygons.contains(p).any()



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


import ee, requests, io, numpy as np
from datetime import datetime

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






import os
import time
import random
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import imageio

# ----------------- CONFIG -----------------
collection_name = 'COPERNICUS/S2_SR_HARMONIZED'
year = 2021

SAVE_DIR = Path('/scratch/groups/smfletch/new_Mofan_RS')
SAVE_DIR.mkdir(parents=True, exist_ok=True)

STEP_DEG = 0.02
#START_LAT, START_LON = 37.420094, -122.183164

START_LAT, START_LON = -90.0, -180.0
Y_TILES = 100  # rows (latitude)
X_TILES = 100  # cols (longitude)

MAX_WORKERS = 4         # tune based on quotas / IO; try 4–16
RETRIES = 3              # per tile attempts
BACKOFF_BASE = 1.0       # seconds; exponential with jitter
# ------------------------------------------

def to_datestr(exact_date):
    """Return YYYYMMDD or '00000000'."""
    if exact_date is None:
        return "00000000"
    try:
        if isinstance(exact_date, tuple) and len(exact_date) >= 3:
            y, m, d = exact_date[:3]
            return f"{int(y):04d}{int(m):02d}{int(d):02d}"
        if isinstance(exact_date, datetime):
            return exact_date.strftime("%Y%m%d")
        if isinstance(exact_date, str):
            for fmt in ("%Y-%m-%d","%Y/%m/%d","%Y-%m-%dT%H:%M:%S","%Y/%m/%d %H:%M:%S"):
                try:
                    return datetime.strptime(exact_date[:19], fmt).strftime("%Y%m%d")
                except Exception:
                    pass
            digits = "".join(ch for ch in exact_date if ch.isdigit())
            return digits[:8] if len(digits) >= 8 else "00000000"
        # ee.Date object? skip to avoid round-trips; have get_image return a tuple instead
        if hasattr(exact_date, 'format') and hasattr(exact_date, 'getInfo'):
            return "00000000"
    except Exception:
        pass
    return "00000000"


def worker(x_idx, y_idx, bbox):
    lon1, lat1, lon2, lat2 = bbox

    # # tile center as ID
    # lat_center = (lat1 + lat2) / 2
    # lon_center = (lon1 + lon2) / 2
    # tile_tag = f"{lat_center:.5f}_{lon_center:.5f}"


    # -----------------------------------------
    # 1. Ocean Check — 四角都是海洋才 skip
    # -----------------------------------------
    corners = [
        (lat1, lon1),
        (lat1, lon2),
        (lat2, lon1),
        (lat2, lon2),
    ]

    ocean_flags = [is_ocean(lat, lon) for lat, lon in corners]

    if all(ocean_flags):
        return 'skipped', 'ocean_tile'

    # -----------------------------------------
    # 2. Already downloaded? Auto skip.
    # -----------------------------------------

    
    pattern = f"{x_idx}_{y_idx}_"
    for f in os.listdir(SAVE_DIR):
        if f.startswith(pattern) and f.endswith(".jpg"):
            return 'skipped', 'already_downloaded'
            
    # for f in os.listdir(SAVE_DIR):
    #     if f.startswith(tile_tag) and f.endswith(".jpg"):
    #         return 'skipped', 'already_downloaded'
        
    # -----------------------------------------
    # 3. Normal downloading
    # -----------------------------------------
    for attempt in range(RETRIES):
        try:
            img, exact_date = get_image(
                bbox,
                collection_name,
                year,
                collection_dict,
                bands=bands_dict[collection_name],
                scale=10,
                return_exact_date=True
            )
            if img is None:
                return 'skipped', 'no_image'

            datestr = to_datestr(exact_date)
            if datestr == "00000000":
                return 'skipped', 'bad_date'

            clip_low, clip_high = clip_bound_dict[collection_name]
            img = image_scaling(img, collection_name, clip_low=clip_low, clip_high=clip_high)

            out_path = SAVE_DIR / f"{x_idx}_{y_idx}_{datestr}.jpg"
            #out_path = SAVE_DIR / f"{tile_tag}_{datestr}.jpg"
            
            imageio.imsave(str(out_path), img)

            return 'saved', None

        except Exception:

            if attempt < RETRIES - 1:
                sleep_s = BACKOFF_BASE * (2 ** attempt) + random.random() * 0.25
                time.sleep(sleep_s)
                continue

            return 'skipped', 'error'






def generate_tiles():
    for y_idx in range(Y_TILES):
        lat1 = START_LAT + y_idx * STEP_DEG
        lat2 = lat1 + STEP_DEG
        for x_idx in range(X_TILES):
            lon1 = START_LON + x_idx * STEP_DEG
            lon2 = lon1 + STEP_DEG
            yield x_idx, y_idx, [lon1, lat1, lon2, lat2]




import time
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import random

def fmt_td(seconds: float) -> str:
    return str(timedelta(seconds=int(seconds)))

def main():
    saved = skipped = 0
    reasons = {}

    # Build tiles & shuffle
    tiles = list(generate_tiles())
    random.shuffle(tiles)
    total = len(tiles)
    processed = 0

    start = time.perf_counter()
    last_report = start
    REPORT_EVERY = 200          # 每完成多少个任务报告一次
    MIN_INTERVAL = 3.0          # 报告至少间隔多少秒，避免刷屏

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(worker, x, y, bbox) for (x, y, bbox) in tiles]
        for fut in as_completed(futs):
            status, reason = fut.result()
            processed += 1
            if status == 'saved':
                saved += 1
            else:
                skipped += 1
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1

            # —— 进度打印（节流）——
            now = time.perf_counter()
            if (processed % REPORT_EVERY == 0) and (now - last_report >= MIN_INTERVAL):
                elapsed = now - start
                rate = processed / elapsed if elapsed > 0 else 0.0
                remaining = total - processed
                eta = remaining / rate if rate > 0 else float('inf')
                print(f"[{processed}/{total}] "
                      f"elapsed={fmt_td(elapsed)} | rate={rate:.2f}/s | ETA={fmt_td(eta)} | "
                      f"saved={saved} skipped={skipped}")
                last_report = now

    elapsed = time.perf_counter() - start
    print(f"Saved: {saved} | Skipped: {skipped} | Total: {total} | "
          f"Elapsed: {fmt_td(elapsed)} | Avg rate: {(total/elapsed):.2f}/s")
    if reasons:
        print("Skip reasons:", reasons)

if __name__ == "__main__":
     main()
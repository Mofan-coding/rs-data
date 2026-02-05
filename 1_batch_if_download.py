# Update 1/1/2026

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
from datetime import timedelta
from pathlib import Path
from utils import *
from image_download_utils import *
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import ee
from ee.ee_exception import EEException
from threading import Lock
import geopandas as gpd
from shapely.geometry import Point
import traceback
import threading




ee.Initialize()
print('Google Earth Engine initialized.')




# ==============================================================================
# 1. Configuration (修改这里来跑不同的分片)
# ==============================================================================

# 分片 ID: 修改这里来决定这个脚本跑地球的哪一块
# Y轴 (纬度): 0 到 8   (对应 -90 到 90度)
# X轴 (经度): 0 到 17  (对应 -180 到 180度)
CHUNK_ID_Y = 7 # 7 中纬度， 50-70
CHUNK_ID_X = 4 # 4 -120 - -100

# 路径设置
SAVE_DIR = Path('/scratch/groups/smfletch/4new_Mofan_RS')
OCEAN_SHP = "water_polygons.shp"  # 确保文件在当前目录或提供绝对路径
SAVE_DIR.mkdir(parents=True, exist_ok=True)


# 任务参数
TILES_PER_CHUNK = 1000  # 每个分片包含 1000x1000 个格子
TILES_TO_RUN  = 1000   # ✅ 可变：测试时只跑 100x100，正式跑再改 1000
STEP_DEG = 0.02         # 分辨率
MAX_WORKERS = 3        # 线程数 (Stanford Sherlock 上建议 8-16)
RETRIES = 3             # GEE 下载重试次数

# GEE 参数
COLLECTION_NAME = 'COPERNICUS/S2_SR_HARMONIZED'
TARGET_COLLECTION_KEY = 'COPERNICUS/S2_SR_HARMONIZED'
YEAR = 2021
TARGET_YEAR = 2021
SCALE = 10
BANDS = ['B4', 'B3', 'B2'] #RGB
CLIP_BOUNDS = (0, 0.3)  # Sentinel-2 的反射率通常在 0-0.3 之间


# ==============================================================================
# 2. Ocean Check Logic 
# ==============================================================================

print("Loading ocean polygons...")
ocean_gdf = gpd.read_file(OCEAN_SHP)

# 强制坐标系对齐 EPSG:4326
if ocean_gdf.crs is None:
    print("Warning: Shapefile has no CRS. Assuming EPSG:4326.")
    ocean_gdf.set_crs(epsg=4326, inplace=True)
elif ocean_gdf.crs.to_string() != "EPSG:4326":
    print(f"Converting CRS from {ocean_gdf.crs} to EPSG:4326...")
    ocean_gdf = ocean_gdf.to_crs(epsg=4326)

print("Building spatial index...")
ocean_sindex = ocean_gdf.sindex
print("Ocean data ready.")

ocean_lock = Lock()

def is_ocean(lat, lon):
    with ocean_lock:
        p = Point(lon, lat)
        idx = list(ocean_sindex.query(p))
        if not idx:
            return False
        return ocean_gdf.iloc[idx].contains(p).any()

# def is_ocean(lat, lon):
#     p = Point(lon, lat)
#     # 1. 快速筛选
#     possible_matches = list(ocean_sindex.query(p))
#     if not possible_matches:
#         return False
#     # 2. 精确判断
#     possible_polygons = ocean_gdf.iloc[possible_matches]
#     return possible_polygons.contains(p).any()


test_pts = [
    (37.7749, -122.4194, "San Francisco"),
    (40.7128, -74.0060, "NYC"),
    (39.0, -110.0, "US inland"),
    (0.0, 0.0, "Gulf of Guinea (ocean-ish)"),
]
for lat, lon, name in test_pts:
    print(name, lat, lon, "-> is_ocean:", is_ocean(lat, lon))


# ==============================================================================
# 3. GEE Initialization & Pre-processing 
# ==============================================================================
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









# ==============================================================================
# 4. Helper Functions 
# ==============================================================================

def to_datestr(exact_date):
    if exact_date is None: return "00000000"
    try:
        if isinstance(exact_date, tuple) and len(exact_date) >= 3:
            return f"{int(exact_date[0]):04d}{int(exact_date[1]):02d}{int(exact_date[2]):02d}"
        if isinstance(exact_date, datetime):
            return exact_date.strftime("%Y%m%d")
    except: pass
    return "00000000"

# def image_scaling(img_arr, clip_low, clip_high):
#     img_arr = np.nan_to_num(img_arr)
#     img_arr = np.clip(img_arr, clip_low, clip_high)
#     img_arr = (img_arr - clip_low) / (clip_high - clip_low) * 255.0
#     return img_arr.astype(np.uint8)

def get_existing_tiles(save_dir):
    print("Scanning existing files...")
    existing = set()
    for fname in os.listdir(save_dir):
        if fname.endswith(".jpg"):
            parts = fname.split('_')
            # 格式: globalX_globalY_date.jpg
            if len(parts) >= 2:
                key = f"{parts[0]}_{parts[1]}"
                existing.add(key)
    print(f"Found {len(existing)} existing tiles.")
    return existing

EXISTING_TILES = get_existing_tiles(SAVE_DIR)


# ==============================================================================
# 5. Worker Logic & Tiling
# ==============================================================================


def worker(global_x, global_y, bbox):
    lon1, lat1, lon2, lat2 = bbox
    tile_key = f"{global_x}_{global_y}"

    if tile_key in EXISTING_TILES:
        #print('tile_key')
        return 'skipped', 'already_downloaded'

     # 2. Ocean Check (4 Corners)
    # 只要有一个角是陆地，就下载 (保留海岸线)；全海则跳过
    corners = [(lat1, lon1), (lat1, lon2), (lat2, lon1), (lat2, lon2)]
    ocean_flags = [is_ocean(lat, lon) for lat, lon in corners]
    if all(ocean_flags):
        return 'skipped', 'ocean_tile'

    # ✅ 关键：把 key error 从 try 外提前暴露
    if TARGET_COLLECTION_KEY not in bands_dict:
        return 'skipped', f'bad_collection_key_in_bands_dict:{TARGET_COLLECTION_KEY}'
    if TARGET_COLLECTION_KEY not in clip_bound_dict:
        return 'skipped', f'bad_collection_key_in_clip_dict:{TARGET_COLLECTION_KEY}'

     # 3. Download
    # 获取对应集合的参数

    target_bands = bands_dict[TARGET_COLLECTION_KEY]
    target_clip = clip_bound_dict[TARGET_COLLECTION_KEY]
    scale = 10

    for attempt in range(RETRIES):
        try:
            img_data, date_info = get_image(
                bbox,
                TARGET_COLLECTION_KEY,
                TARGET_YEAR,
                collection_dict,
                bands=target_bands,
                scale=scale,
                return_exact_date=True,
                loop_until=True
            )

            if img_data is None:
                return 'skipped', 'no_image_available'

            datestr = to_datestr(date_info)
            if datestr == "00000000":
                return 'skipped', 'bad_date'

             # Scale and Save

            #processed_img = image_scaling(img_data, target_clip[0], target_clip[1])
            processed_img = image_scaling(img_data, TARGET_COLLECTION_KEY, clip_low=target_clip[0],clip_high=target_clip[1])

            # ✅ 保存前 sanity check
            if processed_img is None:
                return 'skipped', 'processed_img_none'
            # 可选：检查 shape/dtype
            # print("processed_img", processed_img.shape, processed_img.dtype)

            filename = f"{global_x}_{global_y}_{datestr}.jpg"
            out_path = SAVE_DIR / filename
            imageio.imsave(str(out_path), processed_img)

            EXISTING_TILES.add(tile_key)
            return 'saved', str(out_path)

        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            tb = traceback.format_exc()

            # ✅ 只打印前几个 tile 的错误，避免刷屏
            if attempt == 0:
                print(f"[ERROR] tile={tile_key} bbox={bbox} attempt={attempt+1}/{RETRIES}")
                print(err)
                print(tb)

            if attempt < RETRIES - 1:
                time.sleep(1 + random.random())
                continue
            return 'skipped', err  # ✅ 把具体错误原因返回去

    return 'skipped', 'max_retries'




# def worker(global_x, global_y, bbox):
#     lon1, lat1, lon2, lat2 = bbox
#     tile_key = f"{global_x}_{global_y}"

#     # 1. Deduplication (Fast)
#     if tile_key in EXISTING_TILES:
#         return 'skipped', 'already_downloaded'

#     # 2. Ocean Check (4 Corners)
#     # 只要有一个角是陆地，就下载 (保留海岸线)；全海则跳过
#     corners = [(lat1, lon1), (lat1, lon2), (lat2, lon1), (lat2, lon2)]
#     ocean_flags = [is_ocean(lat, lon) for lat, lon in corners]
#     if all(ocean_flags):
#         return 'skipped', 'ocean_tile'

#     # 3. Download
#     # 获取对应集合的参数
#     target_bands = bands_dict[TARGET_COLLECTION_KEY]
#     target_clip = clip_bound_dict[TARGET_COLLECTION_KEY]
    
#     # Scale: S2通常用10m，Landsat用30m。这里如果你只跑S2，写死10没问题
#     # 如果要动态，可以去 resolution_info 里查，但为了简单这里默认 S2
#     scale = 10 

#     for attempt in range(RETRIES):
#         try:
#             img_data, date_info = get_image(
#                 bbox, 
#                 TARGET_COLLECTION_KEY, 
#                 TARGET_YEAR, 
#                 collection_dict,
#                 bands=target_bands, 
#                 scale=scale,
#                 return_exact_date=True, 
#                 loop_until=True # 使用你的鲁棒模式
#             )
            
#             if img_data is None:
#                 return 'skipped', 'no_image_available'
            
#             datestr = to_datestr(date_info)
#             if datestr == "00000000": return 'skipped', 'bad_date'

#             # Scale and Save
#             processed_img = image_scaling(img_data, target_clip[0], target_clip[1])
            
#             filename = f"{global_x}_{global_y}_{datestr}.jpg"
#             out_path = SAVE_DIR / filename
#             imageio.imsave(str(out_path), processed_img)
            
#             EXISTING_TILES.add(tile_key)
#             return 'saved', None

#         except Exception as e:
#             if attempt < RETRIES - 1:
#                 time.sleep(1 + random.random())
#                 continue
#             return 'skipped', 'error'

#     return 'skipped', 'max_retries'

def generate_tiles_for_chunk(cx, cy):
    start_gx = cx * TILES_PER_CHUNK
    start_gy = cy * TILES_PER_CHUNK
    global_start_lat = -90.0
    global_start_lon = -180.0
    
    print(f"Generating tiles for Chunk X={cx}, Y={cy}")
    
    # 打印 chunk 的真实 bbox（按 1000x1000）
    chunk_lon1 = global_start_lon + start_gx * STEP_DEG
    chunk_lat1 = global_start_lat + start_gy * STEP_DEG
    chunk_lon2 = global_start_lon + (start_gx + TILES_PER_CHUNK) * STEP_DEG
    chunk_lat2 = global_start_lat + (start_gy + TILES_PER_CHUNK) * STEP_DEG
    print(f"Chunk bbox (full): lon[{chunk_lon1:.2f}, {chunk_lon2:.2f}] lat[{chunk_lat1:.2f}, {chunk_lat2:.2f}]")


    
    for y_off in range(TILES_TO_RUN):
        gy = start_gy + y_off
        lat1 = global_start_lat + gy * STEP_DEG
        lat2 = lat1 + STEP_DEG
        if lat1 >= 90.0: break
        
        for x_off in range(TILES_TO_RUN):
            gx = start_gx + x_off
            lon1 = global_start_lon + gx * STEP_DEG
            lon2 = lon1 + STEP_DEG
            if lon1 >= 180.0: break
            
            yield gx, gy, [lon1, lat1, lon2, lat2]



def fmt_td(seconds: float) -> str:
    """格式化时间显示 (e.g., 0:05:23)"""
    return str(timedelta(seconds=int(seconds)))

def main():
    # ---------------------------------------------------------
    # 1. 准备任务 (Chunk Logic)
    # ---------------------------------------------------------
    # 使用 generate_tiles_for_chunk 生成当前分片的任务
    tiles = list(generate_tiles_for_chunk(CHUNK_ID_X, CHUNK_ID_Y))

    # check
    print("Total Tiles:", len(tiles))
    
    # 打印第一个 tile 的 bbox（这就是你真正要跑的区域）
    gx0, gy0, bbox0 = tiles[0]
    lon1, lat1, lon2, lat2 = bbox0
    print("FIRST TILE:", gx0, gy0, "bbox=", bbox0) # bbox0 = [lon1, lat1, lon2, lat2]
    
    # 再打印这个 tile 的四角 ocean flags
    corners = [(lat1, lon1), (lat1, lon2), (lat2, lon1), (lat2, lon2)]
    flags = [is_ocean(lat, lon) for lat, lon in corners]
    print("FIRST TILE corners ocean flags:", flags, "all_ocean?", all(flags))
    
    # 再打印 tile 中心点 ocean 判定（更直观）
    clat = (lat1 + lat2) / 2
    clon = (lon1 + lon2) / 2
    print("FIRST TILE center:", clat, clon, "is_ocean?", is_ocean(clat, clon))





    
    #random.shuffle(tiles) # 打乱顺序，避免集中请求同一区域
    
    total = len(tiles)
    print(f"Start Processing. Collection: {TARGET_COLLECTION_KEY}, Year: {TARGET_YEAR}")
    print(f"Chunk: [{CHUNK_ID_X}, {CHUNK_ID_Y}] | Total Tiles: {total}")

    # ---------------------------------------------------------
    # 2. 初始化统计变量
    # ---------------------------------------------------------
    saved = skipped = 0
    reasons = {}
    processed = 0

    start = time.perf_counter()
    last_report = start
    
    # 你的原有配置
    REPORT_EVERY = 200          # 每完成多少个任务报告一次 (建议稍微调小一点，比如50或100，如果是全球任务)
    MIN_INTERVAL = 3.0          # 报告至少间隔多少秒

    first_saved_printed = False
    first_saved_lock = threading.Lock()

    # ---------------------------------------------------------
    # 3. 多线程执行
    # ---------------------------------------------------------
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        # 注意：这里接收的是 gx (global_x), gy (global_y)
        futs = [ex.submit(worker, gx, gy, bbox) for (gx, gy, bbox) in tiles]
        
        for fut in as_completed(futs):
            status, reason = fut.result()
            processed += 1
            
            if status == 'saved':
                saved += 1
                with first_saved_lock:
                    if not first_saved_printed:
                        print(f"✨ FIRST SAVED FILE: {reason}")
                        first_saved_printed = True
            else:
                skipped += 1
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1

            # —— 进度打印（完美复刻你的逻辑）——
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

    # ---------------------------------------------------------
    # 4. 最终报告
    # ---------------------------------------------------------
    elapsed = time.perf_counter() - start
    print("\n" + "="*50)
    print(f"Task Done for Chunk [{CHUNK_ID_X}, {CHUNK_ID_Y}]")
    print(f"Saved: {saved} | Skipped: {skipped} | Total: {total} | "
          f"Elapsed: {fmt_td(elapsed)} | Avg rate: {(total/elapsed):.2f}/s")
    if reasons:
        print("Skip reasons:", reasons)
    print("="*50)

if __name__ == "__main__":
    main()





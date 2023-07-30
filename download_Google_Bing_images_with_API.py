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
from geopy.distance import geodesic, great_circle
import urllib
import urllib.request
import sys
from collections import Counter
from copy import deepcopy

from utils import *
from image_download_utils import *


download_task_fpath = '/home/ubuntu/projects/data/wild/checkpoint/task_files/downloading_task_20230621_Google_Bing_1.pickle'
img_save_dir = '/home/ubuntu/projects/data/wild/dataset/images_API_2'
meta_save_dir = '/home/ubuntu/projects/data/wild/dataset/meta_API_2'
random_bbox_prob = 0.8 # use random bbox with a probability random_bbox_prob.
random_bbox_prob_lowres = 0.55 # specific prob for low-res sources (Sentinel, Landsat)
img_format = '.jpg' # dot must be included!
assert img_format[0] == '.'
buffer = 24 # buffer for watermark

google_api_init_dict = {
#     'AIzaSyCDQrguh_qrLVtCVPxBVlJGs8a7MirStkQ': 0, # wufawutian789@gmail.com
#     'AIzaSyAqvYvMszl966SuBKLuSyhPUyU1C2q-yuA': 0, # shuiluoshichu678@gmail.com
    'AIzaSyCey0TsS7dS55cCIovR8NHsy_3vE4IziOY': 0, # zhecheng_new_1 toujimogou123@gmail.com
#     'AIzaSyA4xFLPnYY8Bv1yon2_GeIwjHsr2mVNsis': 0, # zhecheng_new_2 jifeigoutiao456@gmail.com
#     'AIzaSyDUCOsx5XCPkuAGR-F9C0mPJQsk6E-nLO8': 0, # tianyuan_old_1
#     'AIzaSyBH3iue9iH6AStflZmCy7nUIw61LwETJ0Y': 0, # rajanie_1
#     'AIzaSyC9-S_EEOJ45KEgVXsh5nrVuRpn_tliNB8': 0, # wzc1994mj@gmail.com tiger2, billing account2
#     'AIzaSyBWouXbSgA0cQNWqIQGWDoO_tE-HNRS8OM': 0, # wzc1994mj@gmail.com tiger3, billing account3
#     'AIzaSyD3154YxtAe0CL-EhcZmbuM8DKo-Il23Hc': 0, # wzc1994mj@gmail.com hyena2, billing account2
#     'AIzaSyB1GiO2u2MafmGXEDhMrPvQ1sWYxzrEHAQ': 0, # wzc1994mj@gmail.com hyena3, billing account3
}

# bing_api_init_dict = {
#    "AJ1JC1kClqO14eH4sIm0~ChodJDUcuXDGzj1PqohWpQ~AidEHiDfTbZ-kPDMkVF-ZIJ8Ay4E_5C3J5vi8sD33z6UDU-C1JNwgsi74riVJKAC": 0,
#     # gouliguojiashengsiyi6@gmail.com (Basic / Windows Application) password: glgjssy123
#     "VzkYJYQjtq9RigBPHszO~BAD0PRbXtWJYdis8rR7sUw~AiR-A4UxqNrtLKVLefKpmNMo-MyKoBTHf5smCXk5byINzBrPV9iRtcMZ8HZfkzao": 0,
#     # qiyinhuofubiquzhi6@gmail.com (Basic / Windows Application) password: glgjssy123
#     "D61heGfKaBfleCwwgVwv~zSctF0MhbsYk5KYfn_LOpQ~AsJe6JNu72WO7wkx7pzTmtnyNyJRRQFDnGwxanjfv3uV6UvbpD_YSVwvSoOJRbD2": 0,
#     # yimushihang123@gmail.com (Basic / Windows Application) password: glgjssy123
#     "UOQhMGxeFouUou3DFWso~WJA3YyVRfs9XFUJem3kixA~Aj_8Hvg8-B-4bit6MaWajBvoIXalT348jmmI1Opa1FYHP3Z_pFXBBXaMNT-MNnu1": 0,
#     # yiliaobailiao345@gmail.com (Basic / Windows Application) password: glgjssy123
#     "cUxr5Dupu0jTbGZQQUfq~piWNerPgy6DvsGnpZxDW4w~Ag6yCHTFOfOgPdP4osfsRBc8P0GbUD3tQM-KVyUVxwsw_M8P1KeKqaeqTK3lE--P": 0,
#     # wugufengdeng345@gmail.com (Basic / Windows Application) password: glgjssy123
#     "iemrGFhtZwhXobEcInFh~JUjEc0zEEMpMbMirsqPVkA~AhCRjAihGv3A6Djf8_L4O5BmWD8ZFAZlSUbeggqa_XKxUUw0FHts6vJdN486M9iX": 0,
#     # jifeigoutiao456@gmail.com (Basic / Windows Application) password: glgjssy123
#     "YDo4uoTp665mCXiFFBij~zHNl2JdAqITdwA82gcbN1Q~AvzGCamzQg3bfblVpFx2IJCI5m1iOGr1H20trwM28M89uvHYNosHXfNIAir9NARL": 0,
#     # goujitiaoqiang345@gmail.com (Basic / Windows Application) password: glgjssy123
#     "8EYUdCTWW0qg0rb8ggR9~mTRn-lLZWFg6krVwjlzvdQ~AqmLntixOJfz_DXrPj1aUF9kn5z5e26t57_h40e3RLtYouz24H2CJOXmb0tIMnFO": 0,
#     # wufawutian789@gmail.com (Basic / Windows Application) password: glgjssy123
#     "SZ1XkegMRM1agesqOwzf~j3l68XjM8mm3sVxcqgXJ5A~Ar5nfhaU81-ZbJqZ1t9y9vkTVDAicBH0AOxi9jCDHCJos_8KaBMzFp_Fcpm0pK3p": 0,
#     # shuiluoshichu678@gmail.com (Basic / Windows Application) password: glgjssy123
#     "2ISLAfFhKfzco15utTdN~Rw_odFKRbfKCYKeqB0R81w~AqyhLrUhfbVwTLga_46WgSNwkAVzPRbnjfMYx00r7e-tAL8fSLE-dRMaR_8BkkGc": 0,
#     # toosimplenaive123@gmail.com (Basic / Windows Application) password: glgjssy123
#     "qcmYzPirQF5keP1U5l02~hsywfxVuGyNouRcMSdRcNg~AmGgpi5gsaTpyb5adeJfcj5LmJaUO8dS-pWJuzb0WL7z7ZXcxn_NDNBOpcurbICs": 0,
#    # tooyoungtoosimple456@gmail.com (Basic / Windows Application) password: glgjssy123
#     "6I291N3gGwrHXxFMvYjx~3dl3mb1h-xeuF97--bk7Bg~AqWEaoUdo1d8fY_ZM86WNhG89DygU1nhNQGQEA0MFLlJMelrZUwzXqk4KMQ4gLqL": 0,
# }

bing_api_init_dict = {
#     # wangzc_thu@outlook.com (Basic / Windows Application)
    'B9eBqnPjs3Q2fm7TkZSY~AixvW4SUcOJI50izZg9B0A~Ak4fQwjHJ1RS_cBa2oz8yqf9EqPMLQSMVjEEin9Oo-zugw6psrafVzcHT99hfYWB': 0,
    # wzc1994mj@gmail.com (Basic / Windows Application) password: glgjssy123
    'oRkPjbaQwE8YCzmB6Exn~ACzPeXeIcFKDLIEopAskuA~AkOyihn0VjG8LeYEDL5-qzY00YDtG8-LAR6LjZqnkCfT1MTi9WoSIAGTf4ddZ88D': 0,
    # zhechengwang94@gmail.com (Basic / Windows Application) password: same as gmail
    '0TZqa645D8RbWylh19sm~lsS2Jw9noRfIN8-jtHNtwg~Agd2B3pSEh24ujuxpQU6CZvo4P7f9rpWQ141eZh_K82l4V1kIa9bGaVAPcxUAN_7': 0,
    # zhechengwang94@gmail.com (Basic / Mobile Application) password: same as gmail
#     'AgmXSc4jeU67WvPHeC4dPczpOCrPmOw5jKmM2v7LiI9z1hAhnHZuv1EjZPPK1m09',
    # wzc1994@qq.com (Basic / Windows Application) password: glgjssy123
#     'uAkc8sbDJcEJapOvQGB5~s_FhflJUAzLaOCZo-iGeTg~Ajs5tEvcItadJ5cfCG_3Njblcmn4360r5D-djOCBTBdJx42pPhPxMPbYDbLtvX5X',
    # hujiahuwei123@gmail.com (Basic / Windows Application) password: glgjssy123
    'nDC9r3c6vVSNVYuzZjEP~bvpcNxBKrPnIXR3nJYet1A~AjQ9be3jcA-VflxsBUVrG_T4O8U78w8ksTR-R_tUSIWCDmY31TdGkyza6y2pkCof': 0,
    # wzc1994@qq.com (Basic / Windows Application) password: glgjssy123
    'MilhbFcl67kZtzlSXUcN~ZZMudbLdX2B0ri2AxUnbWA~AtmssfOH29oU-Wwuj8KKs785w4MqBcboDXJn3NcTqC5EJH7R6pkt-yQr8C9jUvlI': 0,

    ##### newly created
    # yinglangrushi234@gmail.com (Basic / Windows Application) password: glgjssy123
    "WDkS8dLOqYQPUXTdZsyG~_iHk_TSaLQ6p3yGnfqoyDQ~AgJ7m-TTmMOOqbCGvl6rJwsy0dITs9NeaFNCnZRmyMdk9-ZU3Oa_xynCFexEAnjG": 0,
    # yunisterrent@gmail.com (Basic / Windows Application) password: glgjssy123
    "68KRatcTh8PgnOd578DJ~MsiPDjj5_LsbV_G12ozY9g~Av2Uk0hxwLhvUdKo10jfUke13sUT8ETX_ymiJSsXijxXpJcpM4A15oDyd6zZJacn": 0,
    # kobebetterthanjames@gmail.com (Basic / Windows Application) password: glgjssy123
    "T3d3rPiCS9ti6qv8DUV5~PVVJdvdeBkPfMrP37ObFIg~AiDLPPHprjZC508wwO8qfFDfglnLMvTohghYGx3dvb88YolFPh9GxhFbPLybZNYf": 0,
    # langbeiweijian567@gmail.com  (Basic / Windows Application) password: glgjssy123
    "waQtbQKPGEgDvDPwTSkQ~vbqgU1i6ORm0kCSM2vSB6w~Ah7lQ0sMRVK8qEj9wil4DCvPvSCL2SsgmF83V2Xg9_-RIKKBIJ9AV0jdgIa1OBfY": 0,
    # iamdavidlin678@gmail.com  (Basic / Windows Application) password: glgjssy123
    "IDQBYqPVjrSFt2TqYGjz~LqczGdZ3ZZbYaNfZq61iBw~AjOdbbLfjnxs_yhEzXzIyp7P0P6cMAn9rOZTjANhW_bOLFKfvUSLnHDHH4ErtXUC": 0,
    # thisisziyuan@gmail.com (Basic / Windows Application) password: glgjssy123
    "D9sPqDPVRToXi3tzM8Mz~GxfrMIMDjAkr9Mew7_Bhrg~AliixD4CrS1WE5hZmjuRwCleVz61TySiozWoWVf5f68CQuwFCmQhJmZcsTPac-_s": 0,
    # anonymouscodesharing000@gmail.com (Basic / Windows Application) password: glgjssy123
    "FdZhKFWaoHp8I5v8ddDf~IlpogorX5LFLh7vCHl8lXg~AqwinT6q_IpJf_6XUOYG5GqOeEFB6s5MOngrG208ikGX1lzIUZRM-IfLHWMcXTIJ": 0,
}

##### fixed configurations #####
lat_ori, lon_ori = 90, -180
dlat, dlon = -0.01, 0.01

random_bbox_generator = RandomBBoxGenerator(
    mean_side_length=224,
    std_dev_for_point=50,
    std_dev_for_area=100,
    max_side_length_for_point=300,
    min_side_length_for_point=168,
    max_side_length_for_area=590,
    min_side_length_for_area=150,
    alpha=1.5,
    beta=0.25,
    max_ratio_for_area=2,
    min_fraction_for_point=1/3,
    n_try=20,
)

deterministic_bbox_generator = DeterministicBBoxGenerator(side_length=224)


# mapping between data source alias and collection name
src2cname = {
    "GM": "google",
    "BM": "bing",
}
cname2src = {src2cname[x]: x for x in src2cname}

# weights for random sampling
cname2weight = {
    'google': 1.,
    'bing': 1.,
}
zoom2weight = {z: 2 ** (21-z) for z in range(1, 22)}


#################### define functions ####################
def zoom_level_to_resolution(zoom_level, lat):
    C = 156543.03392
    return C * np.cos(np.deg2rad(lat)) / (2. ** zoom_level)


def resolution_to_zoom_level(resolution, lat):
    C = 156543.03392
    return np.log2(C * np.cos(np.deg2rad(lat)) / resolution)


def get_API_params(bbox, zoom_level, dist_func=geodesic):
    """
    bbox: lat/lon bbox of an image. It is tuple/list of lon_w, lat_s, lon_e, lat_n
    zoom_level: an integer ranging from 1 to 22
    dist_func: the distance function to calculate ground distance (meter) between two points based on lat/lon
    """
    lon_w, lat_s, lon_e, lat_n = bbox
    center_lat = 0.5 * (lat_s + lat_n)
    center_lon = 0.5 * (lon_w + lon_e)
    width = 0.5 * (dist_func((lat_n, lon_w), (lat_n, lon_e)).meters +\
                   dist_func((lat_s, lon_w), (lat_s, lon_e)).meters) 
    height = dist_func((lat_s, lon_w), (lat_n, lon_w)).meters # in meters
    resolution = zoom_level_to_resolution(zoom_level, center_lat)
    params = {
        'center_lat': center_lat,
        'center_lon': center_lon,
        'zoom_level': zoom_level,
        'h': round(height / resolution),
        'w': round(width / resolution),
    }
    return params


def get_download_url(source, api_key, center_lat, center_lon, zoom_level, h=320, w=320, scale=1):
    if source == 'google':
        return 'https://maps.googleapis.com/maps/api/staticmap?center=' + str(center_lat) + ',' + str(center_lon) + '&zoom=' + str(int(zoom_level)) + '&size='+ str(int(w)) + 'x' + str(int(h)) + '&scale=' + str(int(scale)) + '&maptype=satellite&key=' + str(api_key)
    elif source == 'bing':
        return 'https://dev.virtualearth.net/REST/v1/Imagery/Map/Aerial/' + str(center_lat) + ',' + str(center_lon) + '/' + str(int(zoom_level)) + '?mapSize='+ str(int(w)) + ',' + str(int(h)) + '&format=jpeg&key=' + str(api_key)
    else:
        raise ValueError("source must be either google or bing!")

        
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
    
    
class API_key_manager:
    def __init__(self, initial_status_dict, cap=25000):
        self.status_dict = deepcopy(initial_status_dict)
        self.available_API_keys = list(self.status_dict)
        self.counter = 0
        self.cap = cap
        for k in self.available_API_keys:
            assert self.status_dict[k] < self.cap, f"Initial used count of each key must be less than the cap {cap}"
    
    def get_api_key(self):
        if len(self.available_API_keys) == 0:
            return None
        api_key = self.available_API_keys[self.counter % len(self.available_API_keys)]
        self.counter += 1
        self.status_dict[api_key] += 1
        if self.status_dict[api_key] >= self.cap: # the api_key has reached its cap
            self.available_API_keys.remove(api_key)
        return api_key
    
    
def postprocess(img, source='google'):
    """
    Given an image downloaded with API, return:
    is_valid: whether the image is a valid image (i.e., not grey or black)
    img: RGB image numpy array of the shape (H, W, 3)
    """
    if len(img.shape) == 2:
        return False, img
    img = img[:, :, :3]
    pixels = img.reshape(-1, 3)
    pixels_tuple = map(tuple, pixels)
    # Count occurrences of each RGB tuple
    counter = Counter(pixels_tuple)
    # Find the most common RGB value
    most_common_rgb, num_pixels = counter.most_common(1)[0]
    ratio = num_pixels / (img.shape[0] * img.shape[1])
    invalid_rgb_set_google = [(228, 226, 222), (229, 227, 223), (0, 0, 0)]
    invalid_rgb_set_bing = [(245, 242, 238), (245, 242, 237)]
    if ratio > 0.9 and source == 'google' and most_common_rgb in invalid_rgb_set_google: # invalid
        return False, img
    if ratio > 0.85 and source == 'bing' and most_common_rgb in invalid_rgb_set_bing: # invalid
        return False, img
    return True, img


def is_downloaded(oid, available_source_zooms, meta_save_dir):
    """If the meta file exists downloaded, then it is downloaded."""
    for c in available_source_zooms:
        for z in available_source_zooms[c]:
            fname = oid + '_' + cname2src[c] + '_' + str(z) + '.pickle'
            if exists(join(meta_save_dir, fname)):
                return True
    if exists(join(meta_save_dir, oid + '_unavailable.pickle')): # if unavailable, still considered as downloaded
        return True
    return False


def get_image_from_coords(coords, available_source_zooms, zoom_in_only=False, zoom_out_only=False,
                          watermark_buffer=0):
    available_collections = list(available_source_zooms)
    zoom2bbox = {} # cache for bbox (randomly generating bbox is time-consuming)
    while len(available_collections) > 0:
        c = random.choices(available_collections, weights=[cname2weight[x] for x in available_collections], k=1)[0]
        available_zoom_levels = available_source_zooms[c]
        while len(available_zoom_levels) > 0:
            zoom_level = random.choices(available_zoom_levels, 
                                        weights=[zoom2weight[x] for x in available_zoom_levels], k=1)[0]
            if len(coords) == 2: # ways or nodes
                center_lat = coords[0]
            else: # area
                lon_w, lat_s, lon_e, lat_n = coords
                center_lat = 0.5 * (lat_s + lat_n)
            resolution = zoom_level_to_resolution(zoom_level, center_lat)
            if zoom_level in zoom2bbox:
                bbox = zoom2bbox[zoom_level]
            else:
                if resolution >= 10:
                    p = random_bbox_prob_lowres
                else:
                    p = random_bbox_prob
                if random.random() < p:
                    try:
                        bbox = random_bbox_generator.get_bbox(coords, resolution, zoom_in_only=zoom_in_only, 
                                                             zoom_out_only=zoom_out_only)
                    except ValueError:
                        print('Random bbox generator failed! Switch to deterministic bbox generator.')
                        bbox = deterministic_bbox_generator.get_bbox(coords, resolution, zoom_in_only=zoom_in_only, 
                                                                 zoom_out_only=zoom_out_only)
                else:
                    bbox = deterministic_bbox_generator.get_bbox(coords, resolution, zoom_in_only=zoom_in_only, 
                                                                 zoom_out_only=zoom_out_only)
                zoom2bbox[zoom_level] = bbox
            api_params = get_API_params(bbox, zoom_level, dist_func=geodesic)
            api_key = api_managers[c].get_api_key()
            if api_key is None:
                sys.exit(f'All {c} API keys have reached cap {api_managers[c].cap}! Exit.')
#                 raise ValueError(f'All {c} API keys have reached cap {api_managers[c].cap}! Exit.')
                
            url = get_download_url(c, api_key, api_params['center_lat'], api_params['center_lon'], 
                                   api_params['zoom_level'], 
                                   h=api_params['h'] + 2 * watermark_buffer, # buffer for watermark
                                   w=api_params['w'] + 2 * watermark_buffer, 
                                   scale=1)
            img = imageio.imread(url)
            is_valid, img = postprocess(img, source=c)
            if is_valid:
                return img, c, zoom_level, bbox, api_params
            available_zoom_levels.remove(zoom_level)
        available_collections.remove(c)
    return None, None, None, None, None


def download_image_from_coords(tup):
    oid, obj, available_source_zooms = tup
    coords = determine_coords(obj) # len(coords)==2 for Way and Node, len(coords)==4 for Area
    zoom_in_only, zoom_out_only = determine_zoom_in_out(obj.tags)
    img, c, zoom_level, bbox, api_params = get_image_from_coords(coords, available_source_zooms, 
                                                                  zoom_in_only=zoom_in_only, 
                                                                  zoom_out_only=zoom_out_only,
                                                                  watermark_buffer=buffer)
    
    if img is not None:
        meta_info = {"bbox": bbox, "center": obj, "h": api_params['h'], "w": api_params['w'],
                    "center_lat": api_params['center_lat'], "center_lon": api_params['center_lon'],
                    "buffer": buffer}
        
        fname = oid + '_' + cname2src[c] + '_' + str(zoom_level)
        try:
            imageio.imwrite(join(img_save_dir, fname + img_format), img)
            with open(join(meta_save_dir, fname + '.pickle'), 'wb') as f:
                pickle.dump(meta_info, f)
        except KeyboardInterrupt:
            if exists(join(img_save_dir, fname + img_format)):
                os.remove(join(img_save_dir, fname + img_format))
            if exists(join(meta_save_dir, fname + '.pickle')):
                os.remove(join(meta_save_dir, fname + '.pickle'))
            raise ValueError('KeyboardInterrupt detected. Exit...')
            
    else: # if no image is available, save a None variable into a pickle file
        fname = oid + '_unavailable'
        with open(join(meta_save_dir, fname + '.pickle'), 'wb') as f:
            pickle.dump(None, f)
    
    return fname


#################### program start ####################
if __name__ == "__main__":
    print('Program now starts ...')
    # # initialize API managers
    api_managers = {
        'google': API_key_manager(initial_status_dict=google_api_init_dict, cap=25000),
        'bing': API_key_manager(initial_status_dict=bing_api_init_dict, cap=50000),
    }
    with open(download_task_fpath, 'rb') as f:
        task_list = pickle.load(f)
    print("Total # objects to be downloaded:", len(task_list))
    
    task_list_remaining = []
    for oid, obj, available_source_zooms in tqdm(task_list):
        downloaded = is_downloaded(oid, available_source_zooms, meta_save_dir)
        if not downloaded:
            task_list_remaining.append((oid, obj, available_source_zooms))
    print("# remaining objects to be downloaded:", len(task_list_remaining))
    
    progress_bar = tqdm(task_list_remaining)
    for tup in progress_bar:
        try:
            fname = download_image_from_coords(tup)
            progress_bar.set_description(f"Got {fname}")
        except KeyboardInterrupt:
            # Handle the KeyboardInterrupt exception
            print("KeyboardInterrupt occurred, exiting...")
            print(api_managers['google'].status_dict)
            raise
        except Exception as e:
            print(f"Failed to download {oid} due to {e}. Skipped.")
            print(api_managers['google'].status_dict)

    print(api_managers['google'].status_dict)
    print("All done.")
    
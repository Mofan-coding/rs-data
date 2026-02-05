import numpy as np
import io
import random
import requests
import time
import ee
from datetime import datetime
from dateutil import parser
from scipy.stats import truncnorm


def image_scaling(img, collection_name, clip_low=0, clip_high=0.3):
    """
    Post-process images based on the collection_name.
    Clip pixel values to be bounded by [clip_low, clip_high].
    The returned image has uint8 pixel values in the range [0, 255].
    """
    if "S2_" not in collection_name and "LANDSAT" not in collection_name and collection_name != 'SKYSAT/GEN-A/PUBLIC/ORTHO/MULTISPECTRAL':
        return img.astype(np.uint8)
    if "S2_" in collection_name: # Sentinel-2
        img = img / 10000
    img = np.uint8(img.clip(clip_low, clip_high) / clip_high * 255)
    return img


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
    

def get_bbox_centering_at(lat, lon, side_length_h=100, side_length_w=100):
    dlat0 = 8.9831528e-6  # dy=1m
    dlon0 = dlat0 / np.cos(np.deg2rad(lat))  # dx=1m
    dlat = side_length_h * dlat0 / 2
    dlon = side_length_w * dlon0 / 2
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def sample_h_and_w(h, w, mean_side_length, std_dev, max_side_length, min_side_length, alpha, beta, 
                   max_ratio=2, n_try=100):
    lb_h, ub_h = max((1 - 2 * beta) * h, min_side_length), min(max_side_length, (1 + 2 * alpha) * h)
    lb_w, ub_w = max((1 - 2 * beta) * w, min_side_length), min(max_side_length, (1 + 2 * alpha) * w)
    truncated_normal_h = truncnorm((lb_h - mean_side_length) / std_dev, (ub_h - mean_side_length) / std_dev, 
                               loc=mean_side_length, scale=std_dev)
    truncated_normal_w = truncnorm((lb_w - mean_side_length) / std_dev, (ub_w - mean_side_length) / std_dev, 
                               loc=mean_side_length, scale=std_dev)
    # sampling
    best_h_total = None
    best_w_total = None
    best_abs_log_ratio = np.inf
    for i in range(n_try):
        h_total = truncated_normal_h.rvs()
        w_total = truncated_normal_w.rvs()
        ratio = h_total / w_total
        if 1 / max_ratio <= ratio <= max_ratio:
            return h_total, w_total
        abs_log_ratio = np.abs(np.log(ratio))
        if abs_log_ratio < best_abs_log_ratio:
            best_abs_log_ratio = abs_log_ratio
            best_h_total = h_total
            best_w_total = w_total
    return best_h_total, best_w_total


def augment_bbox_randomly(bbox, resolution, mean_side_length, std_dev, max_side_length, min_side_length, 
                          alpha, beta, max_ratio, n_try=100):
    lon_w, lat_s, lon_e, lat_n = bbox
    lon_c = 0.5 * (lon_w + lon_e)
    lat_c = 0.5 * (lat_s + lat_n)
    delta_lat = 0.5 * (lat_n - lat_s)
    delta_lon = 0.5 * (lon_e - lon_w)
    dlat0 = 8.9831528e-6  # dy=1m
    dlon0 = dlat0 / np.cos(np.deg2rad(lat_c))  # dx=1m
    
    h = 2 * delta_lat / (dlat0 * resolution)
    w = 2 * delta_lon / (dlon0 * resolution)
    
    h_total, w_total = sample_h_and_w(h, w, mean_side_length, std_dev, max_side_length, min_side_length, 
                                      alpha, beta, max_ratio=max_ratio, n_try=n_try)
    
    x1 = random.uniform(max(-beta * w, w_total - (1 + alpha) * w), min(alpha * w, w_total - (1 - beta) * w))
    x2 = w_total - w - x1
    y1 = random.uniform(max(-beta * h, h_total - (1 + alpha) * h), min(alpha * h, h_total - (1 - beta) * h))
    y2 = h_total - h - y1
    
    assert -beta * w <= x1 <= alpha * w
    assert -beta * w <= x2 <= alpha * w
    assert -beta * h <= y1 <= alpha * h
    assert -beta * h <= y2 <= alpha * h
    assert min_side_length <= x1 + x2 + w <= max_side_length
    assert min_side_length <= y1 + y2 + h <= max_side_length
#     print(h, w, h_total, w_total)
    
    new_lon_w = lon_c - delta_lon * (0.5 * w + x1) / (0.5 * w)
    new_lon_e = lon_c + delta_lon * (0.5 * w + x2) / (0.5 * w)
    new_lat_s = lat_c - delta_lat * (0.5 * h + y1) / (0.5 * h)
    new_lat_n = lat_c + delta_lat * (0.5 * h + y2) / (0.5 * h)
    
    return (new_lon_w, new_lat_s, new_lon_e, new_lat_n)


def get_bbox_from_lat_lon(coord, resolution, mean_side_length, std_dev, max_side_length, min_side_length, 
                          min_fraction=0.5):
    # sample side lengths
    truncated_normal = truncnorm((min_side_length - mean_side_length) / std_dev, 
                                 (max_side_length - mean_side_length) / std_dev, 
                                 loc=mean_side_length, scale=std_dev)
    h = truncated_normal.rvs()
    w = truncated_normal.rvs()
    # determine the position of given coordinate in the image
    w1 = random.uniform(min_fraction * w, (1 - min_fraction) * w)
    w2 = w - w1
    h1 = random.uniform(min_fraction * h, (1 - min_fraction) * h)
    h2 = h - h1
    # determine bbox
    lat, lon = coord
    dlat0 = 8.9831528e-6  # dy=1m
    dlon0 = dlat0 / np.cos(np.deg2rad(lat))  # dx=1m
    
    delta_lat_1 = h1 * resolution * dlat0
    delta_lat_2 = h2 * resolution * dlat0
    delta_lon_1 = w1 * resolution * dlon0
    delta_lon_2 = w2 * resolution * dlon0
    
    return (lon - delta_lon_1, lat - delta_lat_1, lon + delta_lon_2, lat + delta_lat_2)


class DeterministicBBoxGenerator:
    def __init__(self, side_length):
        self.side_length = side_length
    
    def get_bbox(self, coords, resolution, zoom_in_only=False, zoom_out_only=False):
        if len(coords) == 2: # the input is a point
            return get_bbox_centering_at(coords[0], coords[1], 
                                     side_length_h=self.side_length * resolution,
                                     side_length_w=self.side_length * resolution)
        elif len(coords) == 4: # the input is a bbox
            return coords
        
        
class RandomBBoxGenerator:
    def __init__(self,
        mean_side_length, std_dev_for_point, std_dev_for_area, max_side_length_for_point, max_side_length_for_area,
        min_side_length_for_point, min_side_length_for_area, alpha, beta, max_ratio_for_area, min_fraction_for_point,
        n_try):
        
        self.mean_side_length = mean_side_length
        self.std_dev_for_point = std_dev_for_point
        self.std_dev_for_area = std_dev_for_area
        self.max_side_length_for_point = max_side_length_for_point
        self.max_side_length_for_area = max_side_length_for_area
        self.min_side_length_for_point = min_side_length_for_point
        self.min_side_length_for_area = min_side_length_for_area
        self.alpha = alpha
        self.beta = beta
        self.max_ratio_for_area = max_ratio_for_area
        self.min_fraction_for_point = min_fraction_for_point
        self.n_try = n_try
    
    def get_bbox(self, coords, resolution, zoom_in_only=False, zoom_out_only=False):
        if len(coords) == 2: # the input is a point
            return get_bbox_from_lat_lon(coords, resolution, self.mean_side_length, self.std_dev_for_point, 
                                         max_side_length=self.max_side_length_for_point if zoom_in_only==False else self.mean_side_length, 
                                         min_side_length=self.min_side_length_for_point if zoom_out_only==False else self.mean_side_length, 
                                         min_fraction=self.min_fraction_for_point)
        elif len(coords) == 4: # the input is a bbox
            return augment_bbox_randomly(coords, resolution, self.mean_side_length, self.std_dev_for_area, 
                                         self.max_side_length_for_area, self.min_side_length_for_area, 
                                         alpha=self.alpha if zoom_in_only==False else 0, 
                                         beta=self.beta if zoom_out_only==False else 0, 
                                         max_ratio=self.max_ratio_for_area, n_try=self.n_try)
        return
    
    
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


def determine_zoom_in_out(tags):
    """
    Determine zoom_in_only and zoom_out_only based on tags
    """
    for k, v in tags.items():
        if v == 'pole':
            return True, False # zoom_in_only, zoom_out_only
        if v in ['island', 'islet']:
            return False, True
    return False, False


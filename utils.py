from PIL import Image
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from tqdm import tqdm
from os.path import join, exists
import signal
import overpy
try:
    import ee
except:
    print("Warning: fail to load 'ee'. Package 'ee' is not installed!")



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


### For OpenStreetMap (overpy)
@timeout(70)
def get_relation_way_node(api, bbox, selected_tags=None, print_query=False):
    query = """\n(\n"""
    for object_type in ["""  relation({bbox})""", """  way({bbox})""", """  node({bbox})"""]:
        if selected_tags is not None:
            for tag in selected_tags:
                if type(tag) == dict: # both key and value are provided
                    assert len(tag) == 1
                    k = list(tag)[0]
                    v = tag[k]
                    tag_str = """ ["{k}"="{v}"]""".format(k=k, v=v)
                else:
                    assert type(tag) == list and len(tag) == 1 # only key is provided
                    k = tag[0]
                    tag_str = """ ["{k}"]""".format(k=k)
                query += object_type + tag_str + """;\n"""
        else: # no selected tags are provided, retrieve all possible tags
            query += object_type + """;\n"""
    query += """);\n(._;>;);\nout body;\n"""
    query = query.format(bbox=','.join(map(str, bbox)))
    
    if print_query:
        print(query) 
        
    result = api.query(query)
    relations = result.relations
    ways = result.ways
    nodes = result.nodes
    
    return relations, ways, nodes


def is_area(overpy_way):
    """
    Tell whether an OSM way object is an area (i.e., closed way).
    """
    first_node = overpy_way.nodes[0]
    last_node = overpy_way.nodes[-1]
    if first_node.lat == last_node.lat and first_node.lon == last_node.lon:
        return True
    return False

# Customized node/way/area/relation classes to save memory (save necessary tag/id/coordinate info only)
class EfficientNode:
    def __init__(self, overpy_node, bbox=None):
        """if bbox is given, the id will be None if it is out of bbox"""
        assert type(overpy_node) == overpy.Node
        lat = float(overpy_node.lat)
        lon = float(overpy_node.lon)
        if bbox is not None:
            lat_s, lon_w, lat_n, lon_e = bbox
            if not (lat_s <= lat <= lat_n and lon_w <= lon <= lon_e):
                self.id = None
                return
        self.coord = (lat, lon)
        self.id = 'n' + str(overpy_node.id)
        self.tags = overpy_node.tags

class EfficientWay:
    def __init__(self, overpy_way, bbox=None):
        """if bbox is given, the id will be None if it is out of bbox"""
        assert type(overpy_way) == overpy.Way
        self.lon_list = []
        self.lat_list = []
        if bbox is not None:
            lat_s, lon_w, lat_n, lon_e = bbox
        for node in overpy_way.nodes:
            lon = float(node.lon)
            lat = float(node.lat)
            if bbox is not None and lat_s <= lat <= lat_n and lon_w <= lon <= lon_e:
                # warning: since OOB points are removed, the adjacent two points here may not be linkable !!
                self.lon_list.append(lon)
                self.lat_list.append(lat)
            elif bbox is None:
                self.lon_list.append(lon)
                self.lat_list.append(lat)
                
        if bbox is not None and len(self.lon_list) < 2: # if only one or zero node is within bbox, set id == None
            self.id = None
            return
        
        if bbox is not None and self.lon_list[-1] == self.lon_list[0] and self.lat_list[-1] == self.lat_list[0]:
            self.id = None
            return
        
        self.id = 'w' + str(overpy_way.id)
        self.tags = overpy_way.tags
        assert len(self.lon_list) >= 2, "A way must have at least two nodes."
        assert self.lon_list[-1] != self.lon_list[0] or self.lat_list[-1] != self.lat_list[0], \
        "An EfficientWay must NOT be enclosed. Use EfficientArea instead."
    
    def __len__(self):
        return len(self.lat_list)
        
class EfficientArea:
    def __init__(self, overpy_way):
        self.id = 'a' + str(overpy_way.id)
        self.tags = overpy_way.tags
        self.lon_list = []
        self.lat_list = []
        for node in overpy_way.nodes:
            self.lon_list.append(float(node.lon))
            self.lat_list.append(float(node.lat))
        assert len(self.lon_list) >= 2, "An area must have at least two nodes."
        assert self.lon_list[-1] == self.lon_list[0] and self.lat_list[-1] == self.lat_list[0], \
        "An EfficientArea must be enclosed. Use EfficientWay instead."


class EfficientRelation:
    def __init__(self, overpy_relation):
        self.id = 'r' + str(overpy_relation.id)
        self.tags = overpy_relation.tags
        self.unregistered_member_nodes = set()
        self.unregistered_member_ways = set()
        self.member_nodes = []
        self.member_ways = []
        self.member_areas = []
        
        for member in overpy_relation.members:
            if type(member) == overpy.RelationWay:
                self.unregistered_member_ways.add(member.ref)
            elif type(member) == overpy.RelationNode:
                self.unregistered_member_nodes.add(member.ref)
    
    def register_node(self, overpy_node, bbox=None):
        if overpy_node.id in self.unregistered_member_nodes:
            node = EfficientNode(overpy_node, bbox)
            if node.id is not None:
                self.member_nodes.append(node)
            self.unregistered_member_nodes.remove(overpy_node.id)
    
    def register_way(self, overpy_way, bbox=None):
        if overpy_way.id in self.unregistered_member_ways:
            if is_area(overpy_way):
                self.member_areas.append(EfficientArea(overpy_way))
            else:
                way = EfficientWay(overpy_way, bbox)
                if way.id is not None:
                    self.member_ways.append(way)
            self.unregistered_member_ways.remove(overpy_way.id)
            

### For Google Earth Engine
def get_resolution_info(collection_name, year, resolution_info):
    if year in resolution_info[collection_name]:
        return resolution_info[collection_name][year]
    else:
        return resolution_info[collection_name]['all']


# Function to mask clouds using the Sentinel-2 QA band
def mask_s2_clouds(image):
    qa = image.select('QA60')
    
    # Bits 10 and 11 are clouds and cirrus, respectively.
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11

    # Both flags should be set to zero, indicating clear conditions.
    mask = (qa.bitwiseAnd(cloud_bit_mask).eq(0)
            .And(qa.bitwiseAnd(cirrus_bit_mask).eq(0)))

    return image.updateMask(mask)


# Function to mask clouds using the Landsat-8/9 QA band
def mask_landsat_clouds(image):
    qa = image.select('QA_PIXEL')
    cloud_shadow = 1 << 4
    clouds = 1 << 3
    mask = qa.bitwiseAnd(cloud_shadow).eq(0).And(qa.bitwiseAnd(clouds).eq(0))
    return image.updateMask(mask)


# Filter snowy images for landsat
def filter_snowy_images(image):
    # Compute NDSI using Landsat 8 bands
    ndsi = image.normalizedDifference(['B3', 'B6'])
    # Set a threshold to classify snowy pixels (e.g., 0.4)
    snow_threshold = 0.4
    # Create a binary snow mask
    snow_mask = ndsi.gt(snow_threshold)
    # Compute the proportion of snowy pixels in the image
    snow_proportion = snow_mask.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=image.geometry(),
        scale=30,
        maxPixels=1e9
    ).get('nd')

    # Filter out images with a high proportion of snowy pixels (e.g., > 10%)
    return image.set('snow_proportion', snow_proportion)


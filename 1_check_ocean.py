import geopandas as gpd
from shapely.geometry import Point
import ee


print("Loading ocean polygons ...")


OCEAN_SHP = "water_polygons.shp"
# 1. 读取数据
ocean_gdf = gpd.read_file(OCEAN_SHP)

# 2. 【关键】强制转换坐标系为 WGS84 (经纬度)
# 这样才能和你的 Point(lon, lat) 对齐
if ocean_gdf.crs is None:
    print("Warning: Shapefile has no CRS. Assuming EPSG:4326.")
    ocean_gdf.set_crs(epsg=4326, inplace=True)
elif ocean_gdf.crs.to_string() != "EPSG:4326":
    print(f"Converting CRS from {ocean_gdf.crs} to EPSG:4326...")
    ocean_gdf = ocean_gdf.to_crs(epsg=4326)



# ---------------------------------------------------------
# 1. 确保索引已建立 (这步很快，但对速度至关重要)
# ---------------------------------------------------------
if not hasattr(ocean_gdf, 'sindex') or ocean_gdf.sindex is None:
    print("Building spatial index (R-tree)...")
    ocean_sindex = ocean_gdf.sindex
else:
    print("Spatial index already exists.")
    ocean_sindex = ocean_gdf.sindex

# ---------------------------------------------------------
# 2. 定义基于索引的高效判断函数
# ---------------------------------------------------------
def is_ocean(lat, lon):
    """
    输入: lat, lon (WGS84)
    输出: True (海洋), False (陆地)
    """
    p = Point(lon, lat) # 注意顺序：先经度(x)，后纬度(y)
    
    # 使用索引快速筛选候选多边形
    possible_matches_index = list(ocean_sindex.query(p))
    
    # 如果索引里都没找到挨边的，肯定不是海洋
    if not possible_matches_index:
        return False
    
    # 精确检查
    possible_polygons = ocean_gdf.iloc[possible_matches_index]
    return possible_polygons.contains(p).any()

# ---------------------------------------------------------
# 3. 执行测试 (Sanity Check)
# ---------------------------------------------------------

# Case A: Stanford University (应该是陆地 -> False)
# 坐标大约在: 37.4275° N, 122.1697° W
stanford_lat, stanford_lon = 37.4275, -122.1697
is_stanford_ocean = is_ocean(stanford_lat, stanford_lon)

print(f"\nTest 1: Stanford ({stanford_lat}, {stanford_lon})")
print(f"Result: {'Ocean (海洋)' if is_stanford_ocean else 'Land (陆地)'}")
print(f"Expect: Land (陆地)")
print(f"Pass: {not is_stanford_ocean}")

# Case B: 太平洋中心 (应该是海洋 -> True)
# 随便找个点: 30.0° N, 160.0° W
pacific_lat, pacific_lon = 30.0, -160.0
is_pacific_ocean = is_ocean(pacific_lat, pacific_lon)

print(f"\nTest 2: Pacific Ocean ({pacific_lat}, {pacific_lon})")
print(f"Result: {'Ocean (海洋)' if is_pacific_ocean else 'Land (陆地)'}")
print(f"Expect: Ocean (海洋)")
print(f"Pass: {is_pacific_ocean}")

# 额外测试：中国上海 (应该是陆地 -> False)
shanghai_lat, shanghai_lon = 31.2304, 121.4737
is_shanghai_ocean = is_ocean(shanghai_lat, shanghai_lon)
print(f"\nTest 3: Shanghai ({shanghai_lat}, {shanghai_lon})")
print(f"Result: {'Ocean (海洋)' if is_shanghai_ocean else 'Land (陆地)'}")
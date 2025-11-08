import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt
import math
from collections import defaultdict
import os


# 特定颜色的占比在特定区间内才保留 => 仍有少量误检；位于上一层符号正下方且被遮挡的会受到卡牌厚度影响（egtest.png右下角）
# => 对除草和白菜以外的符号进行颜色分析时加掩码去掉绿色？（先测一下h值吧） & 要识别这俩的时候怎么办

# 不聚类，而是根据匹配模板记录对应的角落坐标（模板为1（左上角）则记录右下角坐标，模板为2则记录左下角坐标。。。），然后再根据距离聚类，取均值（？）


# 计算两点之间的距离
def calculate_distance(pt1, pt2):
    return math.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)


# 根据距离移除重复匹配结果
# 1.初始化空列表unique_matches存储唯一匹配；
# 2.遍历matches中的每个匹配，对每个匹配检查是否与unique_matches中已有匹配的距离小于threshold；
# 3.若距离小于阈值，视为重复，跳过；否则加入unique_matches；
# 4.最终返回去重后的列表
def remove_duplicate_matches(matches, threshold):
    """
    过滤重复匹配结果
    matches: 列表，元素为(center_x, center_y, 局部模板名)
    threshold: 距离阈值
    return: 去重后的匹配列表
    """
    unique_matches = []
    for match in matches:
        cx, cy, temp_name = match
        is_duplicate = False
        # 遍历已保留的唯一匹配（即unique_matches），检查当前match与它们的距离，若距离未超过阈值则将当前match视为重复
        # 初始时所有match都被标为非重复（is_duplicate=False），运行到此处时unique_matches中还没有任何元素，因此不会进入内层循环；
        # 接着向下运行，所有的match都会被视为非重复并加入unique_matches，然后再开始检查match之间的距离。
        for unique in unique_matches:
            ux, uy, _ = unique
            if calculate_distance((cx, cy), (ux, uy)) < threshold:
                is_duplicate = True
                break
        # 若当前match为非重复匹配，则加入unique_matches
        if not is_duplicate:
            unique_matches.append(match)
    return unique_matches


# 颜色分布分析函数
# 将匹配得到的 ROI 转 HSV 格式，提取色相通道；
# 排除卡牌底色，计算有效像素数（valid_pixels）和总像素数（total_pixels）；
# 通过h_ranges列表划分 9 个 H 值区间，每个区间对应一个颜色名称；
# 对每个色相区间，计算该区间内的有效像素数（排除底色且在当前区间），并计算占比（当前区间像素数 / 有效像素总数 × 100%）；
# 按占比从高到低排序color_stats并返回
def analyze_color_distribution(roi_bgr):
    """
    分析ROI区域的颜色分布
    roi_bgr: BGR格式的图像区域
    return: 按比例排序的颜色统计结果列表
    """
    # 转换为HSV格式
    roi_hsv = cv.cvtColor(roi_bgr, cv.COLOR_BGR2HSV)
    h_channel = roi_hsv[:, :, 0]  # 色相通道（0-179）

    # 定义无效像素掩码（排除卡牌底色）
    h_min, h_max = 36, 39  # 底色H值范围
    invalid_mask = (h_channel >= h_min) & (h_channel <= h_max)
    valid_pixels = np.sum(~invalid_mask)  # 有效像素总数
    total_pixels = roi_hsv.shape[0] * roi_hsv.shape[1]  # 区域总像素数

    # 定义H值区间与对应颜色名称
    # h_start, h_end, color_name
    h_ranges = [
        (0, 20, "红-橙红色"),
        (20, 40, "橙-橙黄色"),
        (40, 60, "黄-黄绿色"),
        (60, 80, "绿-青绿色"),
        (80, 100, "青-青蓝色"),
        (100, 120, "蓝-蓝紫色"),
        (120, 140, "紫-紫红色"),
        (140, 160, "粉紫-粉红色"),
        (160, 180, "红紫-红色")
    ]

    # 统计各颜色区间像素数量
    color_stats = []
    for h_start, h_end, color_name in h_ranges:
        h_mask = (h_channel >= h_start) & (h_channel < h_end)
        current_mask = ~invalid_mask & h_mask  # 有效像素且在当前颜色区间
        pixel_count = np.sum(current_mask)
        ratio = round(pixel_count / valid_pixels * 100, 2) if valid_pixels > 0 else 0   # 占比计算：当前颜色的像素数 / 有效像素总数 ×100%，保留两位小数
        color_stats.append((color_name, pixel_count, ratio))

    # 按占比从高到低排序
    color_stats.sort(key=lambda x: x[2], reverse=True)
    return color_stats, valid_pixels, total_pixels


# 根据模板ID和颜色条件筛选匹配结果
# 遍历analyzed_matches中的每个匹配项；
# 提取匹配项的corner_id（模板角落 ID），若 ID 不在color_conditions中，视为无效并过滤；
# 对有效 ID，从color_conditions中获取对应的目标颜色和占比范围；
# 从color_stats中查找目标颜色的占比，检查是否在[min_ratio, max_ratio]区间内；
# 符合条件的匹配加入filtered列表
def filter_by_color_condition(analyzed_matches, color_conditions):
    """
    根据模板角落ID对应的颜色条件筛选匹配结果
    analyzed_matches: 包含匹配信息和颜色分析结果的列表
    color_conditions: 各角落ID对应的颜色条件字典
    return: 筛选后的匹配列表
    """
    filtered = []
    for item in analyzed_matches:
        match = item["match"]
        color_stats = item["color_stats"]
        corner_id = item["corner_id"]

        # 跳过无效ID（和color_condition中的四种模板都匹配不上）
        if corner_id not in color_conditions:
            print(f"匹配 {item['index']}（模板：{match[2]}）：未知角落ID {corner_id}，被过滤")
            continue

        # 获取当前局部模板对应的颜色条件
        condition = color_conditions[corner_id]
        target_color = condition["color_name"]
        min_ratio = condition["min_ratio"]
        max_ratio = condition["max_ratio"]

        # 查找目标颜色的占比
        target_ratio = 0
        for color, _, ratio in color_stats:
            if color == target_color:
                target_ratio = ratio
                break

        # 检查是否符合颜色占比条件
        if min_ratio <= target_ratio <= max_ratio:
            filtered.append(match)
            print(
                f"匹配 {item['index']}（模板：{match[2]}）：符合颜色条件（{target_color} {target_ratio}% 在 {min_ratio}-{max_ratio}% 区间），保留")
        else:
            print(
                f"匹配 {item['index']}（模板：{match[2]}）：不符合颜色条件（{target_color} {target_ratio}% 不在 {min_ratio}-{max_ratio}% 区间），被过滤")

    return filtered


# 聚类分组函数
# 算法逻辑：
# 1.遍历所有匹配结果，对每个结果尝试加入距离最近的已有聚类（距离＜阈值）
# 2.若无法加入任何聚类，则新建一个聚类
# 3.聚类中心随新匹配的加入动态更新（取平均值）
# 4.过滤掉匹配数不足的聚类
def cluster_matches(matches, distance_threshold):
    """按中心距离聚类匹配结果"""
    clusters = []  # 最终聚类结果：[(组中心x, 组中心y, 组内匹配列表), ...]
    if not matches:
        return clusters

    # 遍历所有匹配，依次加入最近的组或新建组
    for match in matches:
        cx, cy, temp_name = match
        added = False

        # 检查是否能加入已有的组
        for i, (cluster_cx, cluster_cy, cluster_matches) in enumerate(clusters):
            # 遍历计算当前匹配结果的中心坐标和已成组的匹配结果的中心坐标的距离，若小于聚类距离阈值则加入该组（将当前匹配结果的added更新为
            # true），并更新组中心（取平均值）
            if calculate_distance((cx, cy), (cluster_cx, cluster_cy)) < distance_threshold:
                new_cluster_cx = (cluster_cx * len(cluster_matches) + cx) / (len(cluster_matches) + 1)
                new_cluster_cy = (cluster_cy * len(cluster_matches) + cy) / (len(cluster_matches) + 1)
                clusters[i] = (new_cluster_cx, new_cluster_cy, cluster_matches + [match])
                added = True
                break

        # 无法加入已有组，新建组
        if not added:
            clusters.append((cx, cy, [match]))

    # 过滤无效组（局部匹配数少于min_local_matches）
    valid_clusters = [
        (cx, cy, matches) for cx, cy, matches in clusters
        if len(matches) >= min_local_matches
    ]
    return valid_clusters


# 模板配置
symbol_local_templates = {
    "glove": ["images/glove_canny_1.png", "images/glove_canny_2.png",
              "images/glove_canny_3.png", "images/glove_canny_4.png"],
    "log": ["images/log_canny_1.png", "images/log_canny_2.png",
            "images/log_canny_3.png", "images/log_canny_4.png"],
    "grass": ["images/grass_canny_1.png", "images/grass_canny_2.png",
              "images/grass_canny_3.png", "images/grass_canny_4.png",],
    "carrot": ["images/carrot_canny_1.png", "images/carrot_canny_2.png",
               "images/carrot_canny_3.png", "images/carrot_canny_4.png"],
    "milk": ["images/milk_canny_1.png", "images/milk_canny_2.png",
             "images/milk_canny_3.png", "images/milk_canny_4.png"],
    # ...
}

# 配置参数
target_symbol = "carrot"
local_templates = symbol_local_templates[target_symbol]  # 获取目标符号对应的局部模板列表
match_threshold = 0.4  # 匹配阈值
duplicate_threshold = 20  # 重复匹配过滤阈值（比聚类阈值小，先去重再聚类）
distance_threshold = 50  # 聚类距离阈值
min_local_matches = 1  # 有效符号的最小局部匹配数

# 定义各角落ID（1-4）对应的颜色条件（可根据实际需求调整）
# 格式：{ID: {"color_name": 目标颜色名称, "min_ratio": 最小占比%, "max_ratio": 最大占比%}}
color_conditions = {
    1: {"color_name": "红-橙红色", "min_ratio": 78, "max_ratio": 83},  # 模板名以1结尾的条件
    2: {"color_name": "红-橙红色", "min_ratio": 70, "max_ratio": 80},  # 模板名以2结尾的条件
    3: {"color_name": "红-橙红色", "min_ratio": 91, "max_ratio": 100},  # 模板名以3结尾的条件
    4: {"color_name": "红-橙红色", "min_ratio": 85, "max_ratio": 90}  # 模板名以4结尾的条件
}

# 读取游戏图像
path = 'images/test_2.png'
img_c = cv.imread(path)
if img_c is None:
    raise FileNotFoundError(f"无法读取图像：{path}")

height, width = img_c.shape[:2]  # 获取图像尺寸（高度、宽度）

# 定义掩码矩形区域
x1, y1 = 88, 212  # 左上角
x2, y2 = 536, 792  # 右下角
mask_rect = (x1, y1, x2, y2)  # 存储掩码范围用于后续检查

# 创建掩码（区域内为True，区域外为False）
mask = np.zeros((height, width), dtype=np.bool_)  # 初始化全False（区域外）的掩码
mask[y1:y2, x1:x2] = True  # 矩形内设为True
img_c[~mask] = [0, 0, 0]  # ~mask取反（区域外为True），设为黑色（BGR:0,0,0）

# plt.imshow(img_c[:, :, ::-1])
# plt.title("Masked Image")
# plt.axis('off')
# plt.show()

img_g = cv.cvtColor(img_c, cv.COLOR_BGR2GRAY)
img_canny = cv.Canny(img_g, 0, 100)  # 边缘检测

# 多模板匹配，收集结果
all_matches = []  # 存储所有局部匹配结果：[(center_x, center_y, 局部模板名称), ...]
for local_template_path in local_templates:
    # 读取局部模板（灰度图）
    template = cv.imread(local_template_path, 0)
    if template is None:
        print(f"跳过无效模板：{local_template_path}")
        continue
    h, w = template.shape[:2]

    # 模板匹配
    res = cv.matchTemplate(img_canny, template, cv.TM_CCOEFF_NORMED)
    loc = np.where(res >= match_threshold)  # 满足阈值的匹配位置

    # 遍历匹配位置，记录中心坐标和局部模板信息
    for pt in zip(*loc[::-1]):  # (x, y) 左上角坐标
        center_x = pt[0] + w / 2
        center_y = pt[1] + h / 2
        temp_name = os.path.basename(local_template_path)
        all_matches.append((center_x, center_y, temp_name))

# 打印所有匹配结果的中心坐标
print("\n=== 所有模板匹配结果中心坐标 ===")
for i, (cx, cy, temp_name) in enumerate(all_matches, 1):
    print(f"匹配 {i}（模板：{temp_name}）：中心坐标 ({cx:.2f}, {cy:.2f})")
print(f"共检测到 {len(all_matches)} 个局部匹配结果")

# 过滤重复匹配结果
unique_matches = remove_duplicate_matches(all_matches, duplicate_threshold)
print(f"\n按照距离去重后保留 {len(unique_matches)} 个匹配结果（距离阈值：{duplicate_threshold}）")

# 对去重后的匹配结果进行颜色分布统计，并保存分析结果用于筛选
print("\n=== 去重后匹配结果的颜色分布统计 ===")
color_analyzed_matches = []  # 存储包含颜色分析结果的匹配信息
for i, match in enumerate(unique_matches, 1):
    cx, cy, temp_name = match
    # 获取模板尺寸
    template_path = os.path.join("images", temp_name)
    template = cv.imread(template_path, 0)
    if template is None:
        print(f"匹配 {i}（模板：{temp_name}）：无法读取模板，跳过颜色分析")
        continue
    h, w = template.shape[:2]

    # 计算ROI区域（根据模板名最后数字收缩对应角落）
    # 提取模板名中的最后一个数字（1-4），用于确定收缩方向
    temp_base = os.path.splitext(temp_name)[0]  # 去除文件扩展名
    last_part = temp_base.split("_")[-1]  # 获取最后一个字

    # 默认为1（左上角），处理异常情况
    try:
        corner_id = int(last_part)
        if corner_id not in [1, 2, 3, 4]:
            corner_id = 1
    except (ValueError, IndexError):
        corner_id = 1

    # 定义收缩像素量
    shrink = 8  # 主要收缩
    shrink_1 = 2  # 微调收缩

    # 基础坐标（未收缩时的原始范围）
    base_x1 = int(cx - w / 2)
    base_y1 = int(cy - h / 2)
    base_x2 = int(cx + w / 2)
    base_y2 = int(cy + h / 2)

    # 根据角落ID调整坐标
    if corner_id == 1:
        # 1: 收缩左上角
        x1_roi = max(0, base_x1 + shrink)  # 左上角x右移
        y1_roi = max(0, base_y1 + shrink)  # 左上角y下移
        x2_roi = min(img_c.shape[1], base_x2 - shrink_1)  # 右上角x左移（微调）
        y2_roi = min(img_c.shape[0], base_y2 - shrink_1)  # 右下角y上移（微调）
    elif corner_id == 2:
        # 2: 收缩右上角
        x1_roi = max(0, base_x1)
        y1_roi = max(0, base_y1 + shrink)  # 左上角y下移
        x2_roi = min(img_c.shape[1], base_x2 - shrink)  # 右上角x左移
        y2_roi = min(img_c.shape[0], base_y2)
    elif corner_id == 3:
        # 3: 收缩左下角
        x1_roi = max(0, base_x1 + shrink)  # 左上角x右移
        y1_roi = max(0, base_y1)
        x2_roi = min(img_c.shape[1], base_x2)
        y2_roi = min(img_c.shape[0], base_y2 - shrink)  # 右下角y上移
    else:  # corner_id == 4
        # 4: 收缩右下角
        x1_roi = max(0, base_x1)
        y1_roi = max(0, base_y1)
        x2_roi = min(img_c.shape[1], base_x2 - shrink)  # 右上角x左移
        y2_roi = min(img_c.shape[0], base_y2 - shrink)  # 右下角y上移

    # 提取ROI区域
    roi = img_c[y1_roi:y2_roi, x1_roi:x2_roi]
    if roi.size == 0:
        print(f"匹配 {i}（模板：{temp_name}）：ROI区域无效，跳过颜色分析")
        continue

    # 分析颜色分布
    color_stats, valid_pixels, total_pixels = analyze_color_distribution(roi)

    # 保存分析结果
    color_analyzed_matches.append({
        "index": i,
        "match": match,
        "color_stats": color_stats,
        "corner_id": corner_id,
        "valid_pixels": valid_pixels,
        "total_pixels": total_pixels
    })

    # 输出统计结果
    print(f"\n匹配 {i}（模板：{temp_name}，角落ID：{corner_id}）：")
    print(
        f"区域尺寸：{roi.shape[1]}x{roi.shape[0]}，总像素：{total_pixels}，有效像素：{valid_pixels}，占比：{round(valid_pixels / total_pixels * 100, 2)}%")
    print("颜色分布（按占比排序）：")
    for color, count, ratio in color_stats:
        if ratio > 0:  # 只显示有像素的颜色
            print(f"  {color}：{count}像素，占有效像素比例：{ratio}%")

# 根据颜色条件筛选匹配结果
print("\n=== 基于模板ID的颜色条件筛选 ===")
filtered_matches = filter_by_color_condition(color_analyzed_matches, color_conditions)
print(f"\n经过颜色条件筛选后保留 {len(filtered_matches)} 个匹配结果")

# # 基于筛选后的结果执行聚类分组
valid_clusters = cluster_matches(filtered_matches, distance_threshold)
print(f"\n聚类后得到 {len(valid_clusters)} 个有效符号（每组至少 {min_local_matches} 个局部匹配）")

# 结果绘制
img_draw = img_c.copy()
for i, (cluster_cx, cluster_cy, cluster_matches) in enumerate(valid_clusters):
    # 绘制组中心
    cv.circle(img_draw, (int(cluster_cx), int(cluster_cy)), 10, (0, 0, 255), -1)
    # 标注符号ID和局部匹配数
    # text = f"{target_symbol} #{i + 1}, {len(cluster_matches)} matches"
    # cv.putText(img_draw, text, (int(cluster_cx) + 15, int(cluster_cy) - 15),
    #            cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    # print(text)

    # 绘制组内所有局部匹配的矩形框
    for (cx, cy, temp_name) in cluster_matches:
        # 从模板文件获取实际尺寸
        template = cv.imread(os.path.join("images", temp_name), 0)
        if template is not None:
            h, w = template.shape[:2]
        else:
            h, w = 27, 27  # 默认尺寸
        pt1 = (int(cx - w / 2), int(cy - h / 2))
        pt2 = (int(cx + w / 2), int(cy + h / 2))
        cv.rectangle(img_draw, pt1, pt2, (255, 0, 0), 2)

# 显示结果
plt.figure(figsize=(15, 10))
plt.subplot(1, 2, 1)
plt.imshow(img_canny, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(img_draw[:, :, ::-1])
plt.title(f"Valid Symbols: {len(valid_clusters)} (Target: {target_symbol})")
plt.axis('off')
plt.show()
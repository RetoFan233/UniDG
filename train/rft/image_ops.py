import numpy as np
import cv2
import math

def f(r, T=0.6, beta=0.1):
    return np.where(r < T, beta + (1 - beta) / T * r, 1)

# Get the bounding box of the mask
def get_bbox_from_mask(mask):
    h,w = mask.shape[0],mask.shape[1]

    if mask.sum() < 10:
        return 0,h,0,w
    rows = np.any(mask,axis=1)
    cols = np.any(mask,axis=0)
    y1,y2 = np.where(rows)[0][[0,-1]]
    x1,x2 = np.where(cols)[0][[0,-1]]
    return (y1,y2,x1,x2)

# Expand the bounding box
def expand_bbox(mask, yyxx, ratio, min_crop=0):
    y1,y2,x1,x2 = yyxx
    H,W = mask.shape[0], mask.shape[1]

    yyxx_area = (y2-y1+1) * (x2-x1+1)
    r1 = yyxx_area / (H * W)
    r2 = f(r1)
    ratio = math.sqrt(r2 / r1)

    xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    h = ratio * (y2-y1+1)
    w = ratio * (x2-x1+1)
    h = max(h,min_crop)
    w = max(w,min_crop)

    x1 = int(xc - w * 0.5)
    x2 = int(xc + w * 0.5)
    y1 = int(yc - h * 0.5)
    y2 = int(yc + h * 0.5)

    x1 = max(0,x1)
    x2 = min(W,x2)
    y1 = max(0,y1)
    y2 = min(H,y2)
    return (y1,y2,x1,x2)

# Pad the image to a square shape
def pad_to_square(image, pad_value = 255, random = False):
    H,W = image.shape[0], image.shape[1]
    if H == W:
        return image

    padd = abs(H - W)
    if random:
        padd_1 = int(np.random.randint(0,padd))
    else:
        padd_1 = int(padd / 2)
    padd_2 = padd - padd_1

    if len(image.shape) == 2: 
        if H > W:
            pad_param = ((0, 0), (padd_1, padd_2))
        else:
            pad_param = ((padd_1, padd_2), (0, 0))
    elif len(image.shape) == 3: 
        if H > W:
            pad_param = ((0, 0), (padd_1, padd_2), (0, 0))
        else:
            pad_param = ((padd_1, padd_2), (0, 0), (0, 0))

    image = np.pad(image, pad_param, 'constant', constant_values=pad_value)

    return image

# Expand the image and mask
def expand_image_mask(image, mask, ratio=1.4):
    h,w = image.shape[0], image.shape[1]
    H,W = int(h * ratio), int(w * ratio) 
    h1 = int((H - h) // 2)
    h2 = H - h - h1
    w1 = int((W -w) // 2)
    w2 = W -w - w1

    pad_param_image = ((h1,h2),(w1,w2),(0,0))
    pad_param_mask = ((h1,h2),(w1,w2))
    image = np.pad(image, pad_param_image, 'constant', constant_values=255)
    mask = np.pad(mask, pad_param_mask, 'constant', constant_values=0)
    return image, mask

# Convert the bounding box to a square shape
def box2squre(image, box):
    H,W = image.shape[0], image.shape[1]
    y1,y2,x1,x2 = box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    h,w = y2-y1, x2-x1

    if h >= w:
        x1 = cx - h//2
        x2 = cx + h//2
    else:
        y1 = cy - w//2
        y2 = cy + w//2
    x1 = max(0,x1)
    x2 = min(W,x2)
    y1 = max(0,y1)
    y2 = min(H,y2)
    return (y1,y2,x1,x2)

# Crop the predicted image back to the original image
def crop_back( pred, tar_image,  extra_sizes, tar_box_yyxx_crop):
    H1, W1, H2, W2 = extra_sizes
    y1,y2,x1,x2 = tar_box_yyxx_crop    
    pred = cv2.resize(pred, (W2, H2))
    m = 2 # maigin_pixel

    if W1 == H1:
        if m != 0:
            tar_image[y1+m :y2-m, x1+m:x2-m, :] =  pred[m:-m, m:-m]
        else:
            tar_image[y1 :y2, x1:x2, :] =  pred[:, :]
        return tar_image

    if W1 < W2:
        pad1 = int((W2 - W1) / 2)
        pad2 = W2 - W1 - pad1
        pred = pred[:,pad1: -pad2, :]
    else:
        pad1 = int((H2 - H1) / 2)
        pad2 = H2 - H1 - pad1
        pred = pred[pad1: -pad2, :, :]

    gen_image = tar_image.copy()
    if m != 0:
        gen_image[y1+m :y2-m, x1+m:x2-m, :] =  pred[m:-m, m:-m]
    else:
        gen_image[y1 :y2, x1:x2, :] =  pred[:, :]
    
    return gen_image


# Crop the predicted image back to the original image
def crop_back_s1( pred, tar_image,  extra_sizes, tar_box_yyxx_crop, is_histogram_refine=True):
    H1, W1, H2, W2 = extra_sizes
    y1,y2,x1,x2 = tar_box_yyxx_crop    
    pred = cv2.resize(pred, (W2, H2))
    m = 2 # maigin_pixel

    if W1 == H1:
        if m != 0:
            tar_image[y1+m :y2-m, x1+m:x2-m, :] =  pred[m:-m, m:-m]
        else:
            tar_image[y1 :y2, x1:x2, :] =  pred[:, :]
        return tar_image

    if W1 < W2:
        pad1 = int((W2 - W1) / 2)
        pad2 = W2 - W1 - pad1
        pred = pred[:,pad1: -pad2, :]
    else:
        pad1 = int((H2 - H1) / 2)
        pad2 = H2 - H1 - pad1
        pred = pred[pad1: -pad2, :, :]

    gen_image = tar_image.copy()
    if m != 0:
        gen_image[y1+m :y2-m, x1+m:x2-m, :] =  pred[m:-m, m:-m]
    else:
        gen_image[y1 :y2, x1:x2, :] =  pred[:, :]
    
    if is_histogram_refine:
        # 直方图匹配优化：让pred的颜色分布更接近tar_image的相同区域
        roi_h, roi_w = y2 - y1, x2 - x1
        
        # 获取目标区域的参考图像
        tar_roi = tar_image[y1:y2, x1:x2, :].copy()
        gen_roi = gen_image[y1:y2, x1:x2, :].copy()
        
        # 对生成的ROI区域进行直方图匹配
        matched_roi = _histogram_matching(gen_roi, tar_roi)
        
        # 将匹配后的ROI放回gen_image
        gen_image[y1:y2, x1:x2, :] = matched_roi    
    
    #使用高斯融合在tar_box_yyxx_crop区域融合gen_image和tar_image
    blend_width = 10  # 融合区域宽度
    roi_h, roi_w = y2 - y1, x2 - x1
    
    # 容错机制：调整blend_width避免超出边界
    max_blend_width = min(roi_h // 4, roi_w // 4, 20)  # 限制最大融合宽度
    blend_width = min(blend_width, max_blend_width)
    
    # 如果ROI区域太小或blend_width为0，直接返回不进行融合
    if blend_width <= 0 or roi_h <= 4 or roi_w <= 4:
        return gen_image
    
    # 创建非线性高斯权重mask，实现四分之一边界区域接近0，四分之三中心区域接近1
    mask = np.zeros((roi_h, roi_w), dtype=np.float32)
    
    # 向量化计算距离矩阵
    y_coords, x_coords = np.ogrid[0:roi_h, 0:roi_w]
    
    # 计算到各边界的距离
    dist_to_edges = np.minimum(
        np.minimum(y_coords, roi_h - 1 - y_coords),
        np.minimum(x_coords, roi_w - 1 - x_coords)
    )
    
    # 归一化距离到0-1范围
    max_possible_dist = min(roi_h // 2, roi_w // 2)
    if max_possible_dist > 0:
        normalized_dist = np.clip(dist_to_edges.astype(np.float32) / max_possible_dist, 0, 1)
        
        # 非线性权重映射
        boundary_threshold = 0.25  # 边界区域阈值
        
        # 边界四分之一区域：使用极小权重
        boundary_mask = normalized_dist <= boundary_threshold
        mask[boundary_mask] = (normalized_dist[boundary_mask] / boundary_threshold) * 0.02  # 最大权重0.02
        
        # 中心四分之三区域：快速上升到接近1
        center_mask = normalized_dist > boundary_threshold
        if np.any(center_mask):
            # 重新映射中心区域距离到0-1
            center_normalized = (normalized_dist[center_mask] - boundary_threshold) / (1 - boundary_threshold)
            
            # 使用幂函数实现快速上升（可调整指数来改变曲线形状）
            power_factor = 0.4  # 小于1快速上升，大于1缓慢上升
            mask[center_mask] = np.power(center_normalized, power_factor)
    
    # 轻微的高斯平滑（可选，保持非线性特性）
    if blend_width > 2:
        kernel_size = max(3, blend_width // 3 * 2 + 1)  # 更小的核
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        try:
            sigma = max(0.5, blend_width / 8)  # 更小的sigma
            mask_blurred = cv2.GaussianBlur(mask, (kernel_size, kernel_size), sigma)
            
            # 强制边界保持接近0
            edge_width = max(1, blend_width // 4)
            mask_blurred[:edge_width, :] *= 0.1    # 上边界
            mask_blurred[-edge_width:, :] *= 0.1   # 下边界
            mask_blurred[:, :edge_width] *= 0.1    # 左边界
            mask_blurred[:, -edge_width:] *= 0.1   # 右边界
            
            mask = mask_blurred
        except Exception as e:
            print(f"高斯模糊失败，使用原始非线性mask: {e}")
    
    # 扩展mask到3个通道
    mask_3d = np.stack([mask, mask, mask], axis=2)
    
    # 融合图像：gen_image中的roi区域与tar_image的对应区域进行融合
    roi_gen = gen_image[y1:y2, x1:x2, :].astype(np.float32)
    roi_tar = tar_image[y1:y2, x1:x2, :].astype(np.float32)
    
    # 使用高斯权重进行融合：权重高的地方更多使用gen_image，权重低的地方更多使用tar_image
    blended_roi = roi_tar * (1 - mask_3d) + roi_gen * mask_3d
    gen_image[y1:y2, x1:x2, :] = blended_roi.astype(np.uint8)
    
    return gen_image


def _histogram_matching(source, reference):
    """
    对source图像进行直方图匹配，使其颜色分布接近reference图像
    
    Args:
        source: 源图像 (需要调整的图像)
        reference: 参考图像 (目标颜色分布)
    
    Returns:
        matched: 直方图匹配后的图像
    """
    matched = np.zeros_like(source)
    
    # 对每个颜色通道分别进行直方图匹配
    for channel in range(source.shape[2]):
        matched[:, :, channel] = _match_histogram_channel(
            source[:, :, channel], 
            reference[:, :, channel]
        )
    
    return matched


def _match_histogram_channel(source, reference):
    """
    对单个通道进行直方图匹配
    """
    # 计算累积分布函数 (CDF)
    def get_cdf(image):
        hist, bins = np.histogram(image.flatten(), 256, [0, 256])
        cdf = hist.cumsum()
        cdf_normalized = cdf / float(cdf.max())
        return cdf_normalized
    
    # 获取源图像和参考图像的CDF
    source_cdf = get_cdf(source)
    reference_cdf = get_cdf(reference)
    
    # 创建映射表
    lookup_table = np.zeros(256, dtype=np.uint8)
    
    for i in range(256):
        # 找到参考CDF中最接近源CDF[i]的值
        diff = np.abs(reference_cdf - source_cdf[i])
        lookup_table[i] = np.argmin(diff)
    
    # 应用映射表
    matched = cv2.LUT(source, lookup_table)
    
    return matched

def crop_back_smooth(pred, tar_image, extra_sizes, tar_box_yyxx_crop, blend_method="gaussian", blend_width=10):
    """
    使用平滑融合将预测图像裁剪回原始图像
    
    Args:
        pred: 预测的图像
        tar_image: 目标图像
        extra_sizes: [H1, W1, H2, W2]
        tar_box_yyxx_crop: 裁剪框坐标
        blend_method: 融合方法 ("gaussian" 或 "poisson")
        blend_width: 融合区域宽度
    """
    H1, W1, H2, W2 = extra_sizes
    y1, y2, x1, x2 = tar_box_yyxx_crop    
    pred = cv2.resize(pred, (W2, H2))
    m = 2  # margin_pixel

    # 修复填充逻辑
    if W1 < W2:
        # 宽度需要裁剪
        pad1 = int((W2 - W1) / 2)
        pad2 = W2 - W1 - pad1
        pred = pred[:, pad1: W2-pad2, :]  # 修复：确保不会超出边界
    elif H1 < H2:
        # 高度需要裁剪  
        pad1 = int((H2 - H1) / 2)
        pad2 = H2 - H1 - pad1
        pred = pred[pad1: H2-pad2, :, :]  # 修复：确保不会超出边界
    
    # 确保pred的尺寸与目标区域匹配
    target_h, target_w = y2 - y1, x2 - x1
    if pred.shape[0] != target_h or pred.shape[1] != target_w:
        pred = cv2.resize(pred, (target_w, target_h))

    gen_image = tar_image.copy()
    
    if blend_method == "gaussian":
        return _gaussian_blend(gen_image, pred, y1, y2, x1, x2, m, blend_width)
    elif blend_method == "poisson":
        return _poisson_blend(gen_image, pred, y1, y2, x1, x2, m)
    else:
        # 原始方法
        if m != 0:
            gen_image[y1+m:y2-m, x1+m:x2-m, :] = pred[m:-m, m:-m]
        else:
            gen_image[y1:y2, x1:x2, :] = pred[:, :]
        return gen_image

def _gaussian_blend(gen_image, pred, y1, y2, x1, x2, m, blend_width):
    """高斯权重融合"""
    # 获取要替换的区域
    roi_h, roi_w = y2 - y1, x2 - x1
    
    # 创建高斯权重mask
    mask = np.ones((roi_h, roi_w), dtype=np.float32)
    
    # 在边界区域创建渐变权重
    for i in range(blend_width):
        weight = (i + 1) / blend_width
        # 上边界
        if i < roi_h:
            mask[i, :] = weight
        # 下边界
        if roi_h - 1 - i >= 0:
            mask[roi_h - 1 - i, :] = weight
        # 左边界
        if i < roi_w:
            mask[:, i] = np.minimum(mask[:, i], weight)
        # 右边界
        if roi_w - 1 - i >= 0:
            mask[:, roi_w - 1 - i] = np.minimum(mask[:, roi_w - 1 - i], weight)
    
    # 应用高斯平滑到权重mask
    mask = cv2.GaussianBlur(mask, (blend_width*2+1, blend_width*2+1), blend_width/3)
    
    # 扩展mask到3个通道
    mask_3d = np.stack([mask, mask, mask], axis=2)
    
    # 融合图像
    roi_orig = gen_image[y1:y2, x1:x2, :].astype(np.float32)
    roi_pred = pred.astype(np.float32)
    
    blended_roi = roi_orig * (1 - mask_3d) + roi_pred * mask_3d
    gen_image[y1:y2, x1:x2, :] = blended_roi.astype(np.uint8)
    
    return gen_image

def _poisson_blend(gen_image, pred, y1, y2, x1, x2, m):
    """泊松融合"""
    try:
        # 创建mask - 需要指定要融合的区域
        mask = np.ones((y2-y1, x2-x1), dtype=np.uint8) * 255
        
        # 在边界处留出一些空间以避免边界效应
        if m > 0:
            mask[m:-m, m:-m] = 255
            mask[:m, :] = 0
            mask[-m:, :] = 0
            mask[:, :m] = 0
            mask[:, -m:] = 0
        
        # 计算融合的中心点
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        
        # 使用OpenCV的泊松融合
        blended = cv2.seamlessClone(
            pred.astype(np.uint8), 
            gen_image.astype(np.uint8), 
            mask, 
            center, 
            cv2.NORMAL_CLONE
        )
        
        return blended
        
    except Exception as e:
        print(f"Poisson blending failed: {e}, falling back to gaussian blend")
        return _gaussian_blend(gen_image, pred, y1, y2, x1, x2, m, 15)
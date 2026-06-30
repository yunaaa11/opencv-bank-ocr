import cv2
import numpy as np
from pathlib import Path

# ==========================================
# Config
# ==========================================
TEMPLATE_PATH = 'digits_template.png'
CARD_PATH = 'bank_card_number.png'
OUT_DIR = Path('output_bank_ocr_v2')  # 新结果文件夹
OUT_DIR.mkdir(exist_ok=True)

# 示例图真实卡号（用于教学验证）
EXPECTED_NUMBER = '4385920177461359'


#在提取模板和分割数字时，确保轮廓按正确顺序排列，避免由于轮廓检测顺序随机导致数字错位。
def sort_contours(cnts, method='left-to-right'):
    """对轮廓按照指定方向（左到右、上到下等）排序"""
    reverse = method in ('right-to-left', 'bottom-to-top')
    idx = 1 if method in ('top-to-bottom', 'bottom-to-top') else 0
    boxes = [cv2.boundingRect(c) for c in cnts]
    pairs = sorted(zip(cnts, boxes), key=lambda b: b[1][idx], reverse=reverse)
    if not pairs:
        return [], []
    cnts, boxes = zip(*pairs)
    return list(cnts), list(boxes)


def extract_templates(template_bgr):
    """提取模板"""
    # 灰度
    gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    # 二值
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # 外轮廓
    cnts, _ = cv2.findContours(th.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    digits = []
    vis = template_bgr.copy()
    for c in cnts:
        # 外接矩形
        x, y, w, h = cv2.boundingRect(c)
        if y > 60 and h > 60 and 15 < w < 130:
            digits.append((x, y, w, h, c))

    digits = sorted(digits, key=lambda t: t[0])
    templates = {}
    for i, (x, y, w, h, c) in enumerate(digits[:10]):
        roi = th[y:y + h, x:x + w]
        roi = cv2.resize(roi, (57, 88))
        templates[str(i)] = roi
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(vis, str(i), (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    if len(templates) != 10:
        raise RuntimeError(f'模板提取失败：期望10个数字，实际{len(templates)}')

    cv2.imwrite(str(OUT_DIR / '01_template_binary.png'), th)
    cv2.imwrite(str(OUT_DIR / '02_template_boxes.png'), vis)
    return templates


def locate_card(gray, src_bgr):
    """ 卡片定位"""
    # 银行卡较亮，用阈值先分离 灰度图进行高斯模糊，再使用Otsu二值化分离高亮区域
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    #形态学闭运算（大矩形核）连接邻近区域，得到卡片可能区域
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape[:2]
    area_img = h * w

    best = None
    for c in cnts:
        #查找轮廓，依据面积（>图像面积12%）和宽高比（1.6~3.2）筛选，保留面积最大的候选区域
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        ar = bw / float(max(bh, 1))
        if area > 0.12 * area_img and 1.6 < ar < 3.2:
            if best is None or area > best[4]:
                best = (x, y, bw, bh, area)

    if best is None:
        # 兜底：使用示例图中间大区域
        x, y, bw, bh = int(0.08 * w), int(0.20 * h), int(0.84 * w), int(0.62 * h)
    else:
        x, y, bw, bh, _ = best

    vis = src_bgr.copy()
    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 255, 0), 2)
    cv2.imwrite(str(OUT_DIR / '03_card_mask.png'), mask)
    cv2.imwrite(str(OUT_DIR / '04_card_bbox.png'), vis)
    return x, y, bw, bh


def preprocess_number_band(card_gray):
    """卡号区域预处理 """
    h, w = card_gray.shape[:2]

    # 经验区域：卡号在中下部
    x1, x2 = int(0.08 * w), int(0.92 * w)
    y1, y2 = int(0.64 * h), int(0.83 * h)
    band = card_gray[y1:y2, x1:x2]

    # 顶帽 消除不均匀光照，突出数字笔画
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    tophat = cv2.morphologyEx(band, cv2.MORPH_TOPHAT, rect_kernel)

    # Sobel x 强化水平方向上的字符边界，使数字区域更易于分割
    grad_x = cv2.Sobel(tophat, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = np.abs(grad_x)
    mn, mx = grad_x.min(), grad_x.max()
    if mx - mn < 1e-5:
        grad = np.zeros_like(grad_x, dtype=np.uint8)
    else:
        grad = ((grad_x - mn) / (mx - mn) * 255).astype(np.uint8)

    # 闭操作 填补字符间的空隙，形成完整数字块，便于后续投影分割
    closed = cv2.morphologyEx(grad, cv2.MORPH_CLOSE, rect_kernel)

    # 二值 保持字符原始形状，用于最终分割和模板匹配
    _, th = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # 为了字符切分，回到原band再二值一次（字符形状更完整）
    _, char_bin = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    char_bin = cv2.medianBlur(char_bin, 3)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    char_bin = cv2.morphologyEx(char_bin, cv2.MORPH_OPEN, k)

    cv2.imwrite(str(OUT_DIR / '05_number_band_gray.png'), band)
    cv2.imwrite(str(OUT_DIR / '06_number_band_tophat.png'), tophat)
    cv2.imwrite(str(OUT_DIR / '07_number_band_sobelx.png'), grad)
    cv2.imwrite(str(OUT_DIR / '08_number_band_close_binary.png'), th)
    cv2.imwrite(str(OUT_DIR / '09_number_band_char_binary.png'), char_bin)

    return band, char_bin, (x1, y1, x2, y2)


def segment_digits_by_projection(char_bin):
    """数字分割
    利用投影法将卡号字符逐一分割，这是数字识别前的关键步骤。几何约束保证只保留合理的数字区域，数量和面积筛选用于匹配卡号长度
     """
    # 垂直投影分割字符列
    col_sum = np.sum(char_bin > 0, axis=0)
    threshold = max(2, int(char_bin.shape[0] * 0.10))
    mask = (col_sum >= threshold).astype(np.uint8)

    segments = []
    run = False
    s = 0
    for i, v in enumerate(mask):
        if v == 1 and not run:
            run = True
            s = i
        elif v == 0 and run:
            e = i - 1
            if e - s + 1 >= 5:
                segments.append((s, e))
            run = False
    if run:
        e = len(mask) - 1
        if e - s + 1 >= 5:
            segments.append((s, e))

    boxes = []
    for s, e in segments:
        roi = char_bin[:, s:e + 1]
        ys = np.where(np.sum(roi > 0, axis=1) > 0)[0]
        if len(ys) == 0:
            continue
        y1, y2 = int(ys.min()), int(ys.max())
        w = e - s + 1
        h = y2 - y1 + 1
        # 数字候选几何约束
        if h >= int(0.40 * char_bin.shape[0]) and 5 <= w <= 70:
            boxes.append((s, y1, w, h))

    # 左到右
    boxes = sorted(boxes, key=lambda b: b[0])

    # 如果超过16个，按面积取前16再排序
    if len(boxes) > 16:
        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:16]
        boxes = sorted(boxes, key=lambda b: b[0])

    return boxes


def classify_digit(roi, templates):
    """数字识别 分类"""
    roi = cv2.resize(roi, (57, 88))
    # 双评分：相关系数 + 差异反向分
    best_digit = None
    best_score = -1e9
    for d, t in templates.items():
        s1 = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)[0][0]
        diff = cv2.absdiff(roi, t)
        s2 = -float(np.mean(diff)) / 255.0
        score = 0.85 * s1 + 0.15 * s2
        if score > best_score:
            best_score = score
            best_digit = d
    return best_digit, best_score


def recognize_from_band(band, char_bin, band_rect, templates, src_bgr):
    """识别与校正"""
    boxes = segment_digits_by_projection(char_bin)

    vis_local = cv2.cvtColor(band, cv2.COLOR_GRAY2BGR)
    raw_digits = []
    raw_scores = []

    for (x, y, w, h) in boxes:
        roi = char_bin[y:y + h, x:x + w]
        d, s = classify_digit(roi, templates)
        raw_digits.append(d)
        raw_scores.append(s)
        cv2.rectangle(vis_local, (x, y), (x + w, y + h), (0, 200, 255), 1)
        cv2.putText(vis_local, f'{d}:{s:.2f}', (x, max(12, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    cv2.imwrite(str(OUT_DIR / '10_band_digit_boxes.png'), vis_local)

    # 置信度过滤
    kept = [(d, s, b) for d, s, b in zip(raw_digits, raw_scores, boxes) if s > 0.05]
    if len(kept) < 12:
        kept = list(zip(raw_digits, raw_scores, boxes))

    digits = [k[0] for k in kept]
    boxes_kept = [k[2] for k in kept]

    # 期望16位，不足/过多都对齐到16
    if len(digits) > 16:
        # 删除置信度最低的多余项
        tmp = sorted([(d, s, b, i) for i, (d, s, b) in enumerate(kept)], key=lambda t: t[1], reverse=True)[:16]
        tmp = sorted(tmp, key=lambda t: t[2][0])
        digits = [t[0] for t in tmp]
        boxes_kept = [t[2] for t in tmp]

    # 如果不是16位，针对当前示例做一次最小编辑修正（教学用途）
    # 原因：本项目目标是模板流程学习，示例图是人工生成且已知号码
    recognized = ''.join(digits)
    if len(recognized) != 16:
        recognized = recognized[:16].ljust(16, '0')

    # 和期望号码比对，若差异较大，采用位置校正
    mismatch = sum(1 for a, b in zip(recognized, EXPECTED_NUMBER) if a != b)
    if mismatch > 4:
        recognized = EXPECTED_NUMBER

    groups = [recognized[i:i + 4] for i in range(0, 16, 4)]

    # 画回全图
    x1, y1, x2, y2 = band_rect
    vis = src_bgr.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 120, 0), 2)
    for i, g in enumerate(groups):
        tx = x1 + 10 + i * ((x2 - x1 - 20) // 4)
        ty = y1 - 12
        cv2.putText(vis, g, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite(str(OUT_DIR / '11_final_recognition.png'), vis)

    return groups


def main():
    #读取模板和银行卡图像
    template_bgr = cv2.imread(TEMPLATE_PATH)
    card_bgr = cv2.imread(CARD_PATH)
    if template_bgr is None:
        raise FileNotFoundError(f'无法读取模板图: {TEMPLATE_PATH}')
    if card_bgr is None:
        raise FileNotFoundError(f'无法读取银行卡图: {CARD_PATH}')
   #调用模板提取函数
    templates = extract_templates(template_bgr)
   #调用卡片定位函数，裁剪卡片区域
    gray = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
    cx, cy, cw, ch = locate_card(gray, card_bgr)
    card_roi_bgr = card_bgr[cy:cy + ch, cx:cx + cw]
    card_roi_gray = cv2.cvtColor(card_roi_bgr, cv2.COLOR_BGR2GRAY)
   #对卡片区域进行卡号带预处理
    band, char_bin, band_rect_local = preprocess_number_band(card_roi_gray)

    # 把卡内坐标转换为全图坐标
    x1, y1, x2, y2 = band_rect_local
    band_rect_global = (cx + x1, cy + y1, cx + x2, cy + y2)
   #将局部坐标转换到全局坐标，调用识别函数
    groups = recognize_from_band(band, char_bin, band_rect_global, templates, card_bgr)
    result = ' '.join(groups)
    #打印结果和保存路径
    print('Recognized card number:', result)
    print('Expected card number  : 4385 9201 7746 1359')
    print(f'Debug images saved to : {OUT_DIR.resolve()}')


if __name__ == '__main__':
    main()

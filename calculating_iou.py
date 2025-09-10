from pathlib import Path

ground_truth="Asadbek2_ground"
Annotation="Asadbek2"

ground_paths=list(Path(ground_truth).glob('*.*'))
# print(len(ground_paths))
pred_paths=list(Path(Annotation).glob("*.*"))

def yolo_to_xyxy(box):
    x, y, w, h = box
    return (x - w/2, y - h/2, x + w/2, y + h/2)

def iou_yolo(box1, box2):
    x1_min, y1_min, x1_max, y1_max = yolo_to_xyxy(box1)
    x2_min, y2_min, x2_max, y2_max = yolo_to_xyxy(box2)

    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)

    inter_w = max(0, inter_xmax - inter_xmin)
    inter_h = max(0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union = area1 + area2 - inter_area

    return inter_area / union if union > 0 else 0.0

def read_yolo_txt(path):
    boxes = []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:

                x, y, w, h = map(float, parts[1:5])
                boxes.append((x, y, w, h))
    return boxes
s=0
for i in range(len(ground_paths)):
    gt_boxes   = read_yolo_txt(ground_paths[i])
    pred_boxes = read_yolo_txt(pred_paths[i])

    for i, gt in enumerate(gt_boxes):
        for j, pred in enumerate(pred_boxes):
            print(f"GT {i} vs Pred {j} IoU:", iou_yolo(gt, pred))
            s+=iou_yolo(gt,pred)

print(s/len(ground_paths))
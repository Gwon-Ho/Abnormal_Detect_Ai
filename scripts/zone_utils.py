"""zone_config.yaml에서 zone 영역을 읽어오는 공용 유틸. 좌표 하드코딩으로 인한 동기화 누락을 방지한다.

zone은 두 가지 형태로 정의될 수 있다.
  bbox_relative           : [x0, y0, x1, y1]  축 정렬 사각형 (기존 형식)
  rotated_rect_relative   : {center: [cx, cy], size: [w, h], angle_deg: a}  회전 사각형

CCTV 화각이 기울어져 있어 축 정렬 사각형으로는 A/B/C가 서로 겹친다. 회전 사각형은 그 때문에
추가된 형식이며, 두 형식이 모두 있으면 회전 쪽을 우선한다.

좌표는 전부 상대값(0~1)이라 해상도가 달라도 그대로 쓸 수 있다. 단 angle_deg는 픽셀 공간의
각도이므로, 종횡비가 다른 영상에 적용하면 어긋난다 (D01 계열은 전부 4:3이라 문제없음).
"""
import cv2
import numpy as np
import yaml
from config import ZONE_CONFIG


def _load_config():
    with open(ZONE_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_zone(zone_key: str):
    config = _load_config()
    zone = config["zones"].get(zone_key)
    if zone is None:
        available = [k for k, v in config["zones"].items() if v]
        raise KeyError(f"zone '{zone_key}'가 zone_config.yaml에 없거나 비어 있습니다. "
                       f"정의된 zone: {available}")
    return zone


def load_zone_bbox(zone_key: str, field: str = "bbox_relative") -> tuple:
    """축 정렬 상대좌표 (x0, y0, x1, y1)를 돌려준다.

    B_cut_center처럼 dynamic ROI로 설계돼 확정 좌표가 아직 없는 zone은
    임시 고정값인 `<field>_fallback`으로 대체한다.
    """
    bbox, _ = load_zone_bbox_with_source(zone_key, field)
    return bbox


def load_zone_bbox_with_source(zone_key: str, field: str = "bbox_relative") -> tuple:
    """(bbox, 실제로 사용한 필드명)을 함께 돌려준다."""
    zone = _get_zone(zone_key)
    for candidate in (field, f"{field}_fallback"):
        if candidate in zone:
            return tuple(zone[candidate]), candidate
    raise KeyError(f"zone '{zone_key}'에 '{field}'도 '{field}_fallback'도 없습니다. "
                   f"가진 키: {sorted(zone)}")


def load_zone_rotated(zone_key: str):
    """회전 사각형 정의를 (center, size, angle_deg)로 돌려준다. 없으면 None."""
    rot = _get_zone(zone_key).get("rotated_rect_relative")
    if not rot:
        return None
    return tuple(rot["center"]), tuple(rot["size"]), float(rot["angle_deg"])


def load_zone_polygon(zone_key: str, img_w: int, img_h: int) -> np.ndarray:
    """zone 경계를 픽셀 좌표 4점 다각형으로 돌려준다 (그리기·마스크 공용).

    회전 정의가 있으면 그것을, 없으면 축 정렬 bbox를 다각형으로 변환한다.
    반환 shape는 (4, 2) int32.
    """
    rot = load_zone_rotated(zone_key)
    if rot is not None:
        (cx, cy), (rw, rh), angle = rot
        rect = ((cx * img_w, cy * img_h), (rw * img_w, rh * img_h), angle)
        return cv2.boxPoints(rect).astype(np.int32)

    x0, y0, x1, y1 = load_zone_bbox(zone_key)
    px0, py0 = int(x0 * img_w), int(y0 * img_h)
    px1, py1 = int(x1 * img_w), int(y1 * img_h)
    return np.array([[px0, py0], [px1, py0], [px1, py1], [px0, py1]], dtype=np.int32)


def is_rotated(zone_key: str) -> bool:
    return load_zone_rotated(zone_key) is not None


def crop_zone(frame: np.ndarray, zone_key: str, rotated=None) -> np.ndarray:
    """프레임에서 zone 영역을 잘라낸다. 회전 정의가 있으면 축 정렬로 펴서 잘라낸다.

    회전 zone은 warpAffine 한 번으로 처리한다. 출력 크기만큼만 계산하므로
    (전체 프레임을 돌린 뒤 자르는 방식과 달리) 실시간 추론 루프에서도 부담이 적다.

    rotated: load_zone_rotated() 결과를 미리 넘기면 매 프레임 YAML을 다시 읽지 않는다.
    """
    h, w = frame.shape[:2]
    if rotated is None:
        rotated = load_zone_rotated(zone_key)

    if rotated is None:
        x0, y0, x1, y1 = load_zone_bbox(zone_key)
        return frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]

    (cx, cy), (rw, rh), angle = rotated
    center = (cx * w, cy * h)
    out_w, out_h = max(1, int(round(rw * w))), max(1, int(round(rh * h)))

    # center를 축으로 이미지를 -angle만큼 돌려 사각형을 축 정렬로 만들고,
    # 동시에 사각형 중심이 출력 이미지 중앙에 오도록 평행이동한다.
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    m[0, 2] += out_w / 2 - center[0]
    m[1, 2] += out_h / 2 - center[1]
    return cv2.warpAffine(frame, m, (out_w, out_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)

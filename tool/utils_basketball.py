#!/usr/bin/env python
# coding: utf-8

"""
Basketball shot detection utilities.
Refactored for robust missed-shot detection, vectorized trajectory analysis,
and clean architecture without global state.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Set, Optional
from datetime import datetime
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================
@dataclass
class ShotConfig:
    # Made Shot Parameters
    made_before_frames: int = 12
    made_after_frames: int = 20
    made_horiz_margin: float = 0.50
    made_min_points: int = 4
    made_min_after_crossing: int = 2
    made_crossing_margin: float = 0.35   # tighter horizontal band at the actual crossing frame
    
    # Missed Shot Parameters
    miss_before_frames: int = 45
    miss_after_frames: int = 35
    miss_horiz_margin: float = 0.75
    miss_min_points: int = 6
    miss_vert_proximity: float = 1.6      # Hoop height multiplier
    miss_upward_trend: float = 4.0       # Avg upward Y-delta threshold
    miss_downward_trend: float = 4.0     # Avg downward Y-delta threshold
    
    # General
    max_hoop_frame_dist: int = 3
    dedup_window: int = 30               # Frames to merge overlapping detections
    verbose: bool = True

    # Shot zone classification (APPROXIMATE — no court calibration/homography exists,
    # so this uses the rim's pixel width as a rough pixels-per-foot reference and the
    # ball's horizontal offset from rim center as a proxy for shot distance. Camera
    # angle and depth are not accounted for; treat zone labels as indicative, not exact.
    rim_diameter_ft: float = 1.5     # real-world rim diameter, used to scale pixels -> feet
    zone_sr_max_ft: float = 8.0      # Short Range: 0-8 ft
    zone_mr_max_ft: float = 16.0     # Mid Range: 8-16 ft
    zone_lr_max_ft: float = 22.0     # Long Range: 16-22 ft; beyond this = 3P
import yaml  # add to top imports

@classmethod
def _from_yaml(cls, path: str) -> "ShotConfig":
    with open(path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}
    valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
    unknown = set(raw) - valid_fields
    if unknown:
        raise ValueError(f"Unknown ShotConfig keys in {path}: {unknown}")
    return cls(**raw)

ShotConfig.from_yaml = _from_yaml

# ============================================================
# UTILITY FUNCTIONS
# ============================================================
def get_box_center(row: pd.Series) -> Tuple[float, float]:
    return (float(row['box_x1']) + float(row['box_x2'])) / 2.0, \
           (float(row['box_y1']) + float(row['box_y2'])) / 2.0


def get_hoop_geometry(row: pd.Series) -> Dict[str, float]:
    x1, y1 = min(float(row['box_x1']), float(row['box_x2'])), min(float(row['box_y1']), float(row['box_y2']))
    x2, y2 = max(float(row['box_x1']), float(row['box_x2'])), max(float(row['box_y1']), float(row['box_y2']))
    return {
        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
        'width': x2 - x1, 'height': y2 - y1,
        'center_x': (x1 + x2) / 2.0, 'center_y': (y1 + y2) / 2.0
    }


def find_nearest_hoop(frame_idx: int, df_hoop: pd.DataFrame, max_dist: int) -> Optional[pd.Series]:
    if df_hoop.empty:
        return None
    diffs = (df_hoop['frame_index'] - frame_idx).abs()
    idx = diffs.idxmin()
    return df_hoop.loc[idx] if diffs.loc[idx] <= max_dist else None


# ============================================================
# TRAJECTORY BUILDER
# ============================================================
def build_ball_trajectory(
    df_ball: pd.DataFrame,
    center_frame: int,
    before_frames: int,
    after_frames: int,
    df_hoop: pd.DataFrame
) -> List[Dict]:
    mask = (df_ball['frame_index'] >= center_frame - before_frames) & \
           (df_ball['frame_index'] <= center_frame + after_frames)
    traj_df = df_ball[mask].sort_values('frame_index')
    
    trajectory = []
    for _, b in traj_df.iterrows():
        hoop = find_nearest_hoop(int(b['frame_index']), df_hoop, ShotConfig.max_hoop_frame_dist)
        if hoop is None:
            continue
            
        bx, by = get_box_center(b)
        hg = get_hoop_geometry(hoop)
        trajectory.append({
            'frame': int(b['frame_index']),
            'ball_x': bx, 'ball_y': by,
            'hoop_x1': hg['x1'], 'hoop_y1': hg['y1'],
            'hoop_x2': hg['x2'], 'hoop_y2': hg['y2'],
            'hoop_cx': hg['center_x'], 'hoop_cy': hg['center_y'],
            'hoop_w': hg['width'], 'hoop_h': hg['height'],
            'hoop_id': hoop['obj_box_id']
        })
    return trajectory


# ============================================================
# HORIZONTAL ALIGNMENT CHECKS
# ============================================================
def is_horizontally_aligned(point: Dict, margin_mult: float) -> bool:
    w = point['hoop_w']
    if w <= 0: return False
    margin = w * margin_mult
    return point['hoop_x1'] - margin <= point['ball_x'] <= point['hoop_x2'] + margin


def classify_shot_zone(ball_x: float, hoop_cx: float, hoop_w: float, cfg: "ShotConfig") -> str:
    """Approximate shot-distance zone from horizontal pixel offset to rim center,
    scaled by rim width. See ShotConfig docstring note: this is a 2D horizontal
    approximation only, not a true court-calibrated distance."""
    if hoop_w <= 0:
        return 'UNK'
    px_per_ft = hoop_w / cfg.rim_diameter_ft
    dist_ft = abs(ball_x - hoop_cx) / px_per_ft
    if dist_ft <= cfg.zone_sr_max_ft:
        return 'SR'
    elif dist_ft <= cfg.zone_mr_max_ft:
        return 'MR'
    elif dist_ft <= cfg.zone_lr_max_ft:
        return 'LR'
    else:
        return '3P'


# ============================================================
# MADE SHOT DETECTION
# ============================================================
def detect_made_shot(traj: List[Dict], cfg: ShotConfig) -> Optional[Dict]:
    if len(traj) < cfg.made_min_points:
        return None

    aligned = [p for p in traj if is_horizontally_aligned(p, cfg.made_horiz_margin)]
    if len(aligned) < cfg.made_min_points:
        return None

    aligned.sort(key=lambda p: p['frame'])

    for i in range(1, len(aligned)):
        prev, curr = aligned[i - 1], aligned[i]
        if curr['ball_y'] <= prev['ball_y']: continue
        if prev['ball_y'] >= prev['hoop_cy']: continue
        if curr['ball_y'] < curr['hoop_cy']: continue

        # Crossing point must be near rim center, not clipping the rim edge
        rim_half_w = curr['hoop_w'] * cfg.made_crossing_margin
        if not (curr['hoop_cx'] - rim_half_w <= curr['ball_x'] <= curr['hoop_cx'] + rim_half_w):
            continue

        crossing_frame = curr['frame']
        after = [p for p in aligned if p['frame'] > crossing_frame]
        if len(after) < cfg.made_min_after_crossing: continue

        if not any(p['ball_y'] >= p['hoop_y2'] for p in after):
            continue

        # Reject rim-outs: ball bouncing back above rim after "crossing" isn't a make
        if any(p['ball_y'] < curr['hoop_cy'] for p in after):
            continue

        if aligned[-1]['ball_y'] <= aligned[0]['ball_y']:
            continue

        rim_offset = abs(curr['ball_x'] - curr['hoop_cx']) / max(rim_half_w, 1e-6)
        confidence = max(0.0, 1.0 - rim_offset) * min(1.0, len(aligned) / (cfg.made_min_points * 2))
        zone = classify_shot_zone(curr['ball_x'], curr['hoop_cx'], curr['hoop_w'], cfg)
        return {
            'frame': crossing_frame, 'hoop_box_id': curr['hoop_id'],
            'confidence': confidence, 'ball_x': curr['ball_x'], 'ball_y': curr['ball_y'],
            'hoop_cx': curr['hoop_cx'], 'hoop_w': curr['hoop_w'], 'zone': zone
        }


# ============================================================
# MISSED SHOT DETECTION (ROBUST)
# ============================================================
def detect_missed_shot(traj: List[Dict], cfg: ShotConfig) -> Optional[Dict]:
    if len(traj) < cfg.miss_min_points:
        return None

    aligned = [p for p in traj if is_horizontally_aligned(p, cfg.miss_horiz_margin)]
    if len(aligned) < cfg.miss_min_points:
        return None

    aligned.sort(key=lambda p: p['frame'])

    if detect_made_shot(traj, cfg) is not None:
        return None

    y_vals = np.array([p['ball_y'] for p in aligned])
    apex_idx = int(np.argmin(y_vals))
    apex_point = aligned[apex_idx]

    hoop_h = max(apex_point['hoop_h'], 1.0)
    if abs(apex_point['ball_y'] - apex_point['hoop_cy']) > hoop_h * cfg.miss_vert_proximity:
        return None

    before_y = y_vals[:apex_idx]
    after_y = y_vals[apex_idx + 1:]

    # Allow apex at the edge of the window (only one side available) instead of rejecting outright
    if len(before_y) < 2 and len(after_y) < 2:
        return None

    avg_up = -np.mean(np.diff(before_y)) if len(before_y) >= 2 else None
    avg_down = np.mean(np.diff(after_y)) if len(after_y) >= 2 else None

    if avg_up is not None and avg_up < cfg.miss_upward_trend:
        return None
    if avg_down is not None and avg_down < cfg.miss_downward_trend:
        return None
    if avg_up is None and avg_down is None:
        return None

    trend_strength = np.nanmean([v for v in (avg_up, avg_down) if v is not None])
    confidence = min(1.0, trend_strength / (cfg.miss_upward_trend * 2))
    zone = classify_shot_zone(apex_point['ball_x'], apex_point['hoop_cx'], apex_point['hoop_w'], cfg)
    return {
        'frame': int(apex_point['frame']), 'hoop_box_id': apex_point['hoop_id'],
        'confidence': float(confidence), 'ball_x': apex_point['ball_x'], 'ball_y': apex_point['ball_y'],
        'hoop_cx': apex_point['hoop_cx'], 'hoop_w': apex_point['hoop_w'], 'zone': zone
    }

# ============================================================
# DEDUPLICATION (NMS-like)
# ============================================================
def deduplicate_shots(candidates: List[Dict], window: int) -> List[Dict]:
    if not candidates: return []
    candidates.sort(key=lambda x: x['frame'])
    kept = [candidates[0]]
    
    for cand in candidates[1:]:
        last = kept[-1]
        if cand['frame'] - last['frame'] >= window:
            kept.append(cand)
        else:
            # Keep the one closer to the hoop center (higher confidence)
            if cand.get('confidence', 0) > last.get('confidence', 0):
                kept[-1] = cand
    return kept


# ============================================================
# MAIN DETECTION PIPELINE
# ============================================================
def detect_made_shots(df_ball: pd.DataFrame, df_hoop: pd.DataFrame, cfg: ShotConfig) -> Tuple[Set[int], Set[int]]:
    df_ball = df_ball.sort_values('frame_index')
    df_hoop = df_hoop.sort_values('frame_index')
    
    candidates = []
    for frame in sorted(df_ball['frame_index'].unique()):
        traj = build_ball_trajectory(df_ball, frame, cfg.made_before_frames, cfg.made_after_frames, df_hoop)
        res = detect_made_shot(traj, cfg)
        if res:
            candidates.append(res)
            
    shots = deduplicate_shots(candidates, cfg.dedup_window)
    frames = {s['frame'] for s in shots}
    boxes = {s['hoop_box_id'] for s in shots}
    
    if cfg.verbose:
        print(f"[MADE] Detected {len(frames)} shots at frames: {sorted(frames)}")
    return frames, boxes, shots


def detect_missed_shots(df_ball: pd.DataFrame, df_hoop: pd.DataFrame, made_frames: Set[int], cfg: ShotConfig) -> Tuple[Set[int], Set[int]]:
    df_ball = df_ball.sort_values('frame_index')
    df_hoop = df_hoop.sort_values('frame_index')
    
    candidates = []
    for frame in sorted(df_ball['frame_index'].unique()):
        traj = build_ball_trajectory(df_ball, frame, cfg.miss_before_frames, cfg.miss_after_frames, df_hoop)
        res = detect_missed_shot(traj, cfg)
        if res:
            # Skip if too close to a made shot
            if any(abs(res['frame'] - m) < cfg.dedup_window for m in made_frames):
                continue
            candidates.append(res)
            
    shots = deduplicate_shots(candidates, cfg.dedup_window)
    frames = {s['frame'] for s in shots}
    boxes = {s['hoop_box_id'] for s in shots}
    
    if cfg.verbose:
        print(f"[MISS] Detected {len(frames)} shots at frames: {sorted(frames)}")
    return frames, boxes, shots


def detect_shot(df_ball: pd.DataFrame, df_hoop: pd.DataFrame, cfg: ShotConfig = ShotConfig()) -> Tuple:
    made_frames, made_boxes, made_shots = detect_made_shots(df_ball, df_hoop, cfg)
    miss_frames, miss_boxes, miss_shots = detect_missed_shots(df_ball, df_hoop, made_frames, cfg)
    return made_frames, made_boxes, miss_frames, miss_boxes, made_shots, miss_shots


# ============================================================
# HIGHLIGHT GENERATOR
# ============================================================
def get_highlight_indices(shot_frames: Set[int], range_before: int = 100, range_after: int = 50) -> Set[int]:
    highlights = set()
    for f in shot_frames:
        highlights.update(range(max(0, f - range_before), f + range_after + 1))
    return highlights


# ============================================================
# ENTRY POINT
# ============================================================
def catch_video_highlight_indices(
    df_obj_log: pd.DataFrame,
    shot_index_range: int = 50,
    highlight_range_before: int = 100,
    highlight_range_after: int = 50,
    cfg: Optional[ShotConfig] = None,
) -> Tuple:
    BASKETBALL_IDX, HOOP_IDX = 1, 2
    df_ball = df_obj_log[df_obj_log['obj_class_index'] == BASKETBALL_IDX].copy()
    df_hoop = df_obj_log[df_obj_log['obj_class_index'] == HOOP_IDX].copy()
    
    t0 = datetime.now()
    cfg = cfg or ShotConfig(verbose=True)
    
    made_f, made_b, miss_f, miss_b, made_shots, miss_shots = detect_shot(df_ball, df_hoop, cfg)
    
    made_highlights = get_highlight_indices(made_f, highlight_range_before, highlight_range_after)
    all_highlights = get_highlight_indices(made_f | miss_f, highlight_range_before, highlight_range_after)
    
    total = len(made_f) + len(miss_f)
    pct = (len(made_f) / total * 100) if total > 0 else 0.0

    # Zone breakdown (SR/MR/LR/3P) - see ShotConfig note re: approximation
    zone_stats: Dict[str, Dict[str, int]] = {}
    for s in made_shots:
        z = s.get('zone', 'UNK')
        zone_stats.setdefault(z, {'made': 0, 'missed': 0})
        zone_stats[z]['made'] += 1
    for s in miss_shots:
        z = s.get('zone', 'UNK')
        zone_stats.setdefault(z, {'made': 0, 'missed': 0})
        zone_stats[z]['missed'] += 1

    raw_analytics = compute_shot_analytics(made_shots, miss_shots)
    analytics = {
        'zone_stats': zone_stats,
        'longest_make_streak': raw_analytics['longest_make_streak'],
        'current_streak': raw_analytics['current_streak'],
        'shot_sequence': raw_analytics['shot_sequence'],
    }
    
    print("\n===================================")
    print("FINAL SHOT STATISTICS")
    print("===================================")
    print(f"Made:     {len(made_f)}")
    print(f"Missed:   {len(miss_f)}")
    print(f"Total:    {total}")
    print(f"Accuracy: {pct:.1f}%")
    print("-----------------------------------")
    print("BY ZONE (approximate)")
    for zone in ('SR', 'MR', 'LR', '3P', 'UNK'):
        if zone in zone_stats:
            zm, zms = zone_stats[zone]['made'], zone_stats[zone]['missed']
            zt = zm + zms
            zp = (zm / zt * 100) if zt else 0.0
            print(f"  {zone:4s} Made: {zm:3d}  Missed: {zms:3d}  Total: {zt:3d}  {zp:.1f}%")
    print("===================================")
    print(f"Detection time: {datetime.now() - t0}\n")
    
    return made_f, made_b, miss_f, miss_b, made_highlights, all_highlights, analytics

def compute_shot_analytics(made_shots: List[Dict], missed_shots: List[Dict]) -> Dict:
    """made_shots/missed_shots: lists of the raw candidate dicts (with ball_x/ball_y)."""
    all_shots = sorted(
        [{**s, 'made': True} for s in made_shots] + [{**s, 'made': False} for s in missed_shots],
        key=lambda s: s['frame']
    )
    # Streaks
    longest_make_streak = cur_streak = 0
    for s in all_shots:
        cur_streak = cur_streak + 1 if s['made'] else 0
        longest_make_streak = max(longest_make_streak, cur_streak)
    current_streak = 0
    for s in reversed(all_shots):
        if s['made']:
            current_streak += 1
        else:
            break

    # Hot-zone: bucket release point relative to hoop into a coarse grid
    zones: Dict[str, Dict[str, int]] = {}
    for s in all_shots:
        bucket = f"{int(s['ball_x'] // 50) * 50}_{int(s['ball_y'] // 50) * 50}"
        zones.setdefault(bucket, {'made': 0, 'missed': 0})
        zones[bucket]['made' if s['made'] else 'missed'] += 1

    return {
        'longest_make_streak': longest_make_streak,
        'current_streak': current_streak,
        'zones': zones,
        'shot_sequence': [{'frame': s['frame'], 'made': s['made']} for s in all_shots]
    }

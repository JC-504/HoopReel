import os
import sys
import traceback
import re
from datetime import datetime, timedelta
import argparse
import subprocess
from ast import literal_eval

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

import numpy as np
import pandas as pd
import tqdm
import cv2

from tool.utils import read_config, save_log, read_log
from tool.utils_basketball import catch_video_highlight_indices

draw_text_color = (0, 0, 255)
thickness = 2
drawColor = (255, 255, 255)
boundColor = (0, 255, 255)

COLOR_MADE = (0, 200, 0)
COLOR_MISSED = (0, 0, 255)
COLOR_TOTAL = (255, 255, 255)
COLOR_PCT = (0, 215, 255)
COLOR_FGPCT = (0, 215, 255)
COLOR_BADGE  = (0, 215, 255)
COLOR_VALUE  = (255, 255, 255)

LOGO_OVERLAY_PATH = 'assets/logo.png'
_logo_overlay_cache = None

def _get_logo_overlay(size=28):
    global _logo_overlay_cache
    if _logo_overlay_cache is None:
        if os.path.exists(LOGO_OVERLAY_PATH):
            img = cv2.imread(LOGO_OVERLAY_PATH, cv2.IMREAD_UNCHANGED)
            if img is not None:
                img = cv2.resize(img, (size, size))
                _logo_overlay_cache = img
            else:
                _logo_overlay_cache = False
        else:
            _logo_overlay_cache = False
    return _logo_overlay_cache if _logo_overlay_cache is not False else None


def color_map(index):
    color = [
        (205, 79, 57), (46, 139, 87), (106, 90, 205), (218, 112, 214),
        (139, 137, 137), (238, 207, 161), (0, 100, 0), (238, 238, 0),
        (139, 0, 0), (139, 0, 139), (124, 252, 0), (100, 149, 237),
        (0, 0, 0), (20, 0, 238), (0, 139, 139)
    ]
    return color[int(index) % 15]

def draw_box(frame_cv2_array, obj_class_index, obj_class, x1, y1, x2, y2):
    select_color = color_map(obj_class_index)
    cv2.rectangle(frame_cv2_array, (x1, y1), (x2, y2), select_color, 5)
    cv2.putText(
        frame_cv2_array, f'{obj_class}', (x1, y1-30), 
        cv2.FONT_HERSHEY_SIMPLEX, 1, select_color, 
        thickness, cv2.LINE_AA)      

def draw_frame_information(video_capture, frame_cv2_array, frame_ch):
    frame_time_ms = video_capture.get(cv2.CAP_PROP_POS_MSEC)
    frame_idx = int(video_capture.get(cv2.CAP_PROP_POS_FRAMES))
    # Fixed timedelta slicing to correctly show HH:MM:SS
    time_str = str(timedelta(seconds=int(frame_time_ms/1000)))[:7]
    
    cv2.putText(
        frame_cv2_array, 
        f'ch:{frame_ch} f_idx:{frame_idx} f_time:{time_str}', 
        (0, 30), 
        cv2.FONT_HERSHEY_SIMPLEX, 1, 
        draw_text_color, 
        thickness, 
        cv2.LINE_AA)

# ============================================================
# STATISTICS HELPERS
# ============================================================

def calculate_shot_stats(made_shots, missed_shots):
    made = len(made_shots) if made_shots else 0
    missed = len(missed_shots) if missed_shots else 0
    total = made + missed
    percentage = (made / total) * 100.0 if total > 0 else 0.0
    return {'made': made, 'missed': missed, 'total': total, 'percentage': percentage}

def save_stats_txt(stats, output_path, team_name=None):
    stats_path = os.path.join(output_path, 'basketball_stats.txt')
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write('🏀HoopReel\n')
        f.write('BASKETBALL SHOOTING STATISTICS\n================================\n')
        f.write(f'Date:        {datetime.now().strftime("%Y-%m-%d %H:%M")}\n')
        if team_name:
            f.write(f'Team/Player: {team_name}\n')
        f.write('================================\n\n')
        f.write(f'Made:       {stats["made"]}\n')
        f.write(f'Missed:     {stats["missed"]}\n')
        f.write(f'Total:      {stats["total"]}\n')
        f.write(f'Percentage:  {stats["percentage"]:.1f}%\n')
    print(f'Statistics TXT saved: {stats_path}')
    return stats_path

LOGO_PATH = 'assets/logo.png'  # put your program logo here (png/jpg)

def save_stats_pdf(stats, output_path, team_name=None):
    pdf_path = os.path.join(output_path, 'basketball_stats.pdf')
    pdf = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4

    if os.path.exists(LOGO_PATH):
        try:
            pdf.drawImage(LOGO_PATH, width - 140, height - 110, width=110, height=110,
                          preserveAspectRatio=True, mask='auto')
        except Exception as e:
            print(f'Could not draw logo: {e}')

    pdf.setFont('Helvetica-Bold', 24)
    pdf.drawString(60, height - 80, 'HOOPREEL')
    pdf.setFont('Helvetica-Bold', 16)
    pdf.drawString(60, height - 105, 'Shooting Statistics Report')

    pdf.setFont('Helvetica', 11)
    pdf.drawString(60, height - 130, f'Date: {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    if team_name:
        pdf.drawString(60, height - 148, f'Team/Player: {team_name}')

    pdf.setFont('Helvetica', 18)
    y = height - 190
    pdf.drawString(80, y, f'Made: {stats["made"]}')
    y -= 40
    pdf.drawString(80, y, f'Missed: {stats["missed"]}')
    y -= 40
    pdf.drawString(80, y, f'Total: {stats["total"]}')
    y -= 40
    pdf.drawString(80, y, f'Percentage: {stats["percentage"]:.1f}%')
    pdf.save()
    print(f'Statistics PDF saved: {pdf_path}')
    return pdf_path

import json  # add to top imports

def save_stats_json(stats, output_path):
    json_path = os.path.join(output_path, 'basketball_stats.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, default=str)
    print(f'Statistics JSON saved: {json_path}')
    return json_path

def save_stats_csv(stats, output_path):
    csv_path = os.path.join(output_path, 'basketball_stats.csv')
    timeline = stats.get('timeline', [])
    pd.DataFrame(timeline).to_csv(csv_path, index=False)
    print(f'Statistics CSV saved: {csv_path}')
    return csv_path

def draw_shot_stats(frame, stats, mode, font_scale=0.7):
    if mode in ('none', 'stats', 'made'):
        return
    if mode == 'made_stats':
        rows = [('MADE', stats['made'], COLOR_MADE)]
    elif mode in ('full_stats', 'all_stats'):
        rows = [
            ('MADE',   stats['made'],                    COLOR_MADE),
            ('MISSED', stats['missed'],                  COLOR_MISSED),
            ('TOTAL',  stats['total'],                    COLOR_TOTAL),
            ('FG%',    f'{stats["percentage"]:.1f}%',     COLOR_FGPCT),
        ]
    else:
        return

    x = 30
    line_height = int(32 * font_scale / 0.8)
    box_w = int(180 * font_scale / 0.8)
    brand_h = int(line_height * 1.0)          # space for the brand row
    box_h = len(rows) * line_height + brand_h + 18
    y0 = frame.shape[0] - box_h - 20

    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 15, y0), (x - 15 + box_w, y0 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Start drawing from the top of the box
    cy = y0 + line_height

    # Branding row FIRST (only once, above MADE)
    cv2.putText(frame, 'HoopReel Stats', (x, cy),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cy += line_height

    # Then the stats rows
    for label, value, color in rows:
        cv2.putText(frame, label, (x, cy), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, color, 2, cv2.LINE_AA)
        value_str = str(value)
        (vw, _), _ = cv2.getTextSize(value_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, 2)
        cv2.putText(frame, value_str, (x - 15 + box_w - 15 - vw, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, COLOR_VALUE, 2, cv2.LINE_AA)
        cy += line_height
    
class VideoEditor(object):
    def __init__(self, video_path, output_path, output_video_name, highlight_flag, 
                 output_mode, process_frame_init, process_frame_final, 
                 obj_log_name, save_step, weight_path, cfg_path, num_classes, 
                 namesfile_path, inference_detector, inference_size, cut_frame,
                 stats_mode, team_name=None, highlight_range_before=100, highlight_range_after=50,
                 stats_font_scale=0.7):
        self.video_path = video_path
        self.output_path = output_path
        self.output_video_name = output_video_name
        self.highlight_flag = highlight_flag
        self.output_mode = output_mode
        self.process_frame_init = process_frame_init
        self.process_frame_final = process_frame_final
        self.obj_log_name = obj_log_name
        self.save_step = save_step
        self.weight_path = weight_path
        self.cfg_path = cfg_path
        self.num_classes = num_classes
        self.namesfile_path = namesfile_path
        self.inference_detector = inference_detector
        self.inference_size = inference_size
        self.cut_frame = cut_frame
        self.stats_mode = stats_mode
        self.team_name = team_name
        self.highlight_range_before = highlight_range_before
        self.highlight_range_after = highlight_range_after
        self.stats_font_scale = stats_font_scale
        self.frame_w = None
        self.frame_h = None
        self.frame_final = None
        self.frame_fps = None
        self.detector = None
        self.obj_log = None
        self.columns_obj_box = (
            'obj_box_id', 'frame_ch', 'frame_time', 'frame_index', 'frame_w', 'frame_h',
            'bound_l', 'bound_r', 'bound_t', 'bound_d', 'box_x1', 'box_y1', 'box_x2', 'box_y2', 
            'score_obj', 'obj_train_dataset', 'obj_class_index', 'obj_class'
        )

    def build_detector(self):
        if self.inference_detector == 'pytorch':
            from pytorch_YOLOv4.demo import Yolov4DarknetEngine        
            self.detector = Yolov4DarknetEngine(
                self.weight_path, self.cfg_path, self.namesfile_path, 
                self.inference_size, self.num_classes)              
        elif self.inference_detector == 'tensorrt':
            from pytorch_YOLOv4.demo_trt import Yolov4TrtEngine
            self.detector = Yolov4TrtEngine(
                self.weight_path, self.namesfile_path, 
                self.inference_size, self.num_classes)

    def box_to_in_bound(self, box, frame_w, frame_h):
        x1, y1, x2, y2 = box
        return (max(0, x1), max(0, y1), min(frame_w, x2), min(frame_h, y2))  

    def _find_resume_checkpoint(self):
        """Scan output_path for '<obj_log_name>_step_<frame>' files, return (frame, log) of the latest."""
        if not os.path.exists(self.output_path):
            return None, None
        pattern = re.compile(re.escape(self.obj_log_name) + r'_step_(\d+)')
        best_frame, best_name = -1, None
        for fname in os.listdir(self.output_path):
            m = pattern.match(fname.rsplit('.', 1)[0]) or pattern.match(fname)
            if m:
                f = int(m.group(1))
                if f > best_frame:
                    best_frame, best_name = f, self.obj_log_name + f'_step_{f}'
        if best_name is None:
            return None, None
        try:
            log = read_log(self.output_path, best_name)
            return best_frame, log
        except Exception as e:
            print(f"Could not load checkpoint {best_name}: {e}")
            return None, None

    def extract_features(self, resume=True):
        resume_frame, resume_log = (self._find_resume_checkpoint() if resume else (None, None))
        video_capture = cv2.VideoCapture(self.video_path)
        start_frame = resume_frame + 1 if resume_frame is not None else self.process_frame_init
        video_capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame) 
        self.frame_w = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_final = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_fps = video_capture.get(cv2.CAP_PROP_FPS)

        print(f"VIDEO: {self.video_path}")
        print(f"VIDEO SIZE: {self.frame_w} x {self.frame_h}")
        print(f"VIDEO FRAMES: {self.frame_final}")
        print(f"VIDEO FPS: {self.frame_fps}")

        if self.frame_w <= 0 or self.frame_h <= 0 or self.frame_final <= 0:
            video_capture.release()
            raise RuntimeError("ERROR: Input video opened but returned invalid dimensions/frame count.")

        frame_init = self.process_frame_init
        frame_final = self.frame_final if self.process_frame_final < 0 else min(self.process_frame_final, self.frame_final)
        frame_length = frame_final - frame_init
        print('-----------------------------------')
        print('      Extracting features start    ')
        print('-----------------------------------')
        print(f'setting frame initial: {frame_init}')
        print(f'setting frame final: {frame_final}')
        print(f'process frame length: {frame_length}')

        obj_log = list(resume_log) if resume_log else []
        u_box_id = (max((row[0] for row in obj_log), default=0) + 1) if obj_log else 1
        frame_ch = 1
        obj_train_dataset = 'basketball dataset'
        pbar = tqdm.tqdm(total=frame_length, mininterval=0.05)

        bound_l, bound_r, bound_t, bound_d = 0, 0, 0, 0

        try:
            while True:
                ret, frame_cv2_array = video_capture.read()
                if not ret:
                    break
                pbar.update(1)
                
                # OpenCV returns 1-based frame index after read()
                frame_index_1based = int(video_capture.get(cv2.CAP_PROP_POS_FRAMES))
                frame_index = frame_index_1based - 1  # Convert to 0-based
                frame_time = video_capture.get(cv2.CAP_PROP_POS_MSEC)

                if frame_index >= frame_final:
                    break

                obj_box_list = self.detector.detect_image(frame_cv2_array)
                for box in obj_box_list:
                    x1, y1, x2, y2, score_obj, obj_class_index = box
                    x1, y1, x2, y2 = self.box_to_in_bound((x1, y1, x2, y2), self.frame_w, self.frame_h)
                    obj_class = self.detector.class_names[obj_class_index]
                    obj_log.append((
                        u_box_id, frame_ch, frame_time, frame_index,
                        self.frame_w, self.frame_h, bound_l, bound_r, bound_t, bound_d,
                        x1, y1, x2, y2, score_obj, obj_train_dataset, obj_class_index, obj_class
                    ))
                    u_box_id += 1

                if frame_index % self.save_step == 0:
                    save_log(obj_log, self.output_path, self.obj_log_name + f'_step_{frame_index}')
                    
            self.obj_log = obj_log
        except Exception as e:
            print(f"EXTRACTION ERROR: {e}")
            traceback.print_exc()
        finally:
            pbar.close()
            video_capture.release()

    def save_log(self):
        if not os.path.exists(self.output_path):
            os.makedirs(self.output_path) 
        save_log(self.obj_log, self.output_path, self.obj_log_name)

    def read_log(self):
        self.obj_log = read_log(self.output_path, self.obj_log_name)

    def draw_result(self):
        video_capture = cv2.VideoCapture(self.video_path)
        if not video_capture.isOpened():
            raise RuntimeError(f"ERROR: OpenCV could not open input video: {self.video_path}")

        video_capture.set(cv2.CAP_PROP_POS_FRAMES, self.process_frame_init)
        self.frame_w = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_final = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_fps = video_capture.get(cv2.CAP_PROP_FPS)

        frame_init = self.process_frame_init
        frame_final = self.frame_final if self.process_frame_final < 0 else min(self.process_frame_final, self.frame_final)
        frame_length = frame_final - frame_init

        print('-----------------------------------')
        print('      Video processing start       ')
        print('-----------------------------------')
        print(f'setting frame initial: {frame_init}')
        print(f'setting frame final: {frame_final}')
        print(f'process frame length: {frame_length}')

        df_obj_log = pd.DataFrame(self.obj_log, columns=self.columns_obj_box)
        
        made_shots, made_boxes, missed_shots, missed_boxes, made_highlights, all_highlights, analytics = catch_video_highlight_indices(
            df_obj_log, self.cut_frame,
            highlight_range_before=self.highlight_range_before,
            highlight_range_after=self.highlight_range_after,
        )
        self.analytics = analytics  # stash for stats export

        made_highlights = made_highlights or []
        all_highlights = all_highlights or []

        # Determine highlight frames based on stats_mode
        if self.stats_mode == 'all_stats':
            highlight_indexs = set(all_highlights)
        else:
            highlight_indexs = set(made_highlights)
            
        # Filter to valid 0-based frame range
        highlight_indexs = {idx for idx in highlight_indexs if frame_init <= idx < frame_final}
        print(f"Selected highlight frames: {len(highlight_indexs)}")

        stats = calculate_shot_stats(made_shots, missed_shots)
        stats['timeline'] = [
            {'frame': f, 'time': str(timedelta(seconds=int(f / self.frame_fps))) if self.frame_fps else None, 'made': True}
            for f in sorted(made_shots)
        ] + [
            {'frame': f, 'time': str(timedelta(seconds=int(f / self.frame_fps))) if self.frame_fps else None, 'made': False}
            for f in sorted(missed_shots)
        ]
        stats['zone_stats'] = analytics.get('zone_stats', {})
        stats['longest_make_streak'] = analytics.get('longest_make_streak')
        stats['current_streak'] = analytics.get('current_streak')

        made_frames_sorted = sorted(made_shots)
        missed_frames_sorted = sorted(missed_shots)

        # Always save stats files
        save_stats_txt(stats, self.output_path, self.team_name)
        save_stats_pdf(stats, self.output_path, self.team_name)

        # Stats-only mode: skip video generation
        if self.stats_mode == 'stats':
            print('Stats-only mode selected.')
            video_capture.release()
            return

        # Prepare output writer with SOURCE FPS to preserve timing
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_video_path = os.path.join(self.output_path, self.output_video_name)
        out_fps = self.frame_fps if self.frame_fps and self.frame_fps > 0 else 30.0
        label_video_writer = cv2.VideoWriter(out_video_path, fourcc, out_fps, (self.frame_w, self.frame_h))

        # Determine which frames to actually write
        if self.highlight_flag:
            write_frame_indexes = sorted(highlight_indexs)
        else:
            write_frame_indexes = list(range(frame_init, frame_final))

        audio_frame_indexes = list(write_frame_indexes)
        frame_ch = 1
        pbar = tqdm.tqdm(total=frame_length, mininterval=0.001)

        try:
            while True:
                ret, frame_cv2_array = video_capture.read()
                if not ret or frame_cv2_array is None:
                    break
                pbar.update(1)

                # OpenCV returns 1-based index. Convert to 0-based for consistency.
                curr_frame = int(video_capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                
                if curr_frame >= frame_final:
                    break
                if curr_frame < frame_init:
                    continue
                if curr_frame not in write_frame_indexes:
                    continue

                frame_rows = df_obj_log[df_obj_log['frame_index'] == curr_frame]
                for _, row_item in frame_rows.iterrows():
                    x1, y1, x2, y2 = row_item['box_x1'], row_item['box_y1'], row_item['box_x2'], row_item['box_y2']
                    obj_class_index = row_item['obj_class_index']
                    obj_class = row_item['obj_class']

                    if self.output_mode == 'full':
                        draw_box(frame_cv2_array, obj_class_index, obj_class, x1, y1, x2, y2)
                    elif self.output_mode == 'basketball' and obj_class_index != 0:
                        draw_box(frame_cv2_array, obj_class_index, obj_class, x1, y1, x2, y2)
                    elif self.output_mode == 'shot':
                        # Fixed: removed undefined 'shot_boxes' variable
                        draw_box(frame_cv2_array, obj_class_index, 'shot', x1, y1, x2, y2)

                if self.output_mode != 'clean':
                    draw_frame_information(video_capture, frame_cv2_array, frame_ch)

                if self.stats_mode in ('made_stats', 'full_stats', 'all_stats'):
                    made_so_far = [f for f in made_frames_sorted if f <= curr_frame]
                    missed_so_far = [f for f in missed_frames_sorted if f <= curr_frame]
                    live_stats = calculate_shot_stats(made_so_far, missed_so_far)
                    draw_shot_stats(frame_cv2_array, live_stats, self.stats_mode, font_scale=self.stats_font_scale)

                if not label_video_writer.isOpened():
                    raise RuntimeError(f"ERROR: OpenCV could not open output video writer: {out_video_path}")
                
                label_video_writer.write(frame_cv2_array)

        except Exception as e:
            print(f"PROCESSING ERROR: {e}")
            traceback.print_exc()
        finally:
            pbar.close()
            video_capture.release()
            label_video_writer.release()

        # ============================================================
        # AUDIO RESTORATION
        # ============================================================
        if audio_frame_indexes and self.frame_fps and self.frame_fps > 0:
            audio_mux_path = out_video_path + '.audio_tmp.mp4'
            filter_parts = []
            audio_inputs = []

            # Group consecutive frames into segments for efficient FFmpeg processing
            audio_segments = []
            if audio_frame_indexes:
                seg_start = audio_frame_indexes[0]
                seg_end = audio_frame_indexes[0]
                for idx in audio_frame_indexes[1:]:
                    if idx == seg_end + 1:
                        seg_end = idx
                    else:
                        audio_segments.append((seg_start, seg_end))
                        seg_start = idx
                        seg_end = idx
                audio_segments.append((seg_start, seg_end))

            for i, (s, e) in enumerate(audio_segments):
                start_t = s / self.frame_fps
                end_t = (e + 1) / self.frame_fps
                filter_parts.append(
                    f'[1:a:0]atrim=start={start_t:.9f}:end={end_t:.9f},asetpts=PTS-STARTPTS[a{i}]'
                )
                audio_inputs.append(f'[a{i}]')

            filter_parts.append(f"{''.join(audio_inputs)}concat=n={len(audio_inputs)}:v=0:a=1[outa]")
            filter_complex = ';'.join(filter_parts)

            ffmpeg_cmd = [
                'ffmpeg', '-y',
                '-i', out_video_path,
                '-i', self.video_path,
                '-filter_complex', filter_complex,
                '-map', '0:v:0',
                '-map', '[outa]',
                '-c:v', 'copy',
                '-c:a', 'aac',
                '-b:a', '192k',
                '-shortest',
                audio_mux_path
            ]

            try:
                print('-----------------------------------')
                print('      Restoring original audio    ')
                print('-----------------------------------')
                subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                os.replace(audio_mux_path, out_video_path)
                print('Original audio restored successfully')
            except (subprocess.CalledProcessError, OSError) as e:
                print('Warning: could not restore original audio. Keeping video-only output.')
                if isinstance(e, subprocess.CalledProcessError):
                    print(e.stderr)
                else:
                    print(e)
                if os.path.exists(audio_mux_path):
                    os.remove(audio_mux_path)

    def __str__(self):
        return ''.join(f'{k}: {v}\n' for k, v in self.__dict__.items())

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='AI_basketball_video_editor', description='AI tool for basketball video editor', 
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--video_path', type=str, required=True, help='input video path')
    parser.add_argument('--output_path', type=str, required=True, help='output folder path')
    parser.add_argument('--output_video_name', type=str, required=True, help='output video name')
    parser.add_argument('--highlight_flag', type=int, required=False, default=1, help='1: auto-generated highlight, 0: full video')
    parser.add_argument('--output_mode', type=str, required=False, default='shot', help='full, basketball, shot, standard, clean')
    parser.add_argument('--process_frame_init', type=int, required=False, default=0, help='start processing frame')
    parser.add_argument('--process_frame_final', type=int, required=False, default=-1, help='end processing frame')
    parser.add_argument('--obj_log_name', type=str, required=False, default='obj_log_name.data', help='save frame information')
    parser.add_argument('--save_step', type=int, required=False, default=2000, help='save obj log step')
    parser.add_argument('--weight_path', type=str, required=False, default='pytorch_YOLOv4/weights/yolov4-basketball.weights', help='Yolov4 weight path')
    parser.add_argument('--cfg_path', type=str, required=False, default='pytorch_YOLOv4/cfg/yolov4-basketball.cfg', help='Yolov4 cfg path')
    parser.add_argument('--num_classes', type=int, required=False, default=3, help='num classes')
    parser.add_argument('--namesfile_path', type=str, required=False, default='pytorch_YOLOv4/data/basketball_obj.names', help='Yolov4 class names path')
    parser.add_argument('--inference_detector', type=str, required=False, default='pytorch', help='pytorch or tensorrt')
    parser.add_argument('--inference_size', type=str, required=False, default='(1184, 1184)', help='Image input size')
    parser.add_argument('--read_flag', type=int, required=False, default=0, help='read log mode flag')
    parser.add_argument('--cut_frame', type=int, required=False, default=50, help='cut frame range around shot frame index')
    parser.add_argument('--stats_mode', type=str, required=False, default='made', choices=['stats', 'made', 'made_stats', 'full_stats', 'all_stats'], help='Output mode')
    parser.add_argument('--team_name', type=str, required=False, default=None, help='Team or player name shown on stats files')
    parser.add_argument('--shot_config_path', type=str, required=False, default=None, help='YAML file overriding ShotConfig thresholds')
    parser.add_argument('--highlight_range_before', type=int, required=False, default=100, help='frames to include before each detected shot in highlight clips')
    parser.add_argument('--highlight_range_after', type=int, required=False, default=50, help='frames to include after each detected shot in highlight clips')
    parser.add_argument('--stats_font_scale', type=float, required=False, default=0.8, help='font scale for the on-video stats overlay (0.8 = default size)')
    args = parser.parse_args()
    if args.inference_detector == 'pytorch':
        args.weight_path = 'pytorch_YOLOv4/weights/yolov4-basketball.weights'
    elif args.inference_detector == 'tensorrt':
        args.weight_path = 'pytorch_YOLOv4/weights/yolov4-basketball.trt'
        
    videoeditor = VideoEditor(
        video_path=args.video_path, output_path=args.output_path, output_video_name=args.output_video_name,
        highlight_flag=args.highlight_flag, output_mode=args.output_mode, process_frame_init=args.process_frame_init, 
        process_frame_final=args.process_frame_final, obj_log_name=args.obj_log_name, save_step=args.save_step, 
        weight_path=args.weight_path, cfg_path=args.cfg_path, num_classes=args.num_classes, 
        namesfile_path=args.namesfile_path, inference_detector=args.inference_detector, 
        inference_size=literal_eval(args.inference_size), cut_frame=args.cut_frame, stats_mode=args.stats_mode,
        highlight_range_before=args.highlight_range_before, highlight_range_after=args.highlight_range_after,
        stats_font_scale=args.stats_font_scale)
        
    if args.read_flag:
        videoeditor.read_log()
        videoeditor.draw_result()
    else:
        videoeditor.build_detector()
        videoeditor.extract_features()
        videoeditor.save_log()
        videoeditor.draw_result()

    def draw_hoopreel_badge(frame):
        h, w = frame.shape[:2]
        cx, cy, r = w - 90, 40, 12
        cv2.circle(frame, (cx, cy), r, COLOR_BADGE, 3)
        pts = np.array([[cx - 4, cy - 6], [cx - 4, cy + 6], [cx + 6, cy]], np.int32)
        cv2.fillPoly(frame, [pts], COLOR_BADGE)
        cv2.putText(frame, 'HoopReel Stats', (cx + 20, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

"""
Streamlit UI for the AI Basketball Video Editor.

Run with:
    streamlit run app.py

Assumes this file sits next to (or can import) `tool/video_editor.py`
and `tool/utils_basketball.py`, matching the original CLI's imports:
    from tool.utils import read_config, save_log, read_log
    from tool.utils_basketball import catch_video_highlight_indices

If your package layout differs, adjust the import below.
"""

import os
import tempfile
import traceback
from ast import literal_eval

import streamlit as st

from video_editor import VideoEditor  # adjust if your package path differs

# st.set_page_config(page_title="Basketball Video Editor", layout="centered")
# st.title("🏀 AI Basketball Video Editor")

st.set_page_config(page_title="HoopReel", layout="centered")

HOOPREEL_LOGO_SVG = """<svg width="90" height="90" viewBox="20 40 240 240" xmlns="http://www.w3.org/2000/svg">
<circle cx="140" cy="160" r="100" fill="#D85A30" opacity="0.08"/>
<circle cx="140" cy="160" r="100" fill="none" stroke="#D85A30" stroke-width="4"/>
<ellipse cx="140" cy="120" rx="62" ry="14" fill="none" stroke="#993C1D" stroke-width="5"/>
<path d="M84 122 L100 210 L120 122" fill="none" stroke="#993C1D" stroke-width="2" opacity="0.6"/>
<path d="M110 121 L122 214 L134 121" fill="none" stroke="#993C1D" stroke-width="2" opacity="0.6"/>
<path d="M196 122 L180 210 L160 122" fill="none" stroke="#993C1D" stroke-width="2" opacity="0.6"/>
<path d="M170 121 L158 214 L146 121" fill="none" stroke="#993C1D" stroke-width="2" opacity="0.6"/>
<path d="M126 148 L126 196 L164 172 Z" fill="#26215C"/>
</svg>"""

st.markdown(
f"""<div style="display:flex; align-items:center; gap:12px; margin-bottom:0.5rem;">
{HOOPREEL_LOGO_SVG}
<div>
<div style="font-size:28px; font-weight:600; line-height:1.1;">🏀 HoopReel</div>
<div style="font-size:16px; color:gray; line-height:1.2;">AI basketball video editor</div>
</div>
</div>""",
    unsafe_allow_html=True,
)
st.divider()

# ------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------
st.subheader("Input video")
input_method = st.radio(
    "Video source",
    ["Local file path (recommended — no size limit)", "Upload (limited to 200MB)"],
    index=0,
)

uploaded_video = None
local_video_path = None

if input_method.startswith("Local"):
    local_video_path = st.text_input(
        "Full path to video file on this machine",
        placeholder="/home/jc/AI_basketball_games_video_editor/dataset/Practice_07_08_2026.mp4",
    )
    if local_video_path and not os.path.exists(local_video_path):
        st.warning("File not found at that path yet.")
else:
    uploaded_video = st.file_uploader("Input video", type=["mp4", "avi", "mov", "mkv"])
    st.caption("Streamlit's uploader caps at 200MB. For multi-GB game footage, use the local file path option instead.")

video_ready = bool(local_video_path and os.path.exists(local_video_path)) or uploaded_video is not None

col1, col2 = st.columns(2)
with col1:
    highlight_flag = st.checkbox("Auto-generate highlights only", value=True)
    stats_mode = st.selectbox(
        "Stats mode",
        ["made", "stats", "made_stats", "full_stats", "all_stats"],
        index=3,
        help=(
            "made: video with made-shot highlights, no overlay.\n"
            "stats: no video, just saves stats .txt/.pdf files.\n"
            "made_stats: highlights + overlay shows MADE count only.\n"
            "full_stats: highlights + overlay shows MADE/MISSED/TOTAL/FG%.\n"
            "all_stats: same overlay as full_stats, but highlight clips "
            "include missed shots too, not just made ones."
        ),
    )


# Always process the full video, start to finish
process_frame_init = 0
process_frame_final = -1

# Draw mode is always "clean" — no boxes/labels drawn, just the shot highlights + stats overlay.
output_mode = "clean"

with st.expander("Highlight clip range"):
    st.caption("How many frames of buffer to include before/after each detected shot in the highlight clips.")
    hcol1, hcol2 = st.columns(2)
    with hcol1:
        highlight_range_before = st.number_input("Frames before shot", min_value=0, value=100)
    with hcol2:
        highlight_range_after = st.number_input("Frames after shot", min_value=0, value=50)

stats_font_scale = st.slider(
    "Stats overlay font size", min_value=0.4, max_value=2.0, value=0.7, step=0.1,
    help="Controls the size of the MADE/MISSED/TOTAL/FG% text box burned into the video."
)

with st.expander("Advanced / model settings"):
    inference_detector = st.selectbox("Detector backend", ["pytorch", "tensorrt"])
    weight_path = st.text_input(
        "Weights path",
        value="pytorch_YOLOv4/weights/yolov4-basketball.weights"
        if inference_detector == "pytorch"
        else "pytorch_YOLOv4/weights/yolov4-basketball.trt",
    )
    cfg_path = st.text_input("Cfg path", value="pytorch_YOLOv4/cfg/yolov4-basketball.cfg")
    namesfile_path = st.text_input(
        "Names file path", value="pytorch_YOLOv4/data/basketball_obj.names"
    )
    num_classes = st.number_input("Num classes", min_value=1, value=3)
    inference_size = st.text_input("Inference size", value="(1184, 1184)")
    save_step = st.number_input("Save log every N frames", min_value=1, value=2000)

output_dir = st.text_input("Output folder", value="result")
output_video_name = st.text_input("Output video filename", value="highlights.mp4")
team_name = st.text_input("Team / Player name (optional)", value="")

run_button = st.button("Run", type="primary", disabled=not video_ready)

# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
if run_button and video_ready:
    os.makedirs(output_dir, exist_ok=True)

    cleanup_temp_file = False
    if local_video_path:
        input_video_path = local_video_path
    else:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=os.path.splitext(uploaded_video.name)[1]
        ) as tmp_video:
            tmp_video.write(uploaded_video.read())
            input_video_path = tmp_video.name
        cleanup_temp_file = True

    status = st.empty()
    progress = st.progress(0, text="Starting…")

    try:
        editor = VideoEditor(
            video_path=input_video_path,
            output_path=output_dir,
            output_video_name=output_video_name,
            highlight_flag=int(highlight_flag),
            output_mode=output_mode,
            process_frame_init=int(process_frame_init),
            process_frame_final=int(process_frame_final),
            obj_log_name="obj_log_name.data",
            save_step=int(save_step),
            weight_path=weight_path,
            cfg_path=cfg_path,
            num_classes=int(num_classes),
            namesfile_path=namesfile_path,
            inference_detector=inference_detector,
            inference_size=literal_eval(inference_size),
            cut_frame=50,  # unused by the detection pipeline; kept only because the constructor requires it
            stats_mode=stats_mode,
            highlight_range_before=int(highlight_range_before),
            highlight_range_after=int(highlight_range_after),
            stats_font_scale=float(stats_font_scale),
            team_name=team_name or None,
        )

        status.info("Building detector…")
        editor.build_detector()
        progress.progress(20, text="Detector loaded")

        status.info("Extracting features (running detection on every frame)…")
        editor.extract_features()
        progress.progress(60, text="Feature extraction done")

        editor.save_log()
        progress.progress(70, text="Log saved")

        status.info("Rendering output video…")
        editor.draw_result()
        progress.progress(100, text="Done")

        status.success("Finished!")

        if stats_mode == "stats":
            stats_txt = os.path.join(output_dir, "basketball_stats.txt")
            stats_pdf = os.path.join(output_dir, "basketball_stats.pdf")
            if os.path.exists(stats_txt):
                st.download_button(
                    "Download stats (.txt)", open(stats_txt, "rb"), "basketball_stats.txt"
                )
            if os.path.exists(stats_pdf):
                st.download_button(
                    "Download stats (.pdf)", open(stats_pdf, "rb"), "basketball_stats.pdf"
                )
        else:
            out_path = os.path.join(output_dir, output_video_name)
            if os.path.exists(out_path):
                st.video(out_path)
                st.download_button(
                    "Download result video", open(out_path, "rb"), output_video_name
                )
            else:
                st.warning("No output video was produced — check logs/output mode.")

    except Exception:
        status.error("Something went wrong. See details below.")
        st.code(traceback.format_exc())
    finally:
        if cleanup_temp_file and os.path.exists(input_video_path):
            os.remove(input_video_path)
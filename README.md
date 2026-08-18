# 🏀 HoopReel

AI-powered basketball video editor. Point it at game footage and it detects
made/missed shots, cuts automatic highlight reels, and generates shooting
stats (TXT / PDF), using a custom YOLOv4 detection pipeline.

<!-- Add a real screenshot or short GIF of the Streamlit UI here before publishing -->
![HoopReel UI](images/game.png)
![HoopReel UI](images/stats_sheet.png)
![HoopReel UI](images/practice.png)
![HoopReel UI](images/ui.png)

## Features

- Automatic made/missed shot detection from raw game video
- Auto-generated highlight clips, with original audio restored
- Live on-video stats overlay (MADE / MISSED / TOTAL / FG%)
- Shot zone breakdown (Short / Mid / Long range / 3P) — approximate, see note below
- Exportable stats: `.txt`, `.pdf`
- Resume-from-checkpoint if a long processing run is interrupted
- Usable through a point-and-click web UI **or** the command line

## ⚠️ Before you run this

This is a **Streamlit app**, not a standalone program. Running it means:
installing Python + the dependencies below, then starting a local web server
from a terminal, which opens in your browser. It is not a double-click `.exe`.
If that's not for you, keep an eye on the Releases page for a packaged
version, or reach out about manual processing (see below).

**Hardware:** an NVIDIA GPU is strongly recommended. CPU-only machines
(including current Apple Silicon Macs — there's no GPU-acceleration code path
for them yet) will work but process video far slower than real time.

## Installation

```bash
git clone https://github.com/<your-username>/HoopReel.git
cd HoopReel

conda create -n basketball_env python=3.10
conda activate basketball_env
pip install -r requirements.txt
```

### Get the model weights

The trained YOLOv4 weight file is too large for the repo itself. Download it
from the **[Releases](../../releases)** page and place it at:

```
pytorch_YOLOv4/weights/yolov4-basketball.weights
```

## Usage

### Option A — Web UI (recommended)

```bash
streamlit run app.py
```

This opens a browser tab (usually `http://localhost:8501`). Pick your video,
choose your output/stats options, and click **Run**.

### Option B — Command line

```bash
python video_editor.py \
  --video_path game1.mp4 \
  --output_path ./output \
  --output_video_name result.mp4 \
  --stats_mode full_stats
```

Run `python video_editor.py --help` for the full list of flags.

Full recording guidelines (camera placement, lighting, video settings) and a
complete UI/CLI walkthrough are in [`docs/HoopReel_User_Guide.docx`](docs/HoopReel_User_Guide.docx).

## Known limitations

- Shot zone classification is a **pixel-offset approximation**, not
  court-calibrated — treat zone labels as indicative, not exact.
- No GPU acceleration path on Apple Silicon yet (CPU-only for now).
- Detection accuracy depends heavily on camera placement and video quality —
  see the user guide.

## Support / manual processing

Don't want to run this yourself? Send raw footage over and it can be
processed manually — see [`docs/HoopReel_User_Guide.docx`](docs/HoopReel_User_Guide.docx)
for submission details.

## Acknowledgments & licensing

HoopReel builds on top of open-source work from others, used under the
Apache License, Version 2.0:

- **[pytorch-YOLOv4](https://github.com/Tianxiaomo/pytorch-YOLOv4)** by Tianxiaomo — the YOLOv4 detection engine this project is built around.
- **AI_basketball_games_video_editor** (<add original repo URL once confirmed>) — the base project HoopReel was developed from.

HoopReel's own code is released under the [MIT License](LICENSE). The
upstream components above remain under the [Apache License 2.0](LICENSE-APACHE);
see [`NOTICE`](NOTICE) for the full required attribution.

## Support this project

HoopReel is free and open source. If it's useful to you, consider supporting
development:

- ☕ [Buy Me a Coffee](https://www.buymeacoffee.com/<your-username>)
- 💜 [GitHub Sponsors](https://github.com/sponsors/<your-username>)

## License

[MIT](LICENSE) — free to use, modify, and distribute.

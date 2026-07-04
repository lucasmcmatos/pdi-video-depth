import os
import sys
import json
import cv2
import torch
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from video_depth_anything.video_depth import VideoDepthAnything

JSON_FILE  = "benchmark/dataset_extract/tum_video.json"
OUTPUT_DIR = "benchmark/outputs_tum"
ENCODER    = "vits"
INPUT_SIZE = 518
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
# fp16 é mais rápido e usa menos VRAM na GPU; fp32 evita erros de precisão em CPU
USE_FP32   = not torch.cuda.is_available()

model_configs = {
    'vits': {'encoder': 'vits', 'features': 64,  'out_channels': [48, 96, 192, 384]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}

def load_model(encoder="vits"):
    model = VideoDepthAnything(**model_configs[encoder])
    model.load_state_dict(torch.load(f"checkpoints/video_depth_anything_{encoder}.pth", map_location='cpu'))
    model = model.to(DEVICE).eval()
    print(f"✅ Modelo {encoder} carregado em {DEVICE} (fp32={USE_FP32}).")
    return model

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(JSON_FILE, 'r') as f:
        data = json.load(f)

    scenes = {}
    for entry in data:
        scenes.setdefault(entry['scene'], []).append(entry)

    model = load_model(ENCODER)

    for scene_name, entries in scenes.items():
        print(f"\n🎬 Processando: {scene_name} ({len(entries)} frames)")
        scene_out = os.path.join(OUTPUT_DIR, scene_name)
        os.makedirs(scene_out, exist_ok=True)

        frames = []
        valid_entries = []
        for e in entries:
            img = cv2.imread(e['rgb'])
            if img is not None:
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                valid_entries.append(e)

        if not frames:
            continue

        frames_np = np.stack(frames)  # [T, H, W, 3]

        with torch.no_grad():
            depths, _ = model.infer_video_depth(
                frames_np, target_fps=10, input_size=INPUT_SIZE, device=DEVICE, fp32=USE_FP32
            )

        for e, depth in tqdm(zip(valid_entries, depths), total=len(valid_entries)):
            frame_name = os.path.splitext(os.path.basename(e['rgb']))[0]
            out_path   = os.path.join(scene_out, f"{frame_name}.npy")
            np.save(out_path, depth)

        print(f"   ✅ Salvo em {scene_out}")

    print(f"\n🎉 Inferência completa! Resultados em: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()

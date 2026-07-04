import os
import json
import numpy as np
from natsort import natsorted

TUM_SEQUENCES = [
    "rgbd_dataset_freiburg1_desk",
    "rgbd_dataset_freiburg2_desk",
    "rgbd_dataset_freiburg3_long_office_household",
]

DATASET_ROOT = "benchmark/dataset_extract/dataset/tum"
OUTPUT_JSON  = "benchmark/dataset_extract/tum_video.json"
MAX_FRAMES   = 110

def associate(rgb_list, depth_list, max_diff=0.02):
    pairs = []
    depth_times = [float(d[0]) for d in depth_list]
    for rgb_ts, rgb_file in rgb_list:
        rgb_t = float(rgb_ts)
        diffs = [abs(rgb_t - dt) for dt in depth_times]
        best  = int(np.argmin(diffs))
        if diffs[best] < max_diff:
            pairs.append((rgb_file, depth_list[best][1]))
    return pairs

def read_txt(filepath):
    entries = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue
            parts = line.split()
            entries.append((parts[0], parts[1]))
    return entries

def extract_sequence(seq_name):
    seq_path  = os.path.join(DATASET_ROOT, seq_name)
    rgb_txt   = os.path.join(seq_path, "rgb.txt")
    depth_txt = os.path.join(seq_path, "depth.txt")

    if not os.path.exists(rgb_txt) or not os.path.exists(depth_txt):
        print(f"[AVISO] Arquivos txt não encontrados em {seq_path}")
        return []

    rgb_list   = read_txt(rgb_txt)
    depth_list = read_txt(depth_txt)
    pairs      = associate(rgb_list, depth_list)
    pairs      = pairs[:MAX_FRAMES]

    entries = []
    for rgb_file, depth_file in pairs:
        rgb_path   = os.path.join(seq_path, rgb_file)
        depth_path = os.path.join(seq_path, depth_file)
        if os.path.exists(rgb_path) and os.path.exists(depth_path):
            entries.append({
                "scene"      : seq_name,
                "rgb"        : rgb_path,
                "depth"      : depth_path,
                "depth_scale": 5000.0
            })

    print(f"[{seq_name}] {len(entries)} pares RGB-Depth extraídos")
    return entries

def main():
    all_entries = []
    for seq in TUM_SEQUENCES:
        entries = extract_sequence(seq)
        all_entries.extend(entries)

    with open(OUTPUT_JSON, 'w') as f:
        json.dump(all_entries, f, indent=2)

    print(f"\n✅ JSON gerado: {OUTPUT_JSON}")
    print(f"   Total de frames: {len(all_entries)}")

if __name__ == "__main__":
    main()

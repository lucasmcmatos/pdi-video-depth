import os
import json
import cv2
import numpy as np
from tqdm import tqdm

JSON_FILE  = "benchmark/dataset_extract/tum_video.json"
OUTPUT_DIR = "benchmark/outputs_tum"

def compute_metrics(pred, gt, mask):
    pred = pred[mask]
    gt   = gt[mask]
    if len(gt) == 0:
        return None
    scale = np.median(gt) / (np.median(pred) + 1e-8)
    pred  = pred * scale
    thresh = np.maximum(gt / (pred + 1e-8), pred / (gt + 1e-8))
    return {
        "AbsRel": np.mean(np.abs(gt - pred) / (gt + 1e-8)),
        "SqRel" : np.mean(((gt - pred)**2) / (gt + 1e-8)),
        "RMSE"  : np.sqrt(np.mean((gt - pred)**2)),
        "delta1": (thresh < 1.25).mean(),
        "delta2": (thresh < 1.25**2).mean(),
        "delta3": (thresh < 1.25**3).mean(),
    }

def compute_tae(depth_sequence):
    taes = []
    for i in range(1, len(depth_sequence)):
        d1 = depth_sequence[i-1].flatten()
        d2 = depth_sequence[i].flatten()
        taes.append(np.abs(d1/(np.median(d1)+1e-8) - d2/(np.median(d2)+1e-8)).mean())
    return np.mean(taes) if taes else 0.0

def main():
    with open(JSON_FILE, 'r') as f:
        data = json.load(f)

    scenes = {}
    for entry in data:
        scenes.setdefault(entry['scene'], []).append(entry)

    all_metrics = []
    all_taes    = []

    for scene_name, entries in scenes.items():
        print(f"\n📊 Avaliando: {scene_name}")
        scene_out   = os.path.join(OUTPUT_DIR, scene_name)
        depth_scale = entries[0].get('depth_scale', 5000.0)
        scene_preds   = []
        scene_metrics = []

        for e in tqdm(entries):
            frame_name = os.path.splitext(os.path.basename(e['rgb']))[0]
            pred_path  = os.path.join(scene_out, f"{frame_name}.npy")
            if not os.path.exists(pred_path):
                continue
            pred   = np.load(pred_path).astype(np.float32)
            gt_raw = cv2.imread(e['depth'], cv2.IMREAD_UNCHANGED)
            if gt_raw is None:
                continue
            gt   = gt_raw.astype(np.float32) / depth_scale
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))
            mask = (gt > 0.1) & (gt < 10.0)
            m    = compute_metrics(pred, gt, mask)
            if m:
                scene_metrics.append(m)
            scene_preds.append(pred)

        if scene_metrics:
            avg = {k: np.mean([m[k] for m in scene_metrics]) for k in scene_metrics[0]}
            all_metrics.append(avg)
            print(f"   AbsRel: {avg['AbsRel']:.4f} | δ1: {avg['delta1']:.4f} | RMSE: {avg['RMSE']:.4f}")

        if scene_preds:
            tae = compute_tae(scene_preds)
            all_taes.append(tae)
            print(f"   TAE:    {tae:.4f}")

    print("\n" + "="*50)
    print("📋 RESULTADOS FINAIS — TUM RGB-D")
    print("="*50)
    if all_metrics:
        final = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0]}
        print(f"  AbsRel : {final['AbsRel']:.4f}")
        print(f"  SqRel  : {final['SqRel']:.4f}")
        print(f"  RMSE   : {final['RMSE']:.4f}")
        print(f"  δ1     : {final['delta1']:.4f}")
        print(f"  δ2     : {final['delta2']:.4f}")
        print(f"  δ3     : {final['delta3']:.4f}")
    if all_taes:
        print(f"  TAE    : {np.mean(all_taes):.4f}")
    print("="*50)

if __name__ == "__main__":
    main()

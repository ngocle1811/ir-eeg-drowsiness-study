"""Reproduce a technical camera smoke check using frozen eye models."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import face_eye_recovery_20261115 as pipeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/project_status_20261115_run01'
CAMERA = ROOT / 'outputs/camera_screencast_20261115_review01'
RECOVERY = ROOT / 'outputs/face_eye_recovery_20261115_run01'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'camera').mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    sources = [CAMERA / f'preview_{i:06d}.png' for i in [33, 91, 145, 190]]
    arms = ['matched_baseline', 'hard_50pct']
    model_paths = {arm: [RECOVERY / f'models/original_fold0_evaluation_{arm}_seed{s}.pt'
                        for s in [11, 29, 47]] for arm in arms}
    protected = sources + [pipeline.LOCALIZER / 'eye_crop_ensemble.onnx', pipeline.geometry.legacy.DETECTOR]
    protected += [p for paths in model_paths.values() for p in paths]
    before = {str(p): pipeline.sha(p) for p in protected}
    contract = dict(purpose='Technical smoke check of existing four screen-recording previews; no state/corner ground truth.',
                    source_type='screen_recording_preview', detector_threshold=.85,
                    reader_split='original_fold0', reader_stage='evaluation', arms=arms,
                    reader_seeds=[11, 29, 47], model_selection='Fixed before smoke check; no selection on camera output.',
                    labeled_frames=0, human_confirmation=False, temporal_evaluation=False,
                    protected=before)
    (OUT / 'camera_contract.json').write_text(json.dumps(contract, ensure_ascii=False, indent=2), 'utf-8')
    models = {}
    for arm, paths in model_paths.items():
        models[arm] = []
        for path in paths:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            model = pipeline.architecture()()
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            models[arm].append((model, checkpoint['info']['normalizer']))
    detector = pipeline.create_detector(.85)
    localizer = pipeline.create_localizer()
    rows = []
    for path in sources:
        image = cv2.imread(str(path))
        assert image is not None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = pipeline.detect_faces(detector, image)
        row = dict(source=str(path), source_sha256=before[str(path)], face_count=len(faces),
                   status='missing_face' if not faces else 'multiple_faces', scores={}, label=None)
        canvas = image.copy()
        if len(faces) == 1:
            patches, boxes, corners, status = pipeline.crop_from_face(localizer, gray, faces[0])
            row.update(status=status, face=faces[0], boxes=boxes, corners=corners.tolist())
            for box in boxes:
                cv2.rectangle(canvas, tuple(box[:2]), tuple(box[2:]), (0, 230, 255), 2)
            for corner in corners.reshape(-1, 2):
                cv2.circle(canvas, tuple(np.rint(corner).astype(int)), 2, (255, 255, 0), -1)
            if patches is not None:
                assert patches.shape == (2, 16, 32)
                pair_path = OUT / 'camera' / (path.stem + '_pair.png')
                cv2.imwrite(str(pair_path), np.concatenate(patches, axis=1))
                row['pair_image'] = str(pair_path.relative_to(OUT)).replace('\\', '/')
                raw = patches[None].astype(np.float32) / 255
                for arm, items in models.items():
                    scores = []
                    for model, norm in items:
                        with torch.inference_mode():
                            score = model(torch.from_numpy((raw - norm['mean']) / norm['std'])).softmax(-1)[0, 1].item()
                        assert np.isfinite(score) and 0 <= score <= 1
                        scores.append(score)
                    row['scores'][arm] = dict(mean=float(np.mean(scores)), per_seed=scores)
        overlay = OUT / 'camera' / (path.stem + '_overlay.png')
        cv2.imwrite(str(overlay), canvas)
        row['overlay'] = str(overlay.relative_to(OUT)).replace('\\', '/')
        rows.append(row)
    assert all(pipeline.sha(p) == h for p, h in before.items())
    result = dict(frames=4, valid=sum(r['status'] == 'ok' for r in rows), accuracy=None,
                  independent_camera_accuracy_established=False, protected_files_unchanged=True, rows=rows)
    (OUT / 'camera_smoke.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Bounded detector recovery diagnostics, preserving primary extraction results."""
import argparse
import csv
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np

from measure_features_05 import read, save, csvsave, make_tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    root = Path(__file__).resolve().parents[1]
    failed = {}
    with (out/'features_with_quality.csv').open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            if row['dataset']=='synthetic' and row['eye0_box']=='':
                failed.setdefault(row['source_id'],{})[int(row['frame_index'])] = row
    model = root/'outputs/research_execution_20261105/dmd/eye_pilot_03/face_detection_yunet_2026may.onnx'
    cv2.setNumThreads(1)
    detector = cv2.FaceDetectorYN.create(str(model),'',(1280,720),.90,.30,5000)
    records = []
    recovered_tiles = 0
    for ident, frames in sorted(failed.items()):
        source = Path(next(iter(frames.values()))['source_video'])
        with av.open(str(source)) as video:
            for index, frame in enumerate(video.decode(video=0)):
                if index not in frames:
                    continue
                bgr = frame.to_ndarray(format='bgr24')
                detector.setInputSize((bgr.shape[1],bgr.shape[0]))
                _,faces = detector.detect(bgr)
                boxes = [None,None]
                if faces is not None and len(faces)==1:
                    points = faces[0][4:14].reshape(5,2)
                    distance = float(np.linalg.norm(points[0]-points[1]))
                    if distance>=16:
                        for channel, center in enumerate([points[1],points[0]]):
                            box = [math.floor(center[0]-.45*distance),math.floor(center[1]-.225*distance),
                                   math.ceil(center[0]+.45*distance),math.ceil(center[1]+.225*distance)]
                            if 0<=box[0]<box[2]<=bgr.shape[1] and 0<=box[1]<box[3]<=bgr.shape[0]:
                                boxes[channel]=box
                recovered = all(box is not None for box in boxes)
                record = dict(source_id=ident, frame_index=index, source_seconds=float(frame.pts*frame.time_base),
                    primary_status='no_pair_at_640x360', recovery_input_size=[bgr.shape[1],bgr.shape[0]],
                    threshold=.90, unique_faces=0 if faces is None else len(faces), recovered_pair=recovered,
                    eye0_box=boxes[0],eye1_box=boxes[1],human_crop_verified=False, training_ready=False)
                records.append(record)
                if recovered and recovered_tiles<8:
                    make_tile(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),boxes,
                        dict(source_id=ident,frame_index=index,source_seconds=record['source_seconds'],dataset='synthetic'),
                        out/'gallery'/f'recovery_{ident}_{index}.jpg')
                    recovered_tiles+=1
    csvsave(out/'extraction_recovery.csv',records)
    save(out/'extraction_recovery_summary.json',dict(primary_missing_pairs=497, tested=len(records),
        recovered_pairs=sum(row['recovered_pair'] for row in records),
        remaining_missing=sum(not row['recovered_pair'] for row in records),
        method='same YuNet model and .90 threshold, original full-resolution image',
        primary_features_replaced=False,human_review_required_for_recovered_crops=True,
        parameters_selected_without_behavior_labels=True, new_external_requests=0))
    print(json.dumps(read(out/'extraction_recovery_summary.json'),ensure_ascii=False))


if __name__=='__main__':
    main()

"""Source-frame checks and machine review sheets; no human labels."""
import csv
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT,PREP,POC,TRACE,read,dump,geometry,sha

AUDIT=POC/"outputs/massoz_precomparison_audit_20261210_run01"
BASE=POC/"outputs/webcam_review_20261207_run01/baseline"
sys.path.insert(0,str(BASE))
from extract_webcam import LockedFace

def main():
    rows=list(csv.DictReader((AUDIT/"B_frames.csv").open(encoding="utf-8-sig")))
    reader=LockedFace();records=[];pictures=[]
    traces={}
    for row in rows:
        key=row["sample_id"].split("_")[1]
        if key not in traces:traces[key]=dict(np.load(TRACE/(key+".npz"),allow_pickle=False))
        z=traces[key];index=np.flatnonzero(z["frame_index"]==int(row["frame_index"])).item()
        image=cv2.imread(str(AUDIT/row["source_png"]))
        assert image is not None
        _,points=reader.read(image)
        np.testing.assert_array_equal(points,z["landmarks_68"][index])
        value=geometry(z)[index]
        records.append(dict(sample_id=row["sample_id"],slot=int(row["slot"]),
            frame_index=int(row["frame_index"]),source_s=float(row["source_s"]),
            image_sha256=sha(AUDIT/row["source_png"]),raw_frame_landmarks_match=True,
            right_geometry_pixels=float(value[0]),left_geometry_pixels=float(value[1])))
        pictures.append((image,points.astype(float),records[-1]))
    for page in range(2):
        fig,axes=plt.subplots(8,3,figsize=(12,16),layout="constrained")
        for ax,(image,p,meta) in zip(axes.flat,pictures[page*24:(page+1)*24]):
            ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            eye=p[36:48]
            ax.set_xlim(eye[:,0].min()-12,eye[:,0].max()+12)
            ax.set_ylim(eye[:,1].max()+12,eye[:,1].min()-12)
            for k in (36,42):
                ax.plot(p[k:k+6,0],p[k:k+6,1],"c.",markersize=3)
                for a,b in ((k+1,k+5),(k+2,k+4)):
                    ax.plot(p[[a,b],0],p[[a,b],1],color="#ff329a",linewidth=1)
            ax.set_title(meta["sample_id"]+" / "+str(meta["slot"])+"\n"+
                         "R %.2f | L %.2f"%(meta["right_geometry_pixels"],meta["left_geometry_pixels"]),fontsize=8)
            ax.axis("off")
        fig.savefig(ROOT/f"geometry_review_{page+1}.png",dpi=130)
        plt.close(fig)
    dump(ROOT/"raw_frame_checks.json",dict(passed=True,frames=len(records),
        replay_is_frame_local=True,matched_every_saved_landmark=True,records=records,
        human_confirmed=False,scope="Implementation agreement; not physical eyelid accuracy or sleep labels"))
    print({"matched_source_frames":len(records),"review_pages":2})

if __name__=="__main__":
    main()

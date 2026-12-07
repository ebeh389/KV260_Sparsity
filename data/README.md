# data/ — datasets (not stored in git)

Only needed to **retrain** (docs/02) or to **re-export / re-measure** the network (docs/02 steps 4-6).
Running the ready-made network on the board (docs/04) needs no data.

Expected layout (WSL, inside the cloned repo):

```
data/
├── MOT17/train/MOT17-02-FRCNN/{img1/, gt/gt.txt, seqinfo.ini}     also MOT17-04-FRCNN, -05, -09, -10, -11, -13
├── MOT20/train/MOT20-01/{img1/, gt/gt.txt, seqinfo.ini}           also MOT20-02, -03, -05
└── coco/                                      OPTIONAL (COCO person replay during training, --coco-replay)
    ├── val2017/                               images
    ├── instances_val2017.json                 annotations
    └── val500/                                500 of the val2017 images (never used for replay)
```

Used by the reported results: train MOT17-02, MOT17-04, MOT20-01, MOT20-02, MOT20-03; validation MOT17-09 (chooses `best.pt`); final test MOT20-05.
The `-DPM`/`-SDP` copies of MOT17 are not used (same frames, same ground truth). Only the `train/` folders are used; the test splits have no public ground truth.
Download commands: docs/02-train-and-export.md, step 2.

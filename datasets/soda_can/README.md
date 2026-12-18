# Soda can detector data

The stock YOLOv5s COCO weights used by the rover do not contain a `soda_can`
class. The supplied Webots world enables a separate, clearly labeled simulator
camera-recognition channel for its actual `Can` PROTO objects, so no training
data is needed to test soda-can missions in that world. This directory is an
optional training template for using a custom YOLO detector, including outside
the supplied simulation. It contains no fabricated or pre-labeled images.
Collect camera frames and real soda-can images, annotate each can with a bounding
box, and split the resulting files as follows:

```text
datasets/soda_can/
  images/{train,val,test}/...jpg
  labels/{train,val,test}/...txt
```

Each label text file uses the YOLO format `class_id x_center y_center width height`
with normalized values from 0 to 1. Use class ID `0` for `soda_can`. Ensure the
validation set contains cans under varied positions, lighting and ranges. The
range estimate uses the apparent can width, so measure the actual can width and
expect monocular estimates to remain approximate.

For custom YOLO training, after adding and annotating images, run:

```bash
./scripts/train_soda_can_detector.sh
```

The script uses the locally cached YOLOv5 checkout and writes a `best.pt` model.
Point the rover at it with `ROVER_YOLO_WEIGHTS=/absolute/path/to/best.pt ./run.sh`.
At startup, the controller checks the model's class names. In Webots, its
separate simulator-recognition source can identify labeled `Can` PROTO objects;
outside that world, a custom model needs an explicit `soda_can` class. Bottles
are never treated as cans.

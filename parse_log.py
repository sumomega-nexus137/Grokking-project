"""Parse the Phase 1 training printout into a clean CSV for plotting/README."""
import re
import csv

RAW_LOG = """\
ep      0  loss 4.9266  train_acc 0.009  val_acc 0.010
ep    500  loss 0.0298  train_acc 0.989  val_acc 0.252
ep   1000  loss 0.0001  train_acc 1.000  val_acc 0.264
ep   1500  loss 0.0000  train_acc 1.000  val_acc 0.267
ep   2000  loss 0.0005  train_acc 1.000  val_acc 0.263
ep   2500  loss 0.0000  train_acc 1.000  val_acc 0.264
ep   3000  loss 0.0000  train_acc 1.000  val_acc 0.263
ep   3500  loss 0.0000  train_acc 1.000  val_acc 0.260
ep   4000  loss 0.0060  train_acc 1.000  val_acc 0.263
ep   4500  loss 0.0000  train_acc 1.000  val_acc 0.261
ep   5000  loss 0.0000  train_acc 1.000  val_acc 0.261
ep   5500  loss 0.0000  train_acc 1.000  val_acc 0.258
ep   6000  loss 0.0018  train_acc 1.000  val_acc 0.261
ep   6500  loss 0.0000  train_acc 1.000  val_acc 0.261
ep   7000  loss 0.0000  train_acc 1.000  val_acc 0.260
ep   7500  loss 0.0035  train_acc 1.000  val_acc 0.261
ep   8000  loss 0.0000  train_acc 1.000  val_acc 0.262
ep   8500  loss 0.0000  train_acc 1.000  val_acc 0.262
ep   9000  loss 0.0065  train_acc 1.000  val_acc 0.261
ep   9500  loss 0.0001  train_acc 1.000  val_acc 0.263
ep  10000  loss 0.0000  train_acc 1.000  val_acc 0.263
ep  10500  loss 0.0037  train_acc 1.000  val_acc 0.263
ep  11000  loss 0.0001  train_acc 1.000  val_acc 0.267
ep  11500  loss 0.0000  train_acc 1.000  val_acc 0.270
ep  12000  loss 0.0004  train_acc 1.000  val_acc 0.270
ep  12500  loss 0.0002  train_acc 1.000  val_acc 0.281
ep  13000  loss 0.0000  train_acc 1.000  val_acc 0.289
ep  13500  loss 0.0000  train_acc 1.000  val_acc 0.300
ep  14000  loss 0.0003  train_acc 1.000  val_acc 0.323
ep  14500  loss 0.0000  train_acc 1.000  val_acc 0.393
ep  15000  loss 0.0234  train_acc 0.999  val_acc 0.532
ep  15500  loss 0.0001  train_acc 1.000  val_acc 0.905
ep  16000  loss 0.0000  train_acc 1.000  val_acc 0.991
ep  16500  loss 0.0002  train_acc 1.000  val_acc 0.998
ep  17000  loss 0.0000  train_acc 1.000  val_acc 0.999
ep  17500  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  18000  loss 0.0012  train_acc 1.000  val_acc 1.000
ep  18500  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  19000  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  19500  loss 0.0004  train_acc 1.000  val_acc 1.000
ep  20000  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  20500  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  21000  loss 0.0001  train_acc 1.000  val_acc 1.000
ep  21500  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  22000  loss 0.0003  train_acc 1.000  val_acc 1.000
ep  22500  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  23000  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  23500  loss 0.0007  train_acc 1.000  val_acc 1.000
ep  24000  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  24500  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  25000  loss 0.0001  train_acc 1.000  val_acc 1.000
ep  25500  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  26000  loss 0.0012  train_acc 1.000  val_acc 1.000
ep  26500  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  27000  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  27500  loss 0.0012  train_acc 1.000  val_acc 1.000
ep  28000  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  28500  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  29000  loss 0.0001  train_acc 1.000  val_acc 1.000
ep  29500  loss 0.0000  train_acc 1.000  val_acc 1.000
ep  30000  loss 0.0002  train_acc 1.000  val_acc 1.000
"""

pattern = re.compile(
    r"ep\s+(\d+)\s+loss\s+([\d.]+)\s+train_acc\s+([\d.]+)\s+val_acc\s+([\d.]+)"
)

rows = []
for line in RAW_LOG.strip().splitlines():
    m = pattern.search(line)
    if m:
        rows.append({
            "epoch": int(m.group(1)),
            "loss": float(m.group(2)),
            "train_acc": float(m.group(3)),
            "val_acc": float(m.group(4)),
        })

with open("results/log.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "train_acc", "val_acc"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to results/log.csv")

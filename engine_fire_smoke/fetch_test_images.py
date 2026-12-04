import os
from datasets import load_dataset

os.makedirs("data/test_images", exist_ok=True)

# Stream just 10 images without downloading the full dataset
ds = load_dataset(
    "vinish2008/vajra-fire-smoke-dataset",
    split="validation",  # change to "train" or "test" if needed
    streaming=True,
)

for idx, sample in enumerate(ds.take(10)):
  img = sample["image"]
  out_path = f"data/test_images/fire_smoke_{idx:02d}.jpg"
  img.save(out_path)
  print(f"Saved {out_path}")
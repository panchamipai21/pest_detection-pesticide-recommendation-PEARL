import os

train = "processed_data/train"
val = "processed_data/val"

print("\nTRAIN COUNTS:")
for cls in sorted(os.listdir(train)):
    print(cls, len(os.listdir(os.path.join(train, cls))))

print("\nVAL COUNTS:")
for cls in sorted(os.listdir(val)):
    print(cls, len(os.listdir(os.path.join(val, cls))))

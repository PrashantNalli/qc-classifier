import os
import numpy as np
from PIL import Image, ImageDraw
import random

random.seed(42)
np.random.seed(42)

def make_good(path, idx):
    img = Image.new('RGB', (224,224), color = (220,220,220))
    draw = ImageDraw.Draw(img)
    for _ in range(random.randint(3, 6)):
        x, y = random.randint(20, 180), random.randint(20, 180)
        r = random.randint(15, 35)
        color = (random.randint(150, 200), random.randint(150, 200), random.randint(150, 200))
        draw.ellipse([x-r, y-r, x+r, y+r], fill= color, outline=(100, 100, 100), width=1)
    img.save(f'{path}/good_{idx:03d}.png')

def make_defective(path, idx):
    img = Image.new('RGB', (224, 224), color = (220,220,220))
    draw = ImageDraw.Draw(img)
    for _ in range(random.randint(3,6)):
        x, y = random.randint(20,180), random.randint(20,180)
        r = random.randint(15,35)
        color = (random.randint(150, 200), random.randint(150, 200), random.randint(150,200))
        draw.ellipse([x-r, y-r, x+r, y+r], fill=color, outline=(100,100,100), width=1)
    # Add visible defects: scratches + dark spots
    for _ in range(random.randint(2,4)):
        x1, y1 = random.randint(0, 224), random.randint(0,224)
        x2, y2 = x1 + random.randint(20, 80), y1 +random.randint(2, 8)
        draw.line([x1, y1, x2, y2], fill=(40, 40, 40), width = random.randint(2, 4))
    for _ in range(random.randint(1, 3)):
        x, y = random.randint(10, 200), random.randint(10, 200)
        r = random.randint(5, 15)
        draw.ellipse([x-r, y-r, x+r, y+r], fill = (30, 20, 20))
    img.save(f'{path}/defective_{idx:03d}.png')

os.makedirs('data/good', exist_ok=True)
os.makedirs('data/defective', exist_ok=True)

print("Generating Images...")
for i in range(200):
    make_good('data/good', i)
for i in range(200):
    make_defective('data/defective', i)

print("Done! 200 good + 200 defective images generated.")



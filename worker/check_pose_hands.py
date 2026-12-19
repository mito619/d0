import json
import sys

from PIL import Image
from pose_quality import inspect

reference, candidate, model = sys.argv[1:]
with Image.open(candidate) as image:
    print(json.dumps(inspect(reference, image, model)))

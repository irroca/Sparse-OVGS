"""Extract only the six JPGs for the uncalibrated demo. No calibration is read."""
from pathlib import Path
from zipfile import ZipFile

dest = Path('data/stage3/photos6')
dest.mkdir(parents=True,exist_ok=True)
with ZipFile('data/lerf_ovs.zip') as archive:
    for i in (12,64,115,167,218,265):
        name = f'frame_{i:05d}.jpg'
        image = archive.read('lerf_ovs/figurines/images/'+name)
        path = dest/name
        if path.exists():
            if path.read_bytes()!=image:
                raise FileExistsError(path)
        else:
            with path.open('xb') as f:
                f.write(image)
print(dest)

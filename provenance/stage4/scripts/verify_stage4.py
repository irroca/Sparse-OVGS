"""Verify historical and current project artifacts without modifying results."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile


def verify(manifest,archive=None):
    n = 0
    for line in Path(manifest).read_text().splitlines():
        digest,relative = line.split('  ',1)
        if archive and relative in archive.namelist():
            content = archive.read(relative)
        else:
            content = Path(relative).read_bytes()
        if sha256(content).hexdigest()!=digest:
            raise ValueError(f'Hash mismatch: {relative}')
        n+=1
    print('OK',manifest,n)


if __name__=='__main__':
    with ZipFile('results/stage4/stage3-originals.zip') as old:
        verify('results/stage3/manifest.sha256',old)
    for name in ('protocol','inputs','test-inputs','frozen','manifest'):
        verify(f'results/stage4/{name}.sha256')

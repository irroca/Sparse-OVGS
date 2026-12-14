"""Resumable ranged VGGT download. Only publish the SHA-256 checked checkpoint."""
import concurrent.futures
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time

SIZE = 5026874952
SHA = 'd15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0'
URL = os.environ.get('HF_ENDPOINT', 'https://huggingface.co') + '/facebook/VGGT-1B/resolve/main/model.pt'
BLOCK = 64 * 1024**2
def fetch(start):
    path = Path(f'cache/part{start}')
    end = min(start + BLOCK, SIZE)
    for attempt in range(15):
        offset = start + (path.stat().st_size if path.exists() else 0)
        if offset == end:
            print('complete', start, flush=True)
            return path
        assert offset < end
        tmp = path.with_suffix('.tmp')
        header = path.with_suffix('.header')
        subprocess.run(['curl', '-fsSL', '--connect-timeout', '12', '--max-time', '180',
                        '--range', f'{offset}-{end-1}', URL, '-o', str(tmp), '-D', str(header)])
        if tmp.exists() and header.exists() and f'content-range: bytes {offset}-{end-1}/{SIZE}' in header.read_text().lower():
            with path.open('ab') as out, tmp.open('rb') as f:
                shutil.copyfileobj(f, out)
        tmp.unlink(missing_ok=True)
        if path.exists() and path.stat().st_size == end-start:
            print('complete', start, flush=True)
            return path
        time.sleep(min(10, attempt + 1))
    raise RuntimeError(f'Incomplete download at {start}, re-run to resume')


def main():
    Path('weights').mkdir(exist_ok=True)
    Path('cache').mkdir(exist_ok=True)
    target = Path('weights/vggt.pt')
    if target.exists():
        with target.open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == SHA
        return
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        parts = list(ex.map(fetch, range(0, SIZE, BLOCK)))
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as out:
        for p in parts:
            with p.open('rb') as f:
                shutil.copyfileobj(f, out)
    with tmp.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA:
            raise ValueError('VGGT hash mismatch')
    tmp.replace(target)
    print('verified', SHA)
    for p in parts:
        p.unlink()
        p.with_suffix('.header').unlink(missing_ok=True)


if __name__ == '__main__':
    main()

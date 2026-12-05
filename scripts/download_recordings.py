"""Download the selected YouTube sources and index immutable local media identities."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

def collection_media(directory, recording_folder=None):
    if directory.parts[-2:] == ('annotations', 'human'):
        recordings = directory.parents[1] / 'recordings'
        if recording_folder is None:
            return recordings / 'uploads'
        if not isinstance(recording_folder, str) or not re.fullmatch(r'[\w-]+', recording_folder):
            raise ValueError(f'Invalid recording folder: {recording_folder}')
        return recordings / recording_folder / 'media'
    if directory.parent.parts[-2:] == ('annotations', 'human'):
        return directory.parents[2] / 'recordings' / directory.name / 'media'
    return directory / 'media'


def download_index(directory):
    if directory.parts[-2:] == ('annotations', 'human'):
        return directory / 'downloads.json'
    return collection_media(directory) / 'manifest.json'


def atomic_json(path, value):
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as file:
            name = file.name
            json.dump(value, file, indent=2, allow_nan=False)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--sources', type=Path, default=Path(__file__).with_name('pilot-sources.json'),
                        help='Path to a JSON source list for this collection batch')
    parser.add_argument('--index-only', action='store_true')
    args = parser.parse_args()
    sources = json.loads(args.sources.read_text())
    directory = args.directory.resolve()
    path = download_index(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(path.read_text()) if path.exists() else {}
    folders = {}
    batches = defaultdict(list)
    for source in sources:
        source_id = source['id']
        folder = None
        if directory.parts[-2:] == ('annotations', 'human'):
            folder = previous.get(source_id, {}).get('recording_folder', source.get('recording_folder', source_id))
        folders[source_id] = folder
        batches[collection_media(directory, folder)].append(source)
    for media, batch in batches.items():
        media.mkdir(parents=True, exist_ok=True)
        if not args.index_only:
            downloader = ['yt-dlp'] if shutil.which('yt-dlp') else ['uvx', '--prerelease', 'allow', 'yt-dlp']
            subprocess.run([*downloader, '--no-playlist', '--no-overwrites', '--write-info-json',
                            '--js-runtimes', 'node', '--check-formats', '--force-ipv4', '--no-progress', '-f',
                            'bv[height<=1080][vcodec^=avc1]+ba[ext=m4a]/b[height<=1080][ext=mp4]',
                            '--merge-output-format', 'mp4', '-P', str(media), '-o', '%(id)s.%(ext)s',
                            '--', *(source['url'] for source in batch)], check=True)
    indexed = {}
    missing = []
    for source in sources:
        folder = folders[source['id']]
        file = collection_media(directory, folder) / f"{source['youtube_id']}.mp4"
        if not file.exists():
            missing.append(source['title'])
            continue
        sha = hashlib.sha256()
        with file.open('rb') as handle:
            for block in iter(lambda: handle.read(1024*1024), b''):
                sha.update(block)
        digest = sha.hexdigest()
        old = previous.get(source['id'])
        if old and old['sha256'] != digest:
            raise ValueError(f"{file.name} changed; preserve the old dataset and use a new directory")
        probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams',
                                                   '-show_format', '-of', 'json', str(file)]))
        stream = next(s for s in probe['streams'] if s['codec_type'] == 'video')
        numerator, denominator = map(int, stream['avg_frame_rate'].split('/'))
        indexed[source['id']] = old or {
            'filename': file.name, 'sha256': digest, 'size': file.stat().st_size,
            'duration': float(probe['format']['duration']), 'fps': numerator / denominator,
            'width': stream['width'], 'height': stream['height'], 'codec': stream['codec_name'],
            'source_url': source['url'], 'youtube_id': source['youtube_id'],
            'indexed_at': datetime.now(timezone.utc).isoformat(), 'timebase': 'youtube_video_seconds'}
        if folder is not None:
            indexed[source['id']]['recording_folder'] = folder
        print(f"Indexed {source['title']}: {indexed[source['id']]['duration']:.1f}s", flush=True)
    # Do not remove previously recorded identities if a file has gone missing.
    atomic_json(path, {**previous, **indexed})
    if missing:
        print('Missing downloads: ' + ', '.join(missing), file=sys.stderr)
        return 1
    print(f'Media manifest: {path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

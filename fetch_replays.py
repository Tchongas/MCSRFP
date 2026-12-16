import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
USER_AGENT = "MCSR-Ranked/6.0.0 (mcsrranked.com)"


def atomic_write(path, text):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_queue(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    for index, line in enumerate(lines):
        value = line.strip()
        if not value:
            continue
        if not value.isascii() or not value.isdecimal() or int(value) <= 0:
            raise ValueError(f"Invalid match ID on line {index + 1}: {value!r}")
    return lines


def remove_first(path, match_id):
    lines = read_queue(path)
    for index, line in enumerate(lines):
        if line.strip():
            if line.strip() != match_id:
                raise ValueError("Queue changed during download; progress saved. Restore the first ID before restarting.")
            del lines[index]
            atomic_write(path, "".join(lines))
            return
    raise ValueError("Queue changed during download; progress saved. Restore the first ID before restarting.")


def run(queue, output, state_path, interval):
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"next_number": 272}
    pending = state.get("pending")
    if pending:
        if not (output / pending["filename"]).is_file():
            raise ValueError("The last saved replay is missing; restore it before restarting.")
        digest = hashlib.sha256(queue.read_bytes()).hexdigest()
        if digest == pending["queue_before"]:
            remove_first(queue, pending["match_id"])
        elif digest != pending["queue_after"]:
            raise ValueError("Queue changed during interrupted save; restore its original contents before restarting.")
        del state["pending"]
        atomic_write(state_path, json.dumps(state, indent=2) + "\n")
    while True:
        lines = read_queue(queue)
        match_id = next((line.strip() for line in lines if line.strip()), None)
        if match_id is None:
            print("Queue empty. All done.")
            return
        number = state["next_number"]
        while (output / f"{number}.rrf").exists():
            number += 1
        destination = output / f"{number}.rrf"
        fd, name = tempfile.mkstemp(dir=output, prefix="download-", suffix=".part")
        os.close(fd)
        temporary = Path(name)
        try:
            print(f"Downloading match {match_id} -> {destination.name}", flush=True)
            result = subprocess.run([
                "curl.exe", "--fail", "--location", "--show-error", "--silent",
                "--connect-timeout", "30", "--max-time", "300",
                "--user-agent", USER_AGENT, "--output", str(temporary),
                "--write-out", "%{http_code}",
                f"https://replay.mcsrranked.com/matches/{match_id}.rrf",
            ], capture_output=True, text=True, check=False)
            if result.returncode or result.stdout.strip() != "200" or temporary.stat().st_size == 0:
                raise ValueError(f"Download failed (HTTP {result.stdout.strip() or 'unknown'}). {result.stderr.strip()} ID remains queued.")
            size = temporary.stat().st_size
            temporary.rename(destination)
            state["next_number"] = number + 1
            current_lines = read_queue(queue)
            first_index = next((i for i, line in enumerate(current_lines) if line.strip()), None)
            if first_index is None or current_lines[first_index].strip() != match_id:
                raise ValueError(f"Queue changed during download. Saved {destination.name}; reconcile the queue before restarting.")
            queue_before = hashlib.sha256(queue.read_bytes()).hexdigest()
            del current_lines[first_index]
            queue_after = hashlib.sha256("".join(current_lines).encode("utf-8")).hexdigest()
            state["pending"] = {
                "match_id": match_id, "filename": destination.name,
                "queue_before": queue_before, "queue_after": queue_after,
            }
            atomic_write(state_path, json.dumps(state, indent=2) + "\n")
            remove_first(queue, match_id)
            del state["pending"]
            atomic_write(state_path, json.dumps(state, indent=2) + "\n")
            print(f"Saved {destination.name} | HTTP: 200 | Size: {size} bytes", flush=True)
        finally:
            temporary.unlink(missing_ok=True)
        if any(line.strip() for line in read_queue(queue)):
            print(f"Waiting {interval:g} seconds. Ctrl+C to stop safely.", flush=True)
            time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description="Download queued match IDs into sequential TCC replay files, starting at 272.")
    parser.add_argument("--queue", type=Path, default=ROOT / "replay_ids.txt", help="Text file with one match ID per line")
    parser.add_argument("--interval", type=float, default=60, help="Seconds to wait after each download (default: 60)")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error("--interval must be a finite, nonnegative number")
    queue = args.queue.resolve()
    output = ROOT / "TCC" / "replays"
    state_path = ROOT / "replay_download_state.json"
    lock = ROOT / ".replay_download.lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print(f"Downloader lock exists: {lock}. If no downloader is running, remove this stale lock and retry.", file=sys.stderr)
        return 1
    try:
        os.close(lock_fd)
        if not output.is_dir():
            raise ValueError(f"Replay directory does not exist: {output}")
        run(queue, output, state_path, args.interval)
        return 0
    except KeyboardInterrupt:
        print("\nStopped. Run the same command to continue.")
        return 130
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())

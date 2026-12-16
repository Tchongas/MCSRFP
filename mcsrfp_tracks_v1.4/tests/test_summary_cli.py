import json
from pathlib import Path
import subprocess
import sys


def test_full_summary_file_matches_console_and_refuses_overwrite(tmp_path):
    script = Path(__file__).resolve().parents[1] / 'scripts' / '00_summarize_log.py'
    log = tmp_path / 'build_log.jsonl'
    log.write_text(json.dumps(dict(status='ok', run_id='synthetic', builder_version='0.3.0',
                                   validation=dict(minutes=1.0, warnings=[], n_fast_steps=0), timeline={})) + '\n', encoding='utf-8')
    before = log.read_bytes()
    expected = subprocess.run([sys.executable, str(script), str(log)], capture_output=True, text=True)
    assert expected.returncode == 0, expected.stderr
    report = tmp_path / 'summary.txt'
    command = [sys.executable, str(script), str(log), '--output', str(report)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert report.read_text(encoding='utf-8') == expected.stdout
    content = report.read_bytes()
    repeated = subprocess.run(command, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert report.read_bytes() == content
    assert log.read_bytes() == before

"""Small CPU-only job documents; safe before importing model/API packages."""
import json
import os
from pathlib import Path
import time
from datetime import datetime,timezone


def now():return datetime.now(timezone.utc).isoformat()


def write_status(path,value):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,allow_nan=False),encoding='utf-8')
    # Windows readers can briefly hold the replacement target without delete sharing.
    for attempt in range(50):
        try:os.replace(temporary,path);return
        except PermissionError:
            if attempt==49:raise
            time.sleep(.01)

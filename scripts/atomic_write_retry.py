"""Bounded Windows atomic-replacement retries, without changing serialization.

Install only around the standalone runner. This covers JSON/CSV/NumPy/PyTorch
atomic commits while retaining the hash-pinned scientific implementation.
Temporary contents are written once; only the rename is retried. No destination
is deleted and an exhausted retry leaves both files available for recovery.
"""

import sys
from pathlib import Path
_PUBLICATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PUBLICATION_ROOT))
sys.path.insert(0, str(_PUBLICATION_ROOT / "scripts"))
from contextlib import contextmanager
import os
import time

ATTEMPTS = 8
DELAYS = (0.1, 0.2, 0.4, 0.8, 1.6, 2.0, 2.0)
TRANSIENT_WINDOWS_ERRORS = frozenset((5, 32, 33))


def replace_with_retry(source, destination, *, replace, sleep=time.sleep, **kwargs):
    for attempt in range(ATTEMPTS):
        try:
            return replace(source, destination, **kwargs)
        except OSError as error:
            if getattr(error, 'winerror', None) not in TRANSIENT_WINDOWS_ERRORS or attempt == ATTEMPTS-1:
                raise
            sleep(DELAYS[attempt])


@contextmanager
def atomic_write_retries():
    """Process-local replacement adapter; restore os.replace even on failure."""
    original = os.replace
    def replacement(source, destination, **kwargs):
        return replace_with_retry(source, destination, replace=original, **kwargs)
    os.replace = replacement
    try:
        yield
    finally:
        os.replace = original


# Publication portability: legacy source modules hash root-level runner names.
# Keep src byte-identical by supplying temporary exact copies during execution.
@__import__('contextlib').contextmanager
def legacy_layout(root):
    from pathlib import Path
    import shutil
    root = Path(root)
    created = []
    try:
        for source in (root/'scripts').glob('*.py'):
            target = root/source.name
            if target.exists():
                if target.read_bytes() != source.read_bytes():
                    raise RuntimeError(f'Conflicting legacy runner: {target}')
            else:
                with target.open('xb') as stream:
                    stream.write(source.read_bytes())
                created.append(target)
        yield
    finally:
        for target in created:
            if target.read_bytes() == (root/'scripts'/target.name).read_bytes():
                target.unlink()

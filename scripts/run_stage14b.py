"""Execute the saved-results analysis notebook with installed IPython only."""

import sys
from pathlib import Path
_PUBLICATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PUBLICATION_ROOT))
sys.path.insert(0, str(_PUBLICATION_ROOT / "scripts"))
import base64
import json
import os
from pathlib import Path
import traceback

from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    path = root/'notebooks/results_analysis.ipynb'
    notebook = json.loads(path.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            cell['outputs'] = []
            cell['execution_count'] = None
    shell = InteractiveShell.instance()
    count = 0
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        count += 1
        cell['outputs'] = []
        cell['execution_count'] = count
        with capture_output() as captured:
            result = shell.run_cell(''.join(cell['source']), store_history=False)
        for name, value in [('stdout', captured.stdout), ('stderr', captured.stderr)]:
            if value:
                cell['outputs'].append(dict(output_type='stream', name=name, text=value))
        for output in captured.outputs:
            data = {k: base64.b64encode(v).decode('ascii') if isinstance(v, bytes) else v
                    for k, v in output.data.items()}
            cell['outputs'].append(dict(output_type='display_data', data=data, metadata=output.metadata))
        error = result.error_before_exec or result.error_in_exec
        if error:
            cell['outputs'].append(dict(output_type='error', ename=type(error).__name__,
                evalue=str(error), traceback=traceback.format_exception(error)))
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')
        print(f'Executed cell {count}: {"FAILED" if error else "passed"}', flush=True)
        if error:
            raise RuntimeError(f'Notebook cell {count} failed: {error}') from error
    print(f'Saved executed notebook: {path}', flush=True)


if __name__ == '__main__':
    from atomic_write_retry import legacy_layout
    with legacy_layout(_PUBLICATION_ROOT):
        import argparse
        argparse.ArgumentParser(description=__doc__).parse_args()
        main()

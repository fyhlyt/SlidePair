"""Write manifest wrappers beside user-supplied processed tiles."""
from pathlib import Path
import json
from dataset import audit
for ds in ('GVLM','HHDL'):
    folder=Path('data')/ds
    folder.mkdir(parents=True,exist_ok=True)
    for part in ('train','dev','test'):
        rows=json.loads(Path(f'splits/{ds}_{part}.json').read_text())
        target=folder/(part+'.json')
        manifest=dict(dataset='rgb',role=part,rows=rows)
        if target.exists():
            assert json.loads(target.read_text())==manifest, target
        else:
            target.write_text(json.dumps(manifest,indent=2))
    print(ds,audit(folder))

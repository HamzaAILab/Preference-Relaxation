"""Optional native subprocess bridge. Supply the exact build-specific argv."""
import subprocess,hashlib,json,shutil
from pathlib import Path
from ..dataset import CONFIG

def invoke(role,args,log):
    cfg=CONFIG['native']
    exe=shutil.which(cfg[role])
    if not exe:
        raise FileNotFoundError(cfg[role])
    cmd=[exe,*args]
    meta={'argv':cmd,'sha256':hashlib.sha256(Path(exe).read_bytes()).hexdigest()}
    Path(str(log)+'.json').write_text(json.dumps(meta,indent=2))
    with open(log,'w') as out:
        subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=cfg['timeout'])

if __name__=='__main__':
    import sys
    role,log,*args=sys.argv[1:]
    invoke(role,args,log)

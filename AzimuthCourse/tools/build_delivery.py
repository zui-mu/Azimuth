"""Build from the reviewed course source inventory, without bundling runtime assets."""
import hashlib
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(out):
    inventory = ROOT/'tools/delivery.txt'
    names = inventory.read_text(encoding='utf8').splitlines()
    if len(names) != len(set(names)):
        raise ValueError('duplicate file')
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
        for name in names:
            p = ROOT/name
            if (name=='configs/local.json' or not p.resolve().is_relative_to(ROOT) or p.is_symlink()
                    or p.stat().st_size > 3000000 or p.relative_to(ROOT).as_posix()!=name
                    or set(p.parts)&{'switch','assets','outputs','results','..','.git'}
                    or (p.suffix not in {'.py','.md','.txt','.yaml','.json','.obj','.png','.html','.js','.css','.cmd'}
                        and name not in ('.gitignore','.gitattributes'))):
                raise ValueError(name)
            data=p.read_bytes()
            if re.search(rb'(?i)([A-Z]:[\\/]+(?:Coding|Users)[\\/]|BEGIN [A-Z ]*PRIVATE KEY|ghp_[a-z0-9]{30})',data):
                raise ValueError(name)
            z.write(p,name)
        z.writestr('configs/standalone.flag','Course-11.2\n')
    with zipfile.ZipFile(out) as z:
        if z.testzip():
            raise ValueError('CRC')
    print(len(names),hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':
    build(Path(sys.argv[1]))

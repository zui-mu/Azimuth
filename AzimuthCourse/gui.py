"""Local GUI, no network dependencies."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser()
    local=ROOT/'configs/local.json'
    cfg=json.loads(local.read_text(encoding='utf-8-sig')) if local.exists() else {}
    if sys.version_info[:2]!=(3,12):p.error('请配置 Python 3.12 的 Azimuth 环境')
    p.add_argument('--asset-root',type=Path,default=os.environ.get('AZIMUTH_GUI_ASSETS') or cfg.get('assets') or ROOT)
    p.add_argument('--blender',type=Path,default=cfg.get('blender') or None)
    p.add_argument('--port',type=int,default=int(cfg.get('port',0)))
    p.add_argument('--no-browser',action='store_true',default=not cfg.get('browser',True))
    p.add_argument('--general-cases',type=Path,default=cfg.get('general_cases') or ROOT/'examples/general')
    p.add_argument('--general-assets',type=Path,default=cfg.get('general_assets'))
    p.add_argument('--session-root',type=Path)
    args=p.parse_args()
    from azimuth.presentation.blender_export import find_blender
    from azimuth.core.assets import configure_asset_root
    from workbench.server import Studio,serve
    try:
        blender=find_blender(args.blender)
    except ValueError:
        blender=None
    assets=args.asset_root.resolve()
    configure_asset_root(assets,mode='standalone')
    folder=ROOT/'results/workbench'
    if not folder.resolve().is_relative_to(ROOT):p.error('工作台输出目录越界')
    if args.session_root:
        folder=args.session_root.resolve()
        if not any(folder.is_relative_to((r/'outputs/experiments').resolve()) for r in ROOT.parents if (r/'SPEC.md').is_file()):
            p.error('工作台输出目录越界')
    from workbench.general import catalog
    studio=Studio(assets,folder,blender)
    studio.general=catalog(args.general_cases)
    studio.general_assets=(args.general_assets or assets).resolve()
    studio.runs={};studio.blends={}
    serve(studio,args.port,not args.no_browser)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('启动失败，请检查 configs/local.json、依赖和端口。',exc,file=sys.stderr)
        sys.exit(1)

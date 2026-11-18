"""Capture fresh local arm evaluation images, using the existing audited renderer."""
from pathlib import Path
import sys
S=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(S.with_name('direct_arm_pose_study')))
import render_direct_arm as renderer
renderer.STUDY=S
renderer.CAMERAS['test']=((-64.,16.,2.87,31.,-.4),(5.,13.,2.82,30.,.4),(62.,23.,2.90,31.,-.3))
renderer.render('test',renderer.APPEARANCES,False)

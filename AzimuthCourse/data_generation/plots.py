"""No imports of sealed content. Charts count a pose once unless explicitly marked RGB."""
from .generate import D,R,read,np,a
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

def main():
    def csvrows(name):
        with (D/(name+'.csv')).open(encoding='utf-8-sig') as stream:
            return list(csv.DictReader(stream))
    geo=csvrows('geometry_quality')
    obs=csvrows('observation_quality')
    out=D/'review'
    out.mkdir(exist_ok=True)
    total=[]
    for split in ['train','development']:
        rows=read(D/'manifests'/('inventory_'+split+'.json'))['rows']
        total+=rows
        picks=[next(x for x in rows if x['hand_state']==state and x['appearance']==app and x['source_identity']==split and x['access_role']==split and x['foot_state']==foot)
               for state,foot in zip(a.HANDS,a.FEET) for app in ('plain','varied')]
        sheet=Image.new('RGB',(1152,6*316),'white')
        draw=ImageDraw.Draw(sheet)
        for i,x in enumerate(picks):
            draw.text((12,i*316+5),x['sample_id'],fill='black')
            for k,name in enumerate(x['image_sha256']):
                with Image.open(R/x['views']/name) as im:
                    sheet.paste(im.resize((384,288)),(384*k,i*316+26))
        sheet.save(out/(split+'.jpg'),quality=91)
    fig,axes=plt.subplots(4,3,figsize=(15,15),layout='constrained')
    ax=axes.ravel()
    def bars(k,labels,values):
        ax[k].bar(labels,values,color='#237b83')
    bars(0,['original','supp','new train','new dev'],[sum(x['source_identity']==s for x in total) for s in ['original','supp','train','development']])
    counts=[[sum(x['foot_state']==f and x['hand_state']==h and x['appearance']=='varied' for x in total) for f in a.FEET] for h in a.HANDS]
    ax[1].imshow(counts,cmap='Blues',vmin=0)
    ax[1].set_xticks(range(3),a.FEET)
    ax[1].set_yticks(range(3),a.HANDS)
    for i,j in np.ndindex(3,3):ax[1].text(j,i,str(counts[i][j]),color='white',ha='center')
    bars(2,['plain','varied'],[sum(x['appearance']==k for x in total) for k in ['plain','varied']])
    bars(3,['LH','RH','LF','RF'],[sum(x[k]==s for x in geo) for k in ('side','foot') for s in a.SIDES])
    for label in ['old','new']:
        g=[x for x in geo if x['origin']==label]
        ax[4].hist([float(x['lift_mm']) for x in g if x['lift_mm']],alpha=.55,label=label)
        ax[7].hist([float(x['palm2_mm']) for x in g if x['palm2_mm']],alpha=.55,label=label)
        for same in [True,False]:
            vals=[float(x['dy_mm']) for x in g if x['lift_mm'] and (x['side']==x['foot'])==same]
            ax[6].scatter(vals,[label+(' same' if same else ' other')]*len(vals),alpha=.35)
    for part in ('heel','forefoot'):
        ax[5].hist([float(x[s+'_'+part]) for x in geo for s in a.SIDES if x['foot']!=s],alpha=.5,label=part)
    for k in [4,5,7]:ax[k].legend()
    bars(8,['both','left','right','none'],[sum(x['seat']==s for x in geo) for s in ('lr','l','r','')])
    ax[9].scatter([float(x['width_mm']) for x in geo],[float(x['rail_z_mm']) for x in geo])
    bars(10,['found','missing'],[sum(int(x['found'])==n for x in obs) for n in (1,0)])
    ax[11].hist([int(x['used']) for x in obs],bins=np.arange(24)-.5)
    for p,name in zip(ax,['Triplets','Varied by hand x foot','Appearance groups','Active side (poses)','Lift (mm)','Support gap (mm)','Ankle shift Y (mm)','Rail second patch (mm)','Seat sides','Rail width vs height (mm)','YOLOX frames','DWPose usable / 22']):
        p.set_title(name,loc='left')
    fig.suptitle('Course 9D   /   Public inventory before family exclusion')
    fig.savefig(D/'quality/overview.png',dpi=120)
if __name__=='__main__':
    main()

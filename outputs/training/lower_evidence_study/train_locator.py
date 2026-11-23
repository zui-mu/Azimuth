"""Train the appearance locator on existing matched bench photographs."""
from copy import deepcopy
from time import perf_counter

import torch

from evidence_data import BENCH, HEIGHT, HERE, INITIAL, LIFT, crop_stack, digest, measurement, predictions, starting_locator
from direct_model import model_inputs, write
from azimuth.training.upper_body_study import loss_components

STEPS = 480


def run():
    start = perf_counter()
    runtime,_,_ = model_inputs()
    training = [crop_stack(runtime.body,path,"train") for path in (HEIGHT,BENCH)]
    val = crop_stack(runtime.body,HEIGHT,"val")
    images,xy,visible,framed = (torch.cat([getattr(d,key).flatten(0,1) for d in training])
                              for key in ("images","xy","visible","framed"))
    print("training photos",len(images),"validation photos",val.images.shape[0]*val.images.shape[1],flush=True)
    torch.manual_seed(61049)
    rng = torch.Generator().manual_seed(61064)
    locator = starting_locator().eval()
    original = measurement(val,predictions(locator,val))
    model = deepcopy(locator)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.004)
    history,selected = [],None
    path = HERE/"results/locator.pt"
    path.parent.mkdir(parents=True,exist_ok=True)
    for step in range(1,STEPS+1):
        ids = torch.randint(len(images),(16,),generator=rng)
        inputs = LIFT.normalize(images[ids])
        brightness = 1.+.12*(2*torch.rand((len(ids),1,1,1),generator=rng)-1)
        logits, confidence = model.train()((inputs*brightness).clamp(-1.,1.))
        heatmap,visibility = loss_components(logits,confidence,xy[ids],visible[ids],framed[ids])
        loss = heatmap + .20*visibility
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        if step%80==0:
            scored = measurement(val,predictions(model.eval(),val))
            entry = dict(step=step,loss=float(loss.detach()),metric=scored)
            history.append(entry)
            if selected is None or scored["ranking_mm"]<selected["metric"]["ranking_mm"]:
                selected = entry
                torch.save(model.state_dict(),path)
            print(step,scored["ranking_mm"],scored["knee"],scored["ankle"],flush=True)
    write(HERE/"results/locator_selection.json",dict(original=original,selected=selected,history=history,
          weight_sha256=digest(path),initial_sha256=digest(INITIAL),
          train_receipt=training[0].receipt|training[1].receipt,val_receipt=val.receipt,
          elapsed_seconds=perf_counter()-start))


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run()

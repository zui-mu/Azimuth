"""The frozen Round 2 six-part narrative parser and consistency rules."""
import re

FLOOR_KEYS = {"left_sole": "left_sole_floor", "right_sole": "right_sole_floor"}
RAISED = {"bench_top", "tabletop", "seat"}

PARTS=("pelvis","back","left_palm","right_palm","left_sole","right_sole")
SLOTS=PARTS+tuple(FLOOR_KEYS.values())
STATES={"contact","clearance","ambiguous","unknown"}
LOADS={"support","touch","unknown"}
VIS={"visible","ambiguous","occluded"}
SURFACES={"seat","bench_top","ground","tabletop","backrest","left_armrest","right_armrest",
          "armrest","left_thigh","right_thigh","thigh","unknown"}
DEFINITE={"contact","clearance"}

def normal(text):
    return re.sub(r"[\s-]+","_",text.strip().strip("*`").lower())

def blank(key):
    return dict(surface="ground" if key.endswith("_floor") else "unknown",
                state="unknown",load="unknown",visibility="ambiguous",reason="deterministic abstention")

def parse(transcript):
    rows={}
    parse_faults={k:[] for k in SLOTS}
    seen=set()
    skipped=[]
    if transcript is None:
        return rows,{k:["no transport-complete transcript"] for k in SLOTS}
    for i,line in enumerate(transcript.splitlines(),1):
        cleaned=re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)","",line).strip()
        fields=[field.strip() for field in re.split(r"\||\t+",cleaned.strip("|"))]
        if not fields or len(fields)==1:
            continue
        key=normal(fields[0])
        if key not in PARTS:
            skipped.append(i)
            continue
        error=parse_faults[key]
        if key in seen:
            error.append(f"duplicate keyed row at line {i}")
            rows.pop(key,None)
            rows.pop(FLOOR_KEYS.get(key),None)
            continue
        seen.add(key)
        if len(fields) not in (6,7) or (len(fields)==7 and key not in FLOOR_KEYS):
            error.append(f"wrong columns at line {i}")
            continue
        surface,state,load,visibility=map(normal,fields[1:5])
        reason=fields[5].strip()
        if (surface not in SURFACES or state not in STATES or load not in LOADS or
                visibility not in VIS or not reason):
            error.append(f"unknown label or missing reason at line {i}")
            continue
        rows[key]=dict(surface=surface,state=state,load=load,visibility=visibility,reason=reason)
        if len(fields)==7:
            floor_key=FLOOR_KEYS[key]
            floor_state=re.fullmatch(r"floor\s*=\s*(clearance|contact)",fields[6],flags=re.I)
            if not floor_state or surface not in RAISED:
                parse_faults[floor_key].append(f"invalid raised-surface floor field at line {i}")
            else:
                rows[floor_key]=dict(surface="ground",state=floor_state[1].lower(),load="unknown",
                                     visibility="visible",reason=reason)
    for key in PARTS:
        if key not in rows and not parse_faults[key]:
            parse_faults[key].append("missing primary row")
    return rows,parse_faults

def consistency(rows,parse_faults):
    errors={k:list(v) for k,v in parse_faults.items()}
    for key,row in rows.items():
        if row["state"]!="contact" and row["load"]!="unknown":
            errors[key].append("known load on noncontact")
        if row["state"] in DEFINITE and row["visibility"]!="visible":
            errors[key].append("definite state needs a visible interface")
        if row["state"]!="unknown" and row["surface"]=="unknown":
            errors[key].append("active relation needs named surface")
        if row["state"]=="unknown" and row["surface"]!="unknown" and not key.endswith("_floor"):
            errors[key].append("unknown primary state needs unknown surface")
    for primary,secondary in FLOOR_KEYS.items():
        if primary not in rows or secondary not in rows:
            continue
        top,floor=rows[primary],rows[secondary]
        if top["surface"] in RAISED and top["state"]==floor["state"]=="contact":
            errors[primary].append("same sole contacts raised top and floor")
            errors[secondary].append("same sole contacts raised top and floor")
    return errors

def normalize(transcript):
    """Preserve parsed rows and abstain on precisely the failed labels."""
    parsed, structural = parse(transcript)
    failed = consistency(parsed, structural)
    final = {key: (row if not failed[key] else blank(key)) for key, row in parsed.items()}
    for key in PARTS:
        final.setdefault(key, blank(key))
    errors = {key: problems for key, problems in failed.items() if problems}
    return {"parsed": parsed, "errors": errors, "final": final}

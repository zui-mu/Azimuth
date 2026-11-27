"""Combine compatible one-view observations and retain mutually exclusive branches."""
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path

from .sketch import SketchValidationError, load_sketch, validate_sketch


POSITIVE = {"touch", "support"}
DEFAULT_ALIASES = {
    "armrest": ("left_armrest", "right_armrest"),
    "thigh": ("left_thigh", "right_thigh"),
    "floor": ("ground",),
}


@dataclass(frozen=True)
class Interpretation:
    view: str
    hypothesis: str
    alternative: int
    contacts: tuple
    poses: tuple
    semantics: tuple
    ignored_contact_count: int

    def origin(self):
        return dict(view_id=self.view, hypothesis_id=self.hypothesis, alternative=self.alternative)


def _interpretations(record, aliases, limit):
    view = record["views"][0]["view_id"]
    results = []
    for hypothesis in record["hypotheses"]:
        choices = []
        ignored = 0
        for row in hypothesis["contacts"]:
            if (row["role"] == "unknown" or row["visibility"] == "occluded"
                    or not row["surface_candidates"] or row.get("confidence",1.) == 0):
                ignored += 1
                continue
            surfaces = sorted({target for cue in row["surface_candidates"]
                               for target in aliases.get(cue,(cue,))})
            parts = row["body_parts"]
            expanded = [dict(row,body_parts=[part],surface_candidates=[surface])
                        for part,surface in product(parts,surfaces)]
            both = row["visibility"] != "ambiguous" and len(surfaces)==1
            choices.append([tuple(expanded)] if both else [(edge,) for edge in expanded])
        for index, chosen in enumerate(product(*choices)):
            item = Interpretation(view,hypothesis["id"],index,
                tuple(edge for group in chosen for edge in group),
                tuple(hypothesis.get("pose_observations",())),
                tuple(row for row in hypothesis.get("limb_semantics",())
                      if row["visibility"]!="occluded" and row["state"]!="unknown"), ignored)
            if _conflicts(item,item):
                raise SketchValidationError(f"Incompatible rows within one hypothesis: {view}/{hypothesis['id']}")
            results.append(item)
            if len(results)>limit:
                raise SketchValidationError(f"View {view} exceeds the interpretation limit {limit}.")
    return results


def _claims(item):
    positive, clearance, semantics = {}, {}, {}
    for row in item.contacts:
        target = positive if row["role"] in POSITIVE else clearance
        target.setdefault(row["body_parts"][0],set()).add(row["surface_candidates"][0])
    for row in item.semantics:
        semantics.setdefault((row["segment"],row["attribute"]),set()).add(row["state"])
    return positive,clearance,semantics


def _conflicts(a,b):
    left,left_gap,left_pose = _claims(a)
    right,right_gap,right_pose = _claims(b)
    results = []
    parts = sorted(set(left)|set(right)|set(left_gap)|set(right_gap))
    for part in parts:
        p,q = left.get(part,set()),right.get(part,set())
        overlap = (p & right_gap.get(part,set())) | (q & left_gap.get(part,set()))
        if overlap:
            results.append(dict(kind="contact_vs_clearance",part=part,surfaces=sorted(overlap)))
        if p and q and p.isdisjoint(q):
            results.append(dict(kind="different_contact_surfaces",part=part,
                                left_surfaces=sorted(p),right_surfaces=sorted(q)))
        if ((p and "free" in right_pose.get((part,"usage"),()))
                or (q and "free" in left_pose.get((part,"usage"),()))):
            results.append(dict(kind="free_vs_contact",part=part,surfaces=sorted(p|q)))
    for key in sorted(left_pose.keys() & right_pose.keys()):
        states = left_pose[key] | right_pose[key]
        if len(states)>1:
            results.append(dict(kind="limb_semantic_conflict",segment=key[0],attribute=key[1],states=sorted(states)))
    return results


def _maximal_groups(neighbors,limit):
    groups = []

    def visit(group,eligible,visited):
        if not eligible and not visited:
            groups.append(tuple(sorted(group)))
            if len(groups)>limit:
                raise SketchValidationError(f"Routing exceeds {limit} mutually exclusive branches.")
            return
        pivot = max(eligible|visited,key=lambda idx:(len(eligible & neighbors[idx]),-idx))
        for idx in sorted(eligible-neighbors[pivot]):
            visit(group|{idx},eligible & neighbors[idx],visited & neighbors[idx])
            eligible.remove(idx)
            visited.add(idx)

    visit(set(),set(range(len(neighbors))),set())
    return sorted(groups)


def _assemble(items,branch_id):
    contacts = {}
    for item in items:
        for edge in item.contacts:
            key = (edge["body_parts"][0],edge["surface_candidates"][0],edge["role"]=="clearance")
            previous = contacts.get(key)
            # A support observation adds its declared load role to the same positive contact.
            if (previous is None or (edge["role"]=="support" and previous["role"]=="touch")
                    or (edge["role"]==previous["role"] and edge["visibility"]=="visible"
                        and previous["visibility"]!="visible")):
                contacts[key] = edge
    return dict(id=branch_id,contacts=list(contacts.values()),
                pose_observations=[row for item in items for row in item.poses],
                limb_semantics=[row for item in items for row in item.semantics])


def route_observations(records, *, surface_aliases=None, max_hypotheses=128):
    """Return a validated fused sketch and a provenance/contradiction receipt.

    Each input represents one view. Negatives are surface-specific unless a
    view explicitly marks the anatomical contact part as free. Only the
    semantic claims participate in cross-camera comparison.
    """
    if not records or max_hypotheses<1:
        raise SketchValidationError("Expected at least one observation and a positive hypothesis limit.")
    for record in records:
        validate_sketch(record)
        if record["record_kind"]!="image_observation" or len(record["views"])!=1:
            raise SketchValidationError("Routing inputs must be one-view image_observation records.")
    interaction = records[0]["interaction_id"]
    if any(record["interaction_id"]!=interaction for record in records):
        raise SketchValidationError("Cannot route observations from different interactions.")
    records = sorted(records,key=lambda rec:rec["views"][0]["view_id"])
    views = [record["views"][0] for record in records]
    if len({view["view_id"] for view in views})!=len(views):
        raise SketchValidationError("The same view cannot be provided twice.")
    aliases = {**DEFAULT_ALIASES,**(surface_aliases or {})}
    if any(not isinstance(values,(list,tuple)) or not values or
           any(not isinstance(value,str) for value in values) for values in aliases.values()):
        raise SketchValidationError("Surface aliases require nonempty arrays of semantic IDs.")
    items = [item for record in records for item in _interpretations(record,aliases,max_hypotheses)]
    neighbors = [set() for _ in items]
    conflicts = []
    for i,j in combinations(range(len(items)),2):
        a,b = items[i],items[j]
        if a.view==b.view:
            continue
        issues = _conflicts(a,b)
        if issues:
            conflicts.extend(dict(issue,left=a.origin(),right=b.origin()) for issue in issues)
        else:
            neighbors[i].add(j)
            neighbors[j].add(i)
    hypotheses,branches = [],[]
    for group in _maximal_groups(neighbors,max_hypotheses):
        selected = [items[index] for index in group]
        branch_id = f"route_{len(branches)+1:03}"
        hypotheses.append(_assemble(selected,branch_id))
        branches.append(dict(id=branch_id,view_ids=[item.view for item in selected],
                             origins=[item.origin() for item in selected],
                             ignored_contact_rows=sum(item.ignored_contact_count for item in selected)))
    source = "image" if any(record["source"]=="image" for record in records) else records[0]["source"]
    fused=deepcopy(dict(schema_version=1,record_kind="image_observation",interaction_id=interaction,
                        source=source,views=views,hypotheses=hypotheses))
    audit=dict(interaction_id=interaction,view_count=len(views),interpretation_count=len(items),
               branch_count=len(branches),branches=branches,conflicts=conflicts)
    return validate_sketch(fused),audit


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--input",nargs="+",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    observation,routing=route_observations([load_sketch(path) for path in args.input])
    args.out.mkdir(parents=True,exist_ok=False)
    for name,record in (("observation.json",observation),("routing.json",routing)):
        with (args.out/name).open("x",encoding="utf-8") as output:
            json.dump(record,output,ensure_ascii=False,indent=2,allow_nan=False)
            output.write("\n")


if __name__=="__main__":
    main()

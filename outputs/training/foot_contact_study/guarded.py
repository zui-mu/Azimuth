"""Prefer a fitted foot target, with a verified support fallback per reconstruction."""
from stable_fit import fit


def acceptable(checks):
    return checks['collision_free'] and checks['seat_supported']


def refine(runtime,pose,translation,tokens,asset,contact,target):
    proposals = (
        ('foot_guided',lambda:fit(runtime,pose,translation,tokens,asset,contact,height=target)),
        ('stable',lambda:fit(runtime,pose,translation,tokens,asset,contact)),
        ('legacy',lambda:runtime.refine(pose,translation,tokens,asset,contact)),
    )
    attempts = []
    for name,propose in proposals:
        p,t,check = propose()
        attempts.append(name)
        if acceptable(check) and (name!='foot_guided' or check.get('target_contact_reached') is True):
            return p,t,dict(**check,used=name,attempts=attempts)
    return p,t,dict(**check,used='unresolved',attempts=attempts)

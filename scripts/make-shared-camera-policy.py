#!/usr/bin/env python3
"""Choose the dominant supplied calibration deterministically, one vote per flight.

This selects an experimental common prior, never asserts that frequency proves
accuracy. Ambiguous ties and mixed capture dimensions fail explicitly.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    groups={};votes=Counter();flights={}
    for site in json.loads(args.suite.read_text())['sites']:
        for row in json.loads((Path(site['run'])/'rows.json').read_text()):
            camera=row['camera'];key=hashlib.sha256(json.dumps(camera,sort_keys=True).encode()).hexdigest()
            flight=row['flight']
            if flight in flights and flights[flight]!=key:
                raise ValueError('Conflicting camera metadata within one flight')
            if flight not in flights:
                votes[key]+=1;flights[flight]=key;groups[key]=camera
    if len({(c['width'],c['height']) for c in groups.values()})!=1:
        raise ValueError('Mixed capture modes need separate physical camera policy')
    ordered=votes.most_common()
    if len(ordered)>1 and ordered[0][1]==ordered[1][1]:
        raise ValueError('No dominant supplied calibration; resolve provenance first')
    key=ordered[0][0];c=groups[key];w,h=c['width'],c['height'];k,d=c['K'],c['D'];scale=max(w,h)
    prior=dict(projection_type='brown',width=w,height=h,focal_x=k[0][0]/scale,focal_y=k[1][1]/scale,
               c_x=(k[0][2]-(w-1)/2)/scale,c_y=(k[1][2]-(h-1)/2)/scale,
               **dict(zip(('k1','k2','p1','p2','k3'),d)))
    policy=dict(schema='scan-shared-camera-v1',prior=prior,
        active_parameters=['focal','cx','cy','k1','k2'],
        prior_sd=dict(focal=.02,principal_point=20/scale,k1=.03,k2=.1,p1=.003,p2=.003,k3=.2,k4=.1),
        provenance=dict(selection='Most common identical supplied K/D across listed same-camera flights; one vote per unique flight, ties rejected. Experimental prior, not truth.',
            calibration_votes=dict(votes),flight_groups=flights,chosen_camera_sha256=key,
            pixel_convention='OpenSfM raw pixel center (width-1)/2,(height-1)/2',
            limitation='Same physical camera identity is a required suite contract; dimensions alone cannot prove hardware identity.'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(policy,indent=2)+'\n')


if __name__=='__main__':
    main()

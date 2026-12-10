"""Fail closed before rendering a completed Massoz report. Standard library only."""
import hashlib
import json


def require_complete(root):
    def read(name):
        return json.loads((root/name).read_text(encoding='utf-8-sig'))
    completion=read('training_completion.json')
    verified=read('final_verification.json')
    people=completion.get('people',[])
    arms=completion.get('arms',[])
    if completion.get('state')!='completed' or len(people)!=13 or len(set(people))!=13:
        raise RuntimeError('Training has not completed for 13 distinct people')
    if set(arms)!={'CAM36','GEOMETRIC','AUTHORSEQ'} or len(arms)!=3:
        raise RuntimeError('Incomplete comparison arms')
    if (verified.get('passed') is not True or verified.get('completed_people')!=len(people)
            or verified.get('arms')!=len(arms) or verified.get('neural_checkpoint_replays')!=26):
        raise RuntimeError('Final verification is missing or incomplete')
    protocol_sha=hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()
    for person in people:
        for arm in arms:
            fold=read(f'folds/{arm}_{person}.json')
            if (fold.get('person')!=person or fold.get('arm')!=arm
                    or fold.get('protocol_sha256')!=protocol_sha):
                raise RuntimeError(f'Fold identity/protocol mismatch: {arm}/{person}')
    analysis=read('analysis.json')
    if {r['method'] for r in analysis['results']}!=set(arms):
        raise RuntimeError('Analysis does not contain all arms')
    if len({(r['n'],r['people']) for r in analysis['results']})!=1:
        raise RuntimeError('Arms were not summarized on the same cohort')
    return completion

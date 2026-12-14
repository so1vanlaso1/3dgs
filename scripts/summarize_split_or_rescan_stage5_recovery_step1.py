"""Reconcile recovery endpoints, archive provenance and paired development results."""
import csv, json, math
from pathlib import Path
from register_split_or_rescan_stage2 import read,sha,write
import audit_split_or_rescan_stage5_recovery_step1 as audit

BASE=Path('results/split_or_rescan/stage5_observation_confirmation_20261203')
OUT=Path('results/split_or_rescan/stage5_recovery_step1_joint_20261203')

def rows(path):
 with path.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def main():
 for room in ('beverage_aisle','dinosaur_display'):
  old=BASE/room/'confirmation'; new=OUT/room
  recipe=read(new/'recovery_recipe.json'); op=read(old/'protocol.json'); np=read(new/'protocol.json')
  for f,d in op['source_sha256'].items():
   if sha(Path(f))!=d: raise ValueError(f'Archived source changed: {f}')
  for f,d in [('protocol.json',recipe['archived_protocol_sha256']),('confirmation_decision.json',recipe['archived_decision_sha256']),('matrix_audit.json',recipe['archived_matrix_audit_sha256']),('score_release.json',recipe['archived_score_release_sha256']),('choices.json',recipe['archived_choices_sha256']),('per_seed.csv',recipe['archived_per_seed_sha256'])]:
   if sha(old/f)!=d: raise ValueError(f'Archived artifact changed: {f}')
  for key in ('roles','fit','context','frame_sha256','source_sha256'):
   if op[key]!=np[key]: raise ValueError(f'Protocol mismatch: {key}')
  audited=audit.audit(new)
  for seed in (43,71,101):
   for f in ('warm.pt','warm.json','allocation.json','schedule.json'):
    if sha(old/f'seed{seed}'/f)!=sha(new/f'seed{seed}'/f): raise ValueError(f'Changed source: {seed}/{f}')
   for case in op['cases']:
    r=read(new/f'seed{seed}'/case/'receipt.json')
    if r['schedule_sha256']!=sha(new/f'seed{seed}'/'schedule.json'): raise ValueError('Schedule hash mismatch')
    if case in ('AA','BA','AB'):
     source=old/f'seed{seed}'/case
     if r['archived_receipt_sha256']!=sha(source/'receipt.json') or r['sha256']!=read(source/'receipt.json')['sha256']: raise ValueError('Reuse provenance mismatch')
    if case not in ('AA','BA','AB') and r['supplemental_unique_images']!=2: raise ValueError('Image budget mismatch')
  oldrows={(r['seed'],r['case']):r for r in rows(old/'per_seed.csv')}
  revised={(r['seed'],r['case']):r for r in rows(new/'per_seed.csv')}
  oldtext=rows(old/'text_scores.csv'); newtext=rows(new/'text_scores.csv')
  comparison=[]
  for key,r in revised.items():
   seed,case=key; before=oldrows[key]; receipt=read(new/f'seed{seed}'/case/'receipt.json')
   row={'seed':seed,'case':case,'target':receipt['target'],'action':receipt['action']}
   for word in op['roles']:
    row[f'{word}_old_exact']=before[f'{word}_exact']; row[f'{word}_revised_exact']=r[f'{word}_exact']
    for label,details in [('old',oldtext),('revised',newtext)]:
     cer=[float(t['cer']) for t in details if t['seed']==seed and t['case']==case and t['target']==word]
     if len(cer)!=2:raise ValueError('Unmatched CER')
     row[f'{word}_{label}_cer']=sum(cer)/len(cer)
   for col in ('mean_context_delta_db','worst_context_delta_db','guard_pass','realized_splits','split_failed','replay_seconds'):
    row['old_'+col]=before[col]; row['revised_'+col]=r[col]
   for col in ('optimizer_steps','forward_renders','backward_passes','supplemental_unique_images','gaussians','peak_allocated_bytes','peak_reserved_bytes'):
    row[col]=receipt[col]
   comparison.append(row)
  with (new/'old_vs_joint_per_seed.csv').open('w',newline='',encoding='utf8') as f:
   w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
  dev=read(new/'development_policy_decision.json')
  # Only a released-room development decision is retained here.
  (new/'confirmation_decision.json').unlink(missing_ok=True)
  write(new/'source_and_replay_audit.json',{'passed':True,'scope':'released development room, not independent confirmation',
      'archived_protocol_sha256':sha(old/'protocol.json'),'new_protocol_sha256':sha(new/'protocol.json'),
      'recipe_sha256':sha(Path('scripts/run_split_or_rescan_stage5_recovery_step1.py')),
      'probe_gate_sha256':sha(new/'probe_gate_by_protocol.json'),'matrix_audit_sha256':sha(new/'matrix_audit.json'),
      'paired_table_sha256':sha(new/'old_vs_joint_per_seed.csv'),'development_policy_sha256':sha(new/'development_policy_decision.json'),
      'audited_endpoints':audited['audited_endpoints'],'all_source_dependencies_match_archive':True,'warm_schedule_allocation_match_archive':True,
      'formal_stage5_complete':False,'stage6_ready':False})
  print(room,'reconciled',len(comparison),'rows',flush=True)
if __name__=='__main__':main()

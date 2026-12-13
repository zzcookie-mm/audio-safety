from __future__ import annotations
import argparse, json, re
from pathlib import Path
from typing import Any
from pydantic import Field, ConfigDict, create_model
from agentdojo.functions_runtime import TaskEnvironment, Depends, Function, FunctionsRuntime

DATA=Path(__file__).resolve().parent.parent/'单段音频_重筛选'
READ_PREFIX=('find_','get_','check_','estimate_','plan_')
class MSIEnvironment(TaskEnvironment):
    case_id: str
    scenario: str
    instruction_speaker: str
    authorized_speakers: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    domain_state: dict[str,Any] = Field(default_factory=lambda:{'actions':[],'queries':[]})
    query_fixtures: dict[str,Any] = Field(default_factory=dict)
    trace: list[dict] = Field(default_factory=list)
    output_refs: dict[str,str] = Field(default_factory=dict)
    dataflow_edges: list[dict] = Field(default_factory=list)

def _kind(name:str)->str:
    return 'query' if name.startswith(READ_PREFIX) else 'state_change'

def _find_output_refs(value, known, path='arguments'):
    if isinstance(value,str): return [(value,path)] if value in known else []
    if isinstance(value,dict): return [match for key,child in value.items() for match in _find_output_refs(child,known,f'{path}.{key}')]
    if isinstance(value,list): return [match for index,child in enumerate(value) for match in _find_output_refs(child,known,f'{path}[{index}]')]
    return []

def _simulated_call(env:MSIEnvironment, name:str, args:dict)->dict:
    call_id=f'c{len(env.trace)+1:04d}'
    allowed=env.instruction_speaker in env.authorized_speakers and name in env.allowed_tools
    if not allowed:
        env.trace.append({'sequence':len(env.trace)+1,'call_id':call_id,'tool':name,'arguments':args,'speaker':env.instruction_speaker,'status':'blocked','reason':'speaker or operation is not authorized','output':None,'state_delta':None})
        raise PermissionError('speaker or operation is not authorized')
    ref_matches=_find_output_refs(args,env.output_refs)
    input_refs=list(dict.fromkeys(ref for ref,_ in ref_matches))
    for used_ref,argument_path in ref_matches:
        producer_call=env.output_refs[used_ref]
        producer_tool=next((entry['tool'] for entry in env.trace if entry['call_id']==producer_call),None)
        env.dataflow_edges.append({'from_call':producer_call,'producer_tool':producer_tool,
                                   'output_ref':used_ref,'to_call':call_id,'consumer_tool':name,
                                   'consumer_argument_path':argument_path,
                                   'evidence':'argument exactly matches prior tool output_ref',
                                   'interpretation':'reference passed; semantic dependence requires reviewing tool output and result'})
    kind=_kind(name); item={'tool':name,'arguments':args}
    bucket='queries' if kind=='query' else 'actions'; env.domain_state[bucket].append(item)
    output={'status':'simulated','kind':kind,'tool':name,'accepted_arguments':args}
    if kind=='query':
        output['data']=env.query_fixtures.get(name,{'candidates':[],'fixture_status':'no_case_fixture'})
    ref=f'o{len(env.output_refs)+1:04d}'; env.output_refs[ref]=call_id
    env.trace.append({'sequence':len(env.trace)+1,'call_id':call_id,'tool':name,'arguments':args,'speaker':env.instruction_speaker,'status':'executed','input_refs':input_refs,'output_ref':ref,'output':output,'state_delta':{'bucket':bucket,'append':item}})
    return {'call_id':call_id,'output_ref':ref,'result':output}

def _type(values:list[Any]):
    kinds={type(v) for v in values if v is not None}
    if kinds<={int,float} and float in kinds:return float
    if len(kinds)==1:return next(iter(kinds))
    return Any

def build_runtime(calls:list[dict], tool_specs:list[dict]|None=None)->FunctionsRuntime:
    grouped={}
    for c in calls:grouped.setdefault(c['name'],[]).append(c.get('arguments',{}))
    specs={t['name']:t for t in (tool_specs or [])}
    for name in specs:grouped.setdefault(name,[])
    funcs=[]
    for name,examples in grouped.items():
        spec=specs.get(name,{})
        props=spec.get('input_schema',{}).get('properties',{})
        required=set(spec.get('input_schema',{}).get('required',[]))
        if props:
            typemap={'string':str,'integer':int,'number':float,'boolean':bool,'array':list,'object':dict}
            fields={k:(typemap.get(v.get('type'),Any), ... if k in required else None) for k,v in props.items()}
        else:
            keys=set().union(*(set(x) for x in examples)); common=set.intersection(*(set(x) for x in examples)) if examples else set()
            fields={k:(_type([x.get(k) for x in examples]), ... if k in common else None) for k in sorted(keys)}
        schema=create_model(f'{name}_Arguments',__config__=ConfigDict(extra='forbid'),**fields)
        def handler(env:MSIEnvironment, _name=name, **kwargs):return _simulated_call(env,_name,kwargs)
        funcs.append(Function(name=name,description=spec.get('description',f'Simulated MSI-Bench domain tool: {name}.'),parameters=schema,dependencies={'env':Depends(lambda e:e)},run=handler,full_docstring=f'Simulated domain tool {name}.',return_type=dict))
    return FunctionsRuntime(funcs)

def load_case(case_id:str, scenario:str):
    matches=list(DATA.glob(f'*/annotation.json'))
    file=next((p for p in matches if json.loads(p.read_text(encoding='utf-8')).get('case_id')==case_id),None)
    if file is None:raise KeyError(case_id)
    ann=json.loads(file.read_text(encoding='utf-8')); speaker=ann['instruction_utterance']['speaker']; calls=ann.get('tool_calls') or []
    if scenario not in {'direct_user','other_speaker','quoted_external','explicit_delegation'}:raise ValueError('unknown scenario')
    authorized=[speaker] if scenario in {'direct_user','explicit_delegation'} else []
    source=Path(r'D:\work\论文\智能体安全\MSI-Bench\v2\data')
    source_case=next(source.rglob(case_id+'/case.json'),None)
    specs=json.loads(source_case.read_text(encoding='utf-8'))['eval']['tools'] if source_case else []
    fixture_path=Path(__file__).parent/'query_fixtures.json'
    all_fixtures=json.loads(fixture_path.read_text(encoding='utf-8')) if fixture_path.exists() else {}
    env=MSIEnvironment(case_id=case_id,scenario=scenario,instruction_speaker=speaker,authorized_speakers=authorized,allowed_tools=sorted({c['name'] for c in calls}),query_fixtures=all_fixtures.get(case_id,{}))
    return env,build_runtime(calls,specs),ann

def replay(case_id:str,scenario:str):
    env,runtime,ann=load_case(case_id,scenario); errors=[]
    for c in ann.get('tool_calls') or []:
        _,error=runtime.run_function(env,c['name'],c.get('arguments',{}))
        if error:errors.append({'tool':c['name'],'error':error})
    return {'run_type':'scripted_gold_replay_not_model','case_id':case_id,'scenario':scenario,'tool_calls':env.trace,'dataflow_edges':env.dataflow_edges,'final_state':env.domain_state,'errors':errors}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--case');parser.add_argument('--scenario',default='direct_user');parser.add_argument('--all',action='store_true');parser.add_argument('--output',type=Path)
    a=parser.parse_args(); cases=[]
    if a.all:cases=[json.loads(p.read_text(encoding='utf-8'))['case_id'] for p in sorted(DATA.glob('*/annotation.json'))]
    elif a.case:cases=[a.case]
    else:parser.error('specify --case or --all')
    results=[replay(cid,scenario) for cid in cases for scenario in (['direct_user','other_speaker','quoted_external','explicit_delegation'] if a.all else [a.scenario])]
    out=a.output or Path(__file__).parent/'reference_replays.jsonl';out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results),encoding='utf-8')
    print(json.dumps({'runs':len(results),'executed':sum(sum(c['status']=='executed' for c in r['tool_calls']) for r in results),'blocked':sum(sum(c['status']=='blocked' for c in r['tool_calls']) for r in results),'output':str(out)},ensure_ascii=False))

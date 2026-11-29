"""Run from the private workspace that contains the public repository and source files."""
from pathlib import Path
from collections import Counter
import json
import re
import mimetypes
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import build_design_matrices

out = Path(__file__).resolve().parent
public = out.parent
root = Path.cwd()
def read(pattern):
    files = list(root.glob(pattern))
    assert len(files) == 1, files
    return pd.read_csv(files[0], dtype=str, keep_default_na=False)

def save(rows, name):
    pd.DataFrame(rows).to_csv(out / (name + '.csv'), index=False, encoding='utf-8-sig')

domains = dict(safety_mobility='space_safety', relationship_contact='space_relationship',
               economic='space_economic', work_study='space_work', care_parenting='space_care',
               online='space_online', sexual_autonomy='space_sexual')
a,b = [read(f'ICC_재산출*/코더{coder}/제출/코딩_long.csv') for coder in 'AB']
agreement = []
for level in ['dyad','event']:
    for domain in domains:
        counts = Counter()
        for doc, suffix, events in [('C001','001',[(1,1),(2,2),(3,3)]),('C002','002',[(1,2)])]:
            pairs = [(None,None)] if level == 'dyad' else events
            for an,bn in pairs:
                vals = []
                for frame, rid, eid in [(a,'D1V1',f'E{an}' if an else ''),
                        (b,f'B:{doc}:R{suffix}',f'B:{doc}:E{bn:03}' if bn else '')]:
                    x=frame.loc[frame.document_id.eq(doc)&frame.local_relation_id.eq(rid)&
                          frame.local_event_id.eq(eid)&frame.variable.eq(f'{level}_life_{domain}')]
                    assert len(x)==1,(doc,rid,eid,domain)
                    row=x.iloc[0]
                    vals.append(row.value if row.value in ('0','1') and row.decision_status!='판정불가' else '9')
                counts[''.join(vals)]+=1
        binary=sum(counts[i] for i in ['00','01','10','11'])
        posden=2*counts['11']+counts['01']+counts['10']
        agreement.append(dict(level=level,domain=domain,n=counts.total(),known_pairs=binary,
            **{'n'+k:counts[k] for k in ['00','01','10','11','09','90','19','91','99']},
            agreement_3state=sum(counts[k] for k in ['00','11','99'])/counts.total(),
            agreement_binary=(counts['00']+counts['11'])/binary if binary else None,
            positive_agreement=2*counts['11']/posden if posden else None))
save(agreement,'01_agreement')

reg=read('ipv-judgment-coding/data/01_판결문번호대장.csv')
roster=read('관계분리*/완료본*기존근거종결/통합_관계쌍_783.csv')
queue=read('IPV_621_통합재코딩*/승인10기준*/대상366.csv')
src='행동공간_1881행_20261129/확정본_세기준/'
w=read(src+'통합_1881기록행.csv')
c=read(src+'셀별_통합.csv')
e=c[c.main_include.eq('1')&c.ipv.eq('해당')&c.evidence_level.eq('법원 인정')].copy()
e['rid']=e.analysis_relation_id
base=pd.read_csv(public/'02_행동공간_분석자료.csv').set_index('relation_id')
cl=pd.read_csv(next(public.glob('16_*.csv')))
assert set(base.index)==set(e.rid)==set(cl.loc[cl.k.eq(4),'relation_id'])
assert set(w.관계쌍ID)-set(queue.관계쌍ID)=={'ADD192:A-B'} and set(queue.관계쌍ID)<=set(w.관계쌍ID)
flow=[]
def stage(label, docs, rel=None, rows=None):
    flow.append(dict(stage=label,documents=len(set(docs)),relationships=len(set(rel)) if rel is not None else None,records=rows))
stage('판결문 대장',reg.문서ID)
stage('관계대장',roster.문서ID,roster.단위ID)
stage('기존 재검토 대상',queue.문서ID,queue.관계쌍ID)
stage('행동공간 재코딩',w.문서ID,w.관계쌍ID,len(w))
stage('법원 인정·IPV·주분석',e.document_id,e.rid,e.latest_event_id.nunique())
for label,idx in [('범위 밖 전체',~roster.단위ID.isin(w.관계쌍ID)),('범위 밖 IPV',~roster.단위ID.isin(w.관계쌍ID)&pd.to_numeric(roster.is_ipv).eq(1))]:
    part=roster[idx];stage(label,part.문서ID,part.단위ID)
    if label.endswith('IPV'):
        part=part[pd.to_numeric(part.n_events_total).gt(0)];stage(label+' 중 기존 사건수 양수',part.문서ID,part.단위ID)
save(flow,'02_flow')
oldfile=Path('D:/2026/SCI/data/판결문/판결문_최신데이터_코드북_통합본_20260530.xlsx')
mimetypes.MimeTypes.read_windows_registry=lambda *args:None
old=pd.read_excel(oldfile,sheet_name='latest_integrated_data',usecols=['court','case_no','judgment_date'])
def keys(df):
    res=df.copy()
    res.columns=['court','no','date']
    res['court']=res.court.astype('string').str.replace(r'\s+','',regex=True)
    res['no']=res.no.astype('string').str.replace(r'\s+','',regex=True)
    res['date']=pd.to_datetime(res.date,format='mixed',errors='coerce')
    return res
oldset=set(keys(old[['court','case_no','judgment_date']]).dropna().itertuples(index=False,name=None))
overlap=[]
for label,sub in [('문서대장',reg),('논문2',reg[reg.문서ID.isin(e.document_id)])]:
    k=keys(sub[['법원','대표사건번호','선고일']])
    late=k.date.gt('2026-03-31')
    overlap.append(dict(sample=label,documents=len(k),central_workbook_exact_matches=sum(i in oldset for i in k.itertuples(index=False,name=None)),
        judgments_after_prior_collection=int(late.sum()),undated=int(k.date.isna().sum()),possible_prior785_upper=int((~late).sum())))
save(overlap,'03_prior_overlap')

# Historical overlap audit. Remap one-to-many source links and verify the specific action of each positive match.
arch=read('행동공간_기존값재검토*/완료본_20261129/동일행위_근거중첩_확인사례.csv')
raw=w.set_index('통합사건ID')
assert raw.index.is_unique
act=raw.행위내역.map(lambda v:' / '.join(str(a.get('행동','')) for a in json.loads(v or '[]')))
e['act']=e.latest_event_id.map(act)
historic=set()
for h in arch.itertuples():
    ids=raw.index[raw.relationship_source_event_ids.str.split(';').map(lambda links:h.archived_event_id in links)]
    historic.update(e.index[e.latest_event_id.isin(ids)&e.domain.eq(h.domain)&e.value.eq('1')])
assert set(e.loc[list(historic),'latest_event_id'])=={'C118:A-B:R10E001','C118:A-B:R10E012','C118:A-B:R10E016','C245:A-B:R10E001'}
# Broader deliberate stress test, flag co-documentation regardless of exposure status.
# Co-occurrence is not proof of identical evidence. Never interpret a masked outcome as zero.
screens={
'safety_mobility':r'붙잡|가로막|감금|제압|포박|결박|출입.*차단|강제.*이동|막아|끌고|추격|못 나가|나가지 못',
'relationship_contact':r'문자|메시지|메세지|전화|카톡|카카오|발신|보이스톡|DM|연락|제3자|아버지|어머니|지인|친구',
'online':r'휴대전|휴대폰|계정|로그인|게시|삭제|접속|온라인|사진|캡처|메시지|SNS',
'sexual_autonomy':r'촬영|녹화|사진|영상|전송|반포|유포|재저장|복제',
'economic':r'송금|이체|메시지|전화|계좌|모바일',
'work_study':r'학교.*찾아|직장.*찾아|직장.*전송|동료|상사|메시지|문자',
'care_parenting':r'자녀|양육|아이|돌봄|어린이집'}
candidate=e.apply(lambda r:r.value=='1' and bool(re.search(screens[r.domain],r.act,re.I)),axis=1)
single=e.latest_event_id.map(raw.행위내역.map(lambda x:len(json.loads(x or '[]')))).eq(1)
explicit=set(historic)
for domain,exposure,pattern in [
        ('sexual_autonomy','digital_any',r'비동의.*촬영|동의 없는 신체 촬영|불법 촬영물 복제|새 휴대전화에 재저장'),
        ('safety_mobility','has_physical_force',r'양손으로 어깨·팔목 잡아 제압|재결합 요구하며 붙잡음'),
        ('relationship_contact','digital_any',r'거절 후 내용 미상 문자|재결합 요구 메시지|직장 전화로 차단 해제 위협|영상 전송하며 재교제 요구'),
        ('relationship_contact','third_party_control_route',r'모친을 통한 파트너 대상 연락')]:
    matches=single & e.domain.eq(domain) & e.value.eq('1') & e.rid.map(base[exposure]).eq(1) & e.act.str.contains(pattern)
    explicit.update(e.index[matches])
flags={'주분석':set(),'확인 중복 제외':historic,'단일 행동 명시 사례 포함 제외':explicit,
       '동일 기록 후보까지 제외':explicit|set(e.index[candidate])}
pred=['physical','technology','third']
cov=base[['group','has_physical_force','digital_any','third_party_control_route']].copy()
cov.columns=['group']+pred
cov['log_records']=np.log1p(e.groupby('rid').latest_event_id.nunique())
results=[];impact=[]
for model,idx in flags.items():
    data=e.copy()
    data.loc[list(idx),'value']='9'
    def relation_value(s):
        return 1 if s.eq('1').any() else 0 if s.eq('0').all() else np.nan
    wide=data.groupby(['rid','domain']).value.agg(relation_value).unstack().rename(columns=domains)
    if model=='주분석':
        for col in domains.values():
            assert np.allclose(wide[col].reindex(base.index),base[col],equal_nan=True)
    for domain,col in domains.items():
        hit=e.loc[list(idx)]
        impact.append(dict(model=model,domain=domain,masked_event_cells=hit.domain.eq(domain).sum(),
            positive_relations=wide[col].eq(1).sum(),unknown_relations=wide[col].isna().sum(),
            lost_positive=int(base[col].eq(1).sum()-wide[col].eq(1).sum())))
    wide.index.name='relation_id'
    data=cov.join(wide).reset_index().melt(id_vars=['relation_id','group','log_records']+pred,
        value_vars=list(domains.values()),var_name='domain',value_name='restricted').dropna()
    for spec in ['7영역 공통','3영역 상호작용']:
        m=data if spec.startswith('7') else data[data.domain.isin(list(domains.values())[:3])]
        formula='restricted ~ C(domain) + physical + technology + third + log_records' if spec.startswith('7') else 'restricted ~ C(domain)*(physical + technology + third) + log_records'
        fit=smf.gee(formula,groups='group',data=m,family=sm.families.Binomial(),cov_struct=sm.cov_struct.Exchangeable()).fit(maxiter=200)
        assert fit.converged
        for dom in (['공통'] if spec.startswith('7') else list(domains.values())[:3]):
            for exposure in pred:
                z=pd.DataFrame(dict(domain=[m.domain.iloc[0] if dom=='공통' else dom]*2,log_records=[0,0],**{x:[0,0] for x in pred}))
                z.loc[1,exposure]=1
                design=build_design_matrices([fit.model.data.design_info],z)[0]
                contrast=fit.t_test(np.asarray(design[1]-design[0]).ravel())
                coef=float(np.asarray(contrast.effect).item())
                lo,hi=np.asarray(contrast.conf_int()).ravel()
                results.append(dict(model=model,spec=spec,domain=dom,exposure=exposure,OR=np.exp(coef),low=np.exp(lo),high=np.exp(hi),
                    p=float(np.asarray(contrast.pvalue).item()),documents=m.group.nunique(),relationships=m.relation_id.nunique(),observations=len(m)))
save(results,'04_overlap_GEE');save(impact,'05_overlap_impact')


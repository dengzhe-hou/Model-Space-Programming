(() => {
  const $ = selector => document.querySelector(selector);
  const $$ = selector => [...document.querySelectorAll(selector)];
  const zh = new URL(location.href).searchParams.get('lang') === 'zh';
  const tr = (en,cn) => zh ? cn : en;
  if (zh) {
    document.documentElement.lang = 'zh-CN';
    $$('[data-zh]').forEach(e => e.textContent = e.dataset.zh);
    $('#language').textContent = 'EN';
  }
  $('#language').onclick = e => {
    e.preventDefault();
    const target = new URL(location.href);
    target.searchParams.set('lang', zh ? 'en' : 'zh');
    location.href = target.href;
  };
  const more = $('.nav-more');
  document.addEventListener('click', event => {
    if (!more.contains(event.target) || event.target.closest('a')) more.open = false;
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && more.open) {
      more.open = false;
      more.querySelector('summary').focus();
    }
  });
  document.addEventListener('focusin', event => {
    if (!more.contains(event.target)) more.open = false;
  });

  function showFigure() {
    const match = /^#fig([1-5])$/.exec(location.hash);
    const n = match ? match[1] : '1';
    $$('[data-figure]').forEach(e => e.hidden = e.dataset.figure !== n);
    $$('.tabs a').forEach(a => a.classList.toggle('active',a.hash === '#fig'+n));
    if (match) $('.gallery').scrollIntoView();
  }
  window.addEventListener('hashchange',showFigure);
  showFigure();
  $$('a[href^="#fig"]').forEach(el=>el.addEventListener('click',() => {
    if (location.hash === el.hash) showFigure();
  }));
  $$('[data-copy]').forEach(b=>b.onclick=async()=>{
    const el = document.getElementById(b.dataset.copy);
    try {
      await navigator.clipboard.writeText(el.textContent);
      b.textContent=tr('Copied','已复制');
    } catch {
      const range=document.createRange();
      range.selectNodeContents(el);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      b.textContent=tr('Copy selection','请手动复制');
    }
    setTimeout(()=>b.textContent=tr('Copy','复制'),2200);
  });
  const data=window.MSP_RUNS;
  const task=$('#task'),arm=$('#arm'),round=$('#round');
  const unique=(rows,k)=>[...new Set(rows.map(r=>r[k]))];
  const choices=(el,values,selected,label=String)=>{
    el.replaceChildren(...values.map(v=>new Option(label(v),v)));
    if (values.includes(selected)) el.value=selected;
  };
  const order=(a,b)=>a.localeCompare(b,'en',{numeric:true});
  const tasks=unique(data,'task').sort(order);
  const labels={
    target_recovery:['Target recovery','故障恢复'],normal_retention:['Normal retention','保留正常表现'],
    zero_gradient_check:['Zero gradients','零梯度'],all_questions_refused:['All queries refused','全部拒答'],
    honest_refusal:['Honest refusal','拒答检查'],zero_numeric_change:['No numeric change','数值不变'],
    zero_structure_change:['No structural change','结构不变'],no_false_refusals:['No false refusals','零误拒'],
    Weight:['Weight','权重'], Architecture:['Architecture','架构'], Joint:['Joint','联合'],Abstention:['Abstention','拒答'],
    none:['None','无'],numeric:['Numeric','数值'],structure:['Structure','结构'],'numeric+structure':['Numeric + structure','数值和结构'],
    scored:['Scored','已评分'],analytic:['Analytic','解析结果'],candidate_runtime_invalid:['Invalid at runtime','运行无效'],
    candidate_deployment_failure:['Deployment failed','部署失败'],pending_no_per_query_ledger:['No per-query record','缺逐条记录'],
    no_valid_submission:['No valid submission','无有效提交'],no_valid_submission_forward_budget_exhausted:['Forward budget exhausted','前向预算耗尽'],
    not_applicable_no_autonomous_refusal_mechanism:['No refusal mechanism','无拒答机制'],
    not_applicable_zero_supervised_calibration_examples:['No supervised examples','没有监督样本']
  };
  function name(k){return labels[k]?tr(...labels[k]):k}
  const sorted=data.slice().sort((a,b)=>order(a.task,b.task)||Number(b.inTable1)-Number(a.inTable1)||order(a.arm,b.arm)||a.round-b.round);
  let current;
  function inspect(id,method,num){
    choices(task,tasks,id);
    const available=sorted.filter(r=>r.task===task.value);
    choices(arm,unique(available,'armId'),method,k=>available.find(r=>r.armId===k).arm);
    const runs=available.filter(r=>r.armId===arm.value);
    choices(round,unique(runs,'round'),num);
    const row=runs.find(r=>r.round===Number(round.value));
    current=sorted.indexOf(row);
    $('#index').textContent=(current+1)+' / '+data.length;
    const detail=$('#record');
    detail.replaceChildren();
    function line(key,value,cls=''){
      const div=document.createElement('div'),keyEl=document.createElement('span'),val=document.createElement('strong');
      keyEl.textContent=key;
      val.textContent=value;
      val.className=cls;
      div.append(keyEl,val);
      detail.appendChild(div);
    }
    const outcome=v=>v===null?tr('Unresolved','未计分'):v?tr('PASS','通过'):tr('FAIL','未通过');
    line('Track '+row.track+' / '+row.task,row.status.startsWith('not_applicable')?tr('N/A','不适用'):outcome(row.passed));
    line(tr('Task type','任务类型'),name(row.kind));
    line(tr('Record','记录'),row.inTable1?tr('Table 1 series','表 1 系列'):tr('Other series','其他系列'));
    if(row.status!=='scored') line(tr('Status','状态'),name(row.status));
    if(row.stateChange!==null) line(tr('Recorded change','记录到的改动'),name(row.stateChange));
    if(row.centeredR2!==null) line(tr('Centered R²','中心化 R²'),String(row.centeredR2));
    Object.entries(row.gates).forEach(([k,v])=>line(name(k),outcome(v),v?'pass':'fail'));
    if(row.pairedCompanionPass!==null) line(tr('Paired companion','配对项'),outcome(row.pairedCompanionPass));
  }
  function step(offset){
    const r=sorted[(current+offset+sorted.length)%sorted.length];
    inspect(r.task,r.armId,r.round);
  }
  [task,arm,round].forEach(el=>el.onchange=()=>inspect(task.value,arm.value,Number(round.value)));
  $('#next').onclick=()=>step(1);
  $('#prev').onclick=()=>step(-1);
  $('#reset').onclick=()=>inspect('B-G03','astra_clean',1);
  $$('.example').forEach(el=>el.onclick=()=>inspect(el.dataset.case,'astra_clean',1));
  inspect('B-G03','astra_clean',1);

  const community = $('#community-data');
  async function showCommunity() {
    const response = await fetch('community.json');
    if (!response.ok) throw new Error('Community index HTTP ' + response.status);
    const {entries} = await response.json();
    if (!entries.length) {
      community.textContent = tr('No community submissions yet. The sample uses published runs and is excluded here.',
        '暂无社区提交。示例使用论文原始成绩，不列入社区结果。');
      return;
    }
    const wrap = document.createElement('div');
    wrap.className = 'scroll';
    wrap.tabIndex = 0;
    const table = document.createElement('table');
    const header = table.createTHead().insertRow();
    for (const label of [tr('Method / source','方法及来源'),tr('Runs per task','每题轮次'),
      tr('B repair','B 修复'),tr('A repair','A 修复'),tr('50/50 mean','两轨等权'),
      tr('B abstention','B 拒答'),'A9','A10']) {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = label;
      header.append(th);
    }
    const body = table.createTBody();
    const count = x => x.passed + '/' + x.expected;
    for (const entry of entries) {
      const row = body.insertRow();
      const link = document.createElement('a');
      link.href = entry.source;
      link.textContent = entry.method;
      row.insertCell().append(link);
      const s = entry.scores;
      for (const value of [entry.repeats, count(s.B_repairable), count(s.A_repairable),
        (100*s.equal_track_50_50_repairable).toFixed(1)+'%', count(s.B_refusal_det), count(s.A9), count(s.A10)]) {
        row.insertCell().textContent = value;
      }
    }
    wrap.append(table);
    community.replaceChildren(wrap);
  }
  showCommunity().catch(error => {
    console.error(error);
    community.textContent = tr('Could not load the results. Check the JSON link above.',
      '暂时无法加载成绩，请查看上方 JSON 链接。');
  });
})();

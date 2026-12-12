export default function({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector('#members');
  const checked = new Set(data.checked);
  const previousScroll = root.querySelector('section')?.scrollTop || 0;
  root.innerHTML = `<style>
    #members{background:white;border:1px solid #dfe4ec;border-radius:8px;overflow:hidden;color:#111827;font:13px Arial,sans-serif}
    header{font-size:14px;font-weight:700;padding:13px 14px}section{overflow:auto;max-height:435px}
    table{border-collapse:separate;border-spacing:0;width:100%;min-width:930px;table-layout:fixed;text-align:left}
    th,td{height:32px;padding:0 5px;white-space:nowrap;border-top:1px solid #e3e7ee;overflow:hidden;text-overflow:ellipsis}
    th{position:sticky;top:0;background:#f8f9fc;color:#374151;font-size:12px;z-index:1}
    input{accent-color:#316fea;vertical-align:middle;width:14px;height:14px;cursor:pointer}
    tr:has(td input:checked),tbody tr:hover{background:#eff5ff}i{display:inline-block;width:73%;height:7px;border-radius:6px;margin-right:8px;background:linear-gradient(90deg,#3b77ee var(--risk),#e9ecf1 var(--risk));vertical-align:middle}
    span{font-size:11px;border:1px solid #dce2ea;border-radius:8px;background:#f7f8fa;padding:2px 7px;color:#556170}
    .high{color:#b83431;background:#fff0ef;border-color:#facdca}.mid{color:#965100;background:#fff8e4;border-color:#f8df9c}.low{color:#137544;background:#ebfff1;border-color:#b4ebcb}
  </style><header>이탈 위험 회원 목록 (${data.count.toLocaleString()}명)</header><section><table><thead><tr><th style="width:3%"><input type="checkbox" aria-label="현재 페이지 전체 선택"></th><th style="width:14%">회원(msno)</th><th style="width:18%">이탈 확률</th><th style="width:6%">위험도</th><th style="width:7%">미청취 경과</th><th style="width:8%">최근 청취량</th><th style="width:7%">요금제</th><th>추천 대책</th><th style="width:11%">조치 상태</th></tr></thead><tbody></tbody></table></section>`;
  const body = root.querySelector('tbody');
  const all = root.querySelector('input');
  const boxes = data.rows.map((values, index) => {
    const row = body.insertRow();
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.setAttribute('aria-label', values[0] + ' 선택');
    box.checked = checked.has(data.start + index);
    row.insertCell().append(box);
    values.forEach((value, column) => {
      const cell = row.insertCell();
      if (column === 1) {
        const bar = document.createElement('i');
        bar.style.setProperty('--risk', `${value*100}%`);
        cell.append(bar, `${Math.round(value*100)}%`);
      } else if (column === 2 || column === 7) {
        const badge = document.createElement('span');
        badge.className = ({고위험:'high',중위험:'mid',저위험:'low'})[value] || '';
        badge.textContent = value;
        cell.append(badge);
      } else cell.textContent = cell.title = value;
    });
    return box;
  });
  if (!boxes.length) body.insertRow().insertCell().outerHTML = '<td colspan="9" style="text-align:center;height:90px">조건에 맞는 회원이 없습니다.</td>';
  all.disabled = !boxes.length;
  function sync() {
    all.checked = boxes.length > 0 && boxes.every(box => box.checked);
    all.indeterminate = !all.checked && boxes.some(box => box.checked);
  }
  sync();
  root.querySelector('section').scrollTop = previousScroll;
  root.onchange = event => {
    boxes.forEach((box, index) => {
      if (event.target === all) box.checked = all.checked;
      if (box.checked) checked.add(data.start + index);
      else checked.delete(data.start + index);
    });
    sync();
    setTriggerValue('pick', [...checked]);
  };
}

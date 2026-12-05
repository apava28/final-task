const el = selector => document.querySelector(selector);
const form = el('#flat'), login = el('#login'), dialog = el('#access');
const rub = new Intl.NumberFormat('ru-RU',{style:'currency',currency:'RUB',maximumFractionDigits:0});
let auth = '', revision = 0;
function reset() {
  revision++;
  el('#answer').hidden = true;
  el('#status').textContent = 'Нажмите «Рассчитать стоимость», чтобы обновить прогноз.';
  const {floor,all_floor} = form.elements;
  floor.setCustomValidity(all_floor.value && +floor.value > +all_floor.value ? 'Этаж выше этажности дома.' : '');
}
form.addEventListener('input',reset);
el('#example').onclick = () => {
  const values = {city:'Kazan',rooms:2,m2:55,repair:'needs',floor:5,all_floor:12};
  for (const [k,v] of Object.entries(values)) form.elements[k].value = v;
  reset();
};
async function estimate() {
  const current = revision, data = Object.fromEntries(new FormData(form));
  for (const key of ['rooms','m2','floor','all_floor']) data[key] = Number(data[key]);
  el('#calc').disabled = true;
  el('#answer').hidden = true;
  el('#status').textContent = 'Модель рассчитывает стоимость…';
  try {
    const response = await fetch('/predict',{method:'POST', credentials:'omit', headers:{'Content-Type':'application/json',Authorization:auth},
      body:JSON.stringify(data),signal:AbortSignal.timeout(15000)});
    const result = await response.json();
    if (response.status === 401) auth = '';
    if (current !== revision) return;
    if (!response.ok) throw new Error(result.error.message);
    el('#amount').textContent = rub.format(result.price_rub);
    el('#unit').textContent = rub.format(result.price_per_m2) + ' за м²';
    el('#range').textContent = result.interval_rub.map(n => rub.format(n)).join(' — ');
    el('#status').textContent = '';
    el('#answer').hidden = false;
  } catch(e) {
    if (current === revision) el('#status').textContent = e instanceof TypeError || e.name === 'TimeoutError'
      ? 'Сервис не отвечает. Повторите расчёт.' : e.message;
  } finally { el('#calc').disabled = false; }
}
form.onsubmit = e => { e.preventDefault(); if (auth) estimate(); else dialog.showModal(); };
login.onsubmit = e => {
  e.preventDefault();
  const bytes = new TextEncoder().encode(login.elements.username.value + ':' + login.elements.pwd.value);
  auth = 'Basic ' + btoa(Array.from(bytes,b=>String.fromCharCode(b)).join(''));
  login.elements.pwd.value = '';
  dialog.close();
  estimate();
};
el('#cancel').onclick = () => dialog.close();

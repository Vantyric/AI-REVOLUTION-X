const element = id => document.getElementById(id);
fetch('/healthz').then(r => r.json()).then(info => {
  element('backend').textContent = info.backend;
  element('tools').checked = info.backend === 'tools';
}).catch(() => { element('backend').textContent = 'Unavailable'; });
document.querySelector('form').addEventListener('submit', async event => {
  event.preventDefault();
  const button = document.querySelector('button');
  button.disabled = true;
  element('source').textContent = 'Working…';
  element('answer').textContent = '';
  try {
    const headers = {'Content-Type': 'application/json'};
    if (element('token').value) headers.Authorization = 'Bearer ' + element('token').value;
    const response = await fetch('/v1/answer', {method:'POST', headers,
      body: JSON.stringify({prompt:element('prompt').value, use_tools:element('tools').checked})});
    const data = await response.json();
    element('source').textContent = response.ok ? data.source + ' · ' + data.seconds + ' s' : 'Error';
    element('answer').textContent = data.answer ?? data.error;
  } catch {
    element('source').textContent = 'Connection failed';
  } finally {
    button.disabled = false;
  }
});

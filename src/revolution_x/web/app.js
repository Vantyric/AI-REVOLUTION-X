const element = id => document.getElementById(id);
fetch('/healthz').then(r => r.json()).then(info => {
  element('backend').textContent = info.backend;
  element('tools').checked = info.backend === 'tools';
  element('documents-option').hidden = info.documents !== true;
}).catch(() => { element('backend').textContent = 'Unavailable'; });
for (const option of ['tools', 'documents']) {
  element(option).addEventListener('change', event => {
    if (event.target.checked) element(option === 'tools' ? 'documents' : 'tools').checked = false;
  });
}
document.querySelector('form').addEventListener('submit', async event => {
  event.preventDefault();
  const button = document.querySelector('button');
  button.disabled = true;
  element('source').textContent = 'Working…';
  element('answer').textContent = '';
  element('passages').replaceChildren();
  element('passages').hidden = true;
  try {
    const headers = {'Content-Type': 'application/json'};
    if (element('token').value) headers.Authorization = 'Bearer ' + element('token').value;
    const response = await fetch('/v1/answer', {method:'POST', headers,
      body: JSON.stringify({prompt:element('prompt').value, use_tools:element('tools').checked, use_documents:element('documents').checked})});
    const data = await response.json();
    element('source').textContent = response.ok ? data.source + ' · ' + data.seconds + ' s' : 'Error';
    element('answer').textContent = data.answer ?? data.error;
    for (const passage of data.passages ?? []) {
      const entry = document.createElement('li');
      entry.textContent = `[${passage.number}] ${passage.file} · ${passage.part}`;
      element('passages').append(entry);
    }
    element('passages').hidden = !element('passages').childElementCount;
  } catch {
    element('source').textContent = 'Connection failed';
  } finally {
    button.disabled = false;
  }
});

from io import BytesIO
import json

from revolution_x.serving import application


def request(app, path='/', body=None, token=None):
    raw = b'' if body is None else json.dumps(body).encode()
    env = {'PATH_INFO': path, 'REQUEST_METHOD': 'GET' if body is None else 'POST',
           'CONTENT_LENGTH': str(len(raw)), 'CONTENT_TYPE': 'application/json',
           'wsgi.input': BytesIO(raw)}
    if token:
        env['HTTP_AUTHORIZATION'] = f'Bearer {token}'
    response = []
    payload = b''.join(app(env, lambda status, headers: response.append((status, dict(headers)))))
    return *response[0], payload


def test_model_and_tool_attributed_separately():
    model_calls = []
    def infer(prompt):
        model_calls.append(prompt)
        return 'model response'
    app = application('test-model', infer, 'token')
    for enabled, source in [(False, 'model'), (True, 'verified-arithmetic-tool')]:
        status, _, result = request(app, '/v1/answer', {'prompt': 'Compute 6 * 7', 'use_tools': enabled}, 'token')
        assert status.startswith('200')
        assert json.loads(result)['source'] == source
    assert model_calls == ['Compute 6 * 7']


def test_access_and_assets():
    app = application('tools', None, 'token')
    status, headers, content = request(app)
    assert status.startswith('200')
    assert b'/app.js' in content and headers['Content-Type'].startswith('text/html')
    assert request(app, '/v1/answer', {'prompt':'6*7'})[0].startswith('401')
    assert request(app, '/v1/answer', {'prompt':'6*7', 'use_tools':True}, 'token')[0].startswith('200')
    assert request(app, '/v1/answer', {'prompt':'summarize this'}, 'token')[0].startswith('422')

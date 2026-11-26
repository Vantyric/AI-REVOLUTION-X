import json
import pytest
from revolution_x.tool_schema import arithmetic_call,execute
from revolution_x.serving import application
from revolution_x.memory import MemoryStore
from test_v06_serving import request


def test_structured_tool_refuses_extra_permissions_and_non_arithmetic():
    assert execute(arithmetic_call('احسب ١٢ × ٣'))['result']=='36'
    for call in (
        {'name':'shell','arguments':{'expression':'1+2'}},
        {'name':'calculate','arguments':{'expression':'open("secret")'}},
        {'name':'calculate','arguments':{'expression':'1+2','path':'/tmp'}},
        {'name':'calculate','arguments':{'expression':'9'*1000}},
        {'name':'calculate','arguments':{'expression':'1/0'}},
    ):
        with pytest.raises(ValueError): execute(call)
    assert arithmetic_call('Explain the phrase calculate 12 * 3') is None


def test_api_model_tags_cannot_execute_a_tool_and_are_retried():
    prompts=[]
    def model(prompt):
        prompts.append(prompt)
        return '<tool_call>{"name":"shell"}</tool_call>' if len(prompts)==1 else 'إجابة واضحة'
    app=application('fake',model)
    status,_,data=request(app,'/v1/answer',{'prompt':'اشرح الفكرة','use_tools':False})
    result=json.loads(data)
    assert status.startswith('200') and result['answer']=='إجابة واضحة'
    assert result['source']=='model-format-retry' and len(prompts)==2


def test_api_repeated_control_tags_fail_without_sending_raw_output():
    app=application('fake',lambda prompt:'<|tool_call|>malformed')
    status,_,data=request(app,'/v1/answer',{'prompt':'اشرح الفكرة'})
    assert status.startswith('502') and b'malformed' not in data


def test_memory_arabic_normalization_and_explicit_deletion(tmp_path):
    store=MemoryStore(tmp_path/'notes.sqlite3')
    identifier=store.remember('إجتماع المُخْتَبَر بعد الظهر')
    assert store.recall('اجتماع المختبر')[0][0]==identifier
    assert store.forget(identifier)
    assert store.recall('اجتماع المختبر')==[]


def test_api_request_limit_recovers_after_window_without_consuming_unauthenticated_quota():
    now=[100.0]
    app=application('tools',None,'test-token',max_requests_per_minute=2,clock=lambda:now[0])
    data={'prompt':'2+3','use_tools':True}
    assert request(app,'/v1/answer',data)[0].startswith('401')
    assert request(app,'/v1/answer',data,'test-token')[0].startswith('200')
    assert request(app,'/v1/answer',data,'test-token')[0].startswith('200')
    status,headers,_=request(app,'/v1/answer',data,'test-token')
    assert status.startswith('429') and headers['Retry-After']=='60'
    now[0]+=60
    assert request(app,'/v1/answer',data,'test-token')[0].startswith('200')

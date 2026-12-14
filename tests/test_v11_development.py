"""Development-only checks. No access to reserved cases."""
import sys
from pathlib import Path
from datetime import date, timedelta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rx_v11_cycle import development
from rx_v11_analysis import measures

def test_no_partial_credit_from_numbers_in_explanations():
    def grade(s):
        return measures(dict(prediction=s,domain='math',answer='42',correct=s=='42'))
    assert not grade('42 is wrong\nFinal: 41')['content']
    assert not grade('Final: 42\ncorrection pending')['content']
    assert grade('Answer: ٤٢')['content'] and not grade('Answer: ٤٢')['strict']
    assert grade('41')['format'] and not grade('41')['content']

def test_calendar_slice_range_and_transit_reference():
    for i,x in enumerate([31,42,67,78,96,103]):
        rows=development()[i*7:i*7+7]
        assert rows[0]['answer']==str(sum([x,-7,2*i+8,5,-x,i+4,11][::-1][1:6:2]))
        assert rows[4]['answer']==str((date(2024,4,10+i)-timedelta(days=x%12+18)).day)
        stop=int(rows[6]['answer'])
        assert len(range(i,stop,3))==x and len(range(i,stop-1,3))<x
        t=7*60+19+3*i+x
        while t%20: t+=1
        assert rows[3]['answer']==f'{t//60:02}:{t%60:02}'

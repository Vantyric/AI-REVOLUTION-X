from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rx_v09_code import score


def test_bounded_code_accepts_equivalent_powers_types_and_local_mutation():
    assert score('def f(xs: list[int]) -> int:\n    return sum(x**2 for x in xs)','f',['assert f([-3,2]) == 13'])
    assert score('def f(xs):\n    ys=set()\n    for x in xs:\n        ys.add(x)\n    return sorted(ys,reverse=True)','f',['assert f([1,3,1]) == [3,1]'])


def test_bounded_code_refuses_active_annotations_and_attributes_and_large_powers():
    tests=['assert f([]) == 0']
    for code in ('def f(xs: open("secret")):\n    return 0',
                 'def f(xs):\n    return (1).__class__',
                 'def f(xs):\n    return 9**999999',
                 'def f(xs):\n    return open("secret")',
                 'def f(xs):\n    return xs.pop()'):
        assert not score(code,'f',tests)

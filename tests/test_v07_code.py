from pathlib import Path

import importlib.util

spec=importlib.util.spec_from_file_location('v07_code',Path(__file__).resolve().parents[1]/'scripts/rx_v07_code.py')
grader=importlib.util.module_from_spec(spec)
spec.loader.exec_module(grader)


def test_public_code_grader_runs_multiple_checks():
    assert grader.score('def sum_odd(items):\n    return sum(x for x in items if x % 2)', 'sum_odd',
                        ['assert sum_odd([2,3,5]) == 8','assert sum_odd([]) == 0'])
    assert not grader.score('def sum_odd(items):\n    return 8', 'sum_odd',
                            ['assert sum_odd([2,3,5]) == 8','assert sum_odd([]) == 0'])


def test_public_code_grader_refuses_external_access_and_unbounded_allocation():
    for program in ('def f(x):\n    return open(x).read()','def f(x):\n    import pathlib\n    return 0',
                    'def f(x):\n    return x.__class__','def f(x):\n    return [0] * (10**8)',
                    'def f(x):\n    return list(range(100000))'):
        assert not grader.score(program,'f',['assert f(1) == 0'])

"""A bounded calculator schema. Generated model text cannot grant permissions."""
import ast
from .power import _arithmetic_expression, _safe_value


def arithmetic_call(prompt):
    expression=_arithmetic_expression(prompt)
    if expression is None:
        return None
    return {'name':'calculate','arguments':{'expression':expression}}


def execute(call):
    if not isinstance(call,dict) or set(call)!={'name','arguments'} or call['name']!='calculate':
        raise ValueError('Unsupported tool schema')
    arguments=call['arguments']
    if not isinstance(arguments,dict) or set(arguments)!={'expression'}:
        raise ValueError('Unexpected calculator arguments')
    expression=arguments['expression']
    if not isinstance(expression,str) or not 1<=len(expression)<=240:
        raise ValueError('Invalid expression size')
    # The same arithmetic-only parser checks structured and free-text entry points.
    normalized=_arithmetic_expression(expression)
    if normalized is None:
        raise ValueError('Expression is outside the arithmetic subset')
    try:
        result=_safe_value(ast.parse(normalized,mode='eval').body)
    except (SyntaxError,ArithmeticError,OverflowError,RecursionError) as error:
        raise ValueError('Invalid arithmetic expression') from error
    value=str(result.numerator) if result.denominator==1 else f'{result.numerator}/{result.denominator}'
    return {'name':'calculate','result':value,'source':'verified-arithmetic-tool'}

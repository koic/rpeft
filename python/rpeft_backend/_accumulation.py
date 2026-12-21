"""Whether a model scales its loss for gradient accumulation the way Transformers' Trainer expects of it.

The Trainer leaves dividing the loss by the tokens of the whole accumulated group to a model whose forward takes keyword
arguments, and passes it the count as num_items_in_batch. A model that takes them and never hands the count to its loss
divides by nobody's count, and its gradients come out as many times too large as batches are accumulated.
"""

import ast
import inspect
import textwrap


def passes_num_items(model_class):
    """Whether the forward of model_class passes num_items_in_batch on to self.loss_function.

    The forward is read, not run, so nothing about a model changes. A source that cannot be read counts as not passing
    it: the Trainer then divides by the number of batches, which keeps the model's objective either way.
    """
    try:
        forward = inspect.unwrap(model_class.forward)
        return reaches_loss_function(textwrap.dedent(inspect.getsource(forward)))
    except (OSError, TypeError, SyntaxError):
        return False


def reaches_loss_function(source):
    """Whether the function defined first in source calls self.loss_function with num_items_in_batch= or its own **kwargs."""
    function = ast.parse(source).body[0]
    if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False

    variadic = function.args.kwarg.arg if function.args.kwarg else None
    for node in ast.walk(function):
        if not _calls_loss_function(node):
            continue
        for keyword in node.keywords:
            if keyword.arg == "num_items_in_batch":
                return True
            if keyword.arg is None and isinstance(keyword.value, ast.Name) and keyword.value.id == variadic:
                return True
    return False


def _calls_loss_function(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "loss_function"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    )

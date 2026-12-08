"""Launch the native gradient operator with initialized query outputs."""

from flashinfer.jit.tensor_adapter import package_tensor_runner


def make_runner(module, spec, recipe):
    native = package_tensor_runner(module, recipe, spec=spec)

    def run(*tensors, **attributes):
        if tensors[10] is not None or attributes["valid_token_num"] > 0:
            tensors[-4].zero_()
            tensors[-2].zero_()
        return native(*tensors, **attributes)

    return run

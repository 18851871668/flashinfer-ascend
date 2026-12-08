"""Independent CPU reference for the arch22 gradient operator."""

CASE_PARAMETERS = (
    dict(layout="TND", dtype="float16", masked=True),
    dict(layout="BSND", dtype="bfloat16", masked=False),
    dict(layout="TND", dtype="float16", masked=False, block_size=8),
)
TOLERANCES = ((0.02, 0.005), (0.02, 0.005), (0.02, 0.005), (0.02, 0.005))


def sample(torch, torch_npu, *, layout, dtype, masked, block_size=1):
    generator = torch.Generator().manual_seed(19)

    def random(*shape, compute=True):
        result = torch.randn(shape, generator=generator) * 0.1
        return result.to(getattr(torch, dtype)) if compute else result

    key_count = 1024 if block_size == 1 else 1032
    q, k = random(4, 64, 512), random(key_count, 1, 512)
    qi, ki, weight = random(4, 32, 128), random(key_count, 1, 128), random(4, 32, compute=False)
    qr, kr = random(4, 64, 64), random(key_count, 1, 64)
    indices = torch.arange(1024, dtype=torch.int32).repeat(4, 1).unsqueeze(1)
    # For K=1024 and a block size of 8, causal visibility 1029..1032 leaves
    # respectively 3, 2, 1 and 0 padded positions at the end of each row.
    counts = (1021, 1022, 1023, 1024)
    if block_size > 1:
        for i, count in enumerate(counts):
            indices[i, 0, count:] = -1
    logits = (torch.einsum("qhd,kd->qhk", q.float(), k[:, 0].float())
              + torch.einsum("qhd,kd->qhk", qr.float(), kr[:, 0].float())) * 0.125
    visible = torch.arange(key_count)[None, :] < torch.tensor(counts)[:, None]
    logits = logits.masked_fill(~visible[:, None], -torch.inf)
    maximum = logits.amax(-1)
    total = (logits - maximum.unsqueeze(-1)).exp().sum(-1)
    target = logits.softmax(-1).mean(1)
    qi_ref, ki_ref, w_ref = (t.double().requires_grad_() for t in (qi, ki, weight))
    score = (torch.einsum("qhd,kd->qhk", qi_ref, ki_ref[:, 0]).relu()
             * w_ref[..., None]).sum(1)
    mask = torch.tensor([1, 0, 1, 1], dtype=torch.int8) if masked else None
    active = (0, 2) if masked else range(4)
    losses = []
    for i in active:
        count = counts[i]
        p = target[i, :count].double()
        losses.append((p * (p.log() - score[i, :count].log_softmax(-1))).sum())
    loss = torch.stack(losses).sum()
    dq, dk, dw = torch.autograd.grad(loss, (qi_ref, ki_ref, w_ref))
    outputs = (dq.to(qi.dtype), dk.to(ki.dtype), dw.float(), loss.float().reshape(1))
    inputs = (q, k, qi, ki, weight, indices, maximum.unsqueeze(0),
              total.unsqueeze(0), qr, kr, mask)
    options = dict(layout=layout, scale_value=0.125, block_size=block_size, backend="ascendc")
    if layout == "BSND":
        inputs = tuple(t.unsqueeze(0) if t is not None else None for t in inputs)
        outputs = tuple(t.unsqueeze(0) for t in outputs[:3]) + outputs[3:]
    else:
        options.update(actual_seq_lengths_query=[0, 4], actual_seq_lengths_key=[0, key_count])
    if masked:
        options["valid_token_num"] = 3

    def device(tensor):
        return None if tensor is None else torch_npu.npu_format_cast(tensor.contiguous().npu(), 2)

    return tuple(map(device, inputs)), options, outputs

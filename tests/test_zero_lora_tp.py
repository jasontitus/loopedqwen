"""CPU regressions for Phase-A-only TP admission; no GPU or base weights."""
import torch
import pytest
from vllm_looped_qwen38.layers import zero_lora_tensor_parallel_checkpoint

def checkpoint():
    return {'core.x.lora_a': torch.randn(4,8),
            'core.x.lora_b': torch.zeros(12,4),
            'workspace_entries.0.gs': torch.tensor([.02])}

def test_zero_b_preserves_replicated_adapter_and_omits_tp_unsafe_wrapper():
    state=checkpoint(); result=zero_lora_tensor_parallel_checkpoint(state,2)
    assert list(result)==['workspace_entries.0.gs']
    assert result['workspace_entries.0.gs'] is state['workspace_entries.0.gs']
    x=torch.randn(3,8)
    assert torch.count_nonzero(x @ state['core.x.lora_a'].T @ state['core.x.lora_b'].T)==0
    assert len(state)==3

@pytest.mark.parametrize('bad', ['active','nan_a','missing','vector','rank_mismatch','infinite_conditioning'])
def test_tp_rejects_nonidentity_or_malformed_projection(bad):
    state=checkpoint()
    if bad=='active':state['core.x.lora_b'][0,0]=.01
    if bad=='nan_a':state['core.x.lora_a'][0,0]=float('nan')
    if bad=='missing':del state['core.x.lora_a']
    if bad=='vector':state['core.x.lora_b']=torch.zeros(12)
    if bad=='rank_mismatch':state['core.x.lora_b']=torch.zeros(12,3)
    if bad=='infinite_conditioning':state['core.x.pass_delta']=torch.tensor([float('inf')])
    with pytest.raises(ValueError):zero_lora_tensor_parallel_checkpoint(state,2)

def test_tp1_keeps_active_lora_path_unchanged():
    state=checkpoint();state['core.x.lora_b'][0,0]=.01
    assert zero_lora_tensor_parallel_checkpoint(state,1) is state

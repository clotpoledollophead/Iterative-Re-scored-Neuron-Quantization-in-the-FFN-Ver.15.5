"""DEU score identity, disjoint calibration, and complete small-Qwen3 compression."""
import tempfile,unittest
from pathlib import Path
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from methods.stripv14.gisp_obqa import Guide
from methods.stripv15_1.data import split
from methods.stripv15_1.deu import decompose,teacher_statistics,channel_scores
from methods.stripv15_1.runtime import compress,Settings,MixedMLP151,restore_checkpoint
from core.lowbit import PackedLowBitLinear
from methods.stripv11.stripv11_layers import tensor_bytes

def model():
    cfg=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=128,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True)
    cfg._attn_implementation='sdpa'
    return Qwen3ForCausalLM(cfg).bfloat16().eval().requires_grad_(False)

def guide(seed=0):
    generator=torch.Generator().manual_seed(seed);records=[];metadata=[]
    for group in range(4):
        for option in range(2):
            x=torch.randint(1,64,(1,8),generator=generator);labels=x.clone();labels[:,:5]=-100
            records.append((x,labels,option==0))
            metadata.append(dict(dataset='synthetic',option_group=group,option_index=option,
                option_count=2,is_positive=option==0,source_index=group))
    return split(Guide(records,metadata),4)[0]

class V151Tests(unittest.TestCase):
    def test_score_matches_explicit_channel_perturbations(self):
        torch.manual_seed(1);m=model().model.layers[0].mlp;x=torch.randn(5,32).bfloat16();g=torch.randn(5,32)
        u=torch.linalg.qr(torch.randn(32,4))[0];a=torch.tensor([1.,2.,3.,4.]);stats=dict(gradients=g,relevance=a)
        order,parts=channel_scores(m,dict(mlp_x=x),dict(u=u),stats)
        z=(m.act_fn(m.gate_proj(x))*m.up_proj(x)).float()
        qg=PackedLowBitLinear(m.gate_proj.weight,2).weight(x.dtype)
        qu=PackedLowBitLinear(m.up_proj.weight,2).weight(x.dtype)
        zq=(m.act_fn(torch.nn.functional.linear(x,qg))*torch.nn.functional.linear(x,qu)).float()
        d=m.down_proj.weight.float();dq=PackedLowBitLinear(m.down_proj.weight,2).weight(x.dtype).float()
        explicit=[]
        for j in range(128):
            delta=z[:,j,None]*d[:,j]-zq[:,j,None]*dq[:,j]
            explicit.append(delta.square().sum(-1).mean()+32*((delta@u).square()*(a/a.sum())).sum(-1).mean()
                +((g*delta).sum(-1).square()/g.square().sum(-1)).mean())
        torch.testing.assert_close(parts['score'],torch.stack(explicit),rtol=2e-4,atol=1e-7)
        _,changed=channel_scores(m,dict(mlp_x=x),dict(u=u),dict(gradients=g.flip(0),relevance=a.flip(0)))
        self.assertFalse(torch.equal(parts['score'],changed['score']))
        self.assertFalse(torch.equal(order,torch.argsort(changed['score'],stable=True)))

    def test_complete_dataset_specific_budget_and_protection(self):
        torch.manual_seed(4);torch.set_num_threads(2)
        for saving in (.2,.5):
            with self.subTest(saving=saving),tempfile.TemporaryDirectory() as temp:
                base=model();g=guide();self.assertFalse(set(g.fit_groups)&set(g.selection_groups))
                protected={k:v.clone() for k,v in base.state_dict().items() if '.mlp.' not in k}
                attention=[l.self_attn for l in base.model.layers]
                factors=decompose(base,Path(temp),rank=4)
                statistics,teacher=teacher_statistics(base,g,factors)
                self.assertTrue(any(s['relevance'].sum()>0 for s in statistics))
                result=compress(base,g,factors,statistics,teacher,Settings(saving))
                self.assertGreaterEqual(result['actual_savings'],saving)
                self.assertLessEqual(result['actual_savings'],saving+.005)
                for key,tensor in protected.items():self.assertTrue(torch.equal(tensor,base.state_dict()[key]))
                for layer,original in zip(base.model.layers,attention):self.assertIs(layer.self_attn,original)
                self.assertTrue(all(p.grad is None for p in base.parameters()))
                for layer in base.model.layers:
                    self.assertIsInstance(layer.mlp,MixedMLP151)
                    self.assertEqual(layer.mlp.intermediate_size,128)
                self.assertTrue(torch.isfinite(base(torch.randint(1,64,(1,8))).logits).all())
                checkpoint=Path(temp)/'model.pt'
                torch.save(dict(model_config=base.config.to_dict(),memberships=result['memberships'],state_dict=base.state_dict()),checkpoint)
                restored=restore_checkpoint(checkpoint)
                ids=torch.randint(1,64,(1,8))
                torch.testing.assert_close(base(ids).logits,restored(ids).logits,rtol=0,atol=0)
                from run_stripv15_1 import compact_checkpoint,save_checkpoint
                compact_checkpoint(checkpoint)
                compacted=torch.load(checkpoint,weights_only=True)
                self.assertNotIn('memberships',compacted)
                torch.testing.assert_close(base(ids).logits,restore_checkpoint(checkpoint)(ids).logits,rtol=0,atol=0)
                for key,tensor in base.state_dict().items():
                    self.assertTrue(torch.equal(tensor,compacted['state_dict'][key]))

if __name__=='__main__':unittest.main()

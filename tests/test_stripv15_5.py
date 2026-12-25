"""Fresh whole-model importance, uniform layer counts, packed gradients and resume."""
import copy,os,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tests.test_stripv15_1 import model,guide
from methods.stripv15_1.deu import teacher_statistics as v151_statistics,channel_scores
from methods.stripv15_5.data import positions
from methods.stripv15_5.autograd import packed_input_gradients
from methods.stripv15_5.scoring import current_statistics,rescore,original_targets,decompose
from methods.stripv15_5.runtime import Settings,compress,select_increment,nonpersistent_buffers,restore_checkpoint,membership_hash
from methods.stripv15_1.runtime import MixedMLP151
from core.lowbit import PackedLowBitLinear

def calibration():
    g=guide();g.position_samples=[(positions(labels,j),1) for j,(_,labels,_) in enumerate(g.records)];return g

def native_model():
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    m=model();m.model.rotary_emb=Qwen3RotaryEmbedding(m.config);return m

class V155Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(11)
    def packed_gradient(self,device):
        weight=torch.randn(24,32,device=device).bfloat16();linear=PackedLowBitLinear(weight,1);saved={k:v.clone() for k,v in linear.state_dict().items()};native=linear.forward
        x=torch.randn(4,32,device=device,dtype=torch.bfloat16,requires_grad=True);probe=torch.randn(4,24,device=device,dtype=torch.bfloat16)
        before=linear(x).detach()
        with packed_input_gradients(linear):
            actual=linear(x);torch.testing.assert_close(actual.detach(),before,rtol=0,atol=0);(actual*probe).sum().backward()
        reference=x.detach().clone().requires_grad_();(F.linear(reference,linear.weight(torch.bfloat16))*probe).sum().backward()
        torch.testing.assert_close(x.grad,reference.grad,rtol=0,atol=0);self.assertEqual(linear.forward,native)
        for name,value in saved.items():torch.testing.assert_close(value,linear.state_dict()[name],rtol=0,atol=0)
        with self.assertRaises(RuntimeError):
            with packed_input_gradients(linear):raise RuntimeError('cleanup')
        self.assertEqual(linear.forward,native)
    def test_frozen_packed_input_gradient_and_cleanup(self):self.packed_gradient('cpu')
    @unittest.skipUnless(os.environ.get('RUN_V155_CUDA_TEST')=='1' and torch.cuda.is_available(),'Explicit CUDA check only')
    def test_cuda_packed_input_gradient(self):self.packed_gradient('cuda:0')
    @unittest.skipUnless(os.environ.get('RUN_V155_CUDA_TEST')=='1' and torch.cuda.is_available(),'Explicit CUDA check only')
    def test_cuda_whole_student_refresh_after_quantization(self):
        with tempfile.TemporaryDirectory() as temp:
            m=native_model().cuda();g=calibration();f=decompose(m,Path(temp),4)
            _,before=current_statistics(m,g,f)
            for layer in m.model.layers:layer.mlp=MixedMLP151(layer.mlp,list(range(48)),bits=1)
            with torch.no_grad():expected=m(g.records[0][0].cuda()).logits.cpu()
            records,after=current_statistics(m,g,f)
            self.assertNotEqual(before['gradient_sha256'],after['gradient_sha256'])
            self.assertTrue(all(torch.isfinite(value).all() for row in records for value in row['gradients']))
            with torch.no_grad():observed=m(g.records[0][0].cuda()).logits.cpu()
            torch.testing.assert_close(observed,expected,rtol=0,atol=0)
    def test_initial_scores_match_v151_then_change_with_student_state(self):
        with tempfile.TemporaryDirectory() as temp:
            m=native_model();g=calibration();f=decompose(m,Path(temp),4);originals=[copy.deepcopy(layer.mlp) for layer in m.model.layers]
            old,_=v151_statistics(m,g,f);fresh,metadata=current_statistics(m,g,f)
            for a,b in zip(old,fresh):
                torch.testing.assert_close(a['gradients'],torch.cat(b['gradients']),rtol=0,atol=0)
                torch.testing.assert_close(a['relevance'],b['relevance'],rtol=0,atol=0)
            first,meta1=rescore(m,originals,g,f,[set(),set()])
            for i,row in enumerate(first):
                _,expected=channel_scores(originals[i],dict(mlp_x=torch.cat(fresh[i]['inputs'])),torch.load(f[i],weights_only=True),old[i],bits=1)
                torch.testing.assert_close(row['score'],expected['score'],rtol=0,atol=0)
            for layer in m.model.layers:layer.mlp=MixedMLP151(layer.mlp,list(range(48)),bits=1)
            second,meta2=rescore(m,originals,g,f,[set(range(48)),set(range(48))])
            self.assertNotEqual(meta1['gradient_sha256'],meta2['gradient_sha256'])
            self.assertTrue(any(not torch.equal(a['score'],b['score']) for a,b in zip(first,second)))
            self.assertTrue(all(p.grad is None for p in m.parameters()))
    def test_uniform_counts_ignore_cross_layer_score_scale(self):
        table=np.array([1_000_000-k*1000 for k in range(513)]);scores=[dict(score=torch.arange(512,dtype=torch.float64),base=torch.zeros(512)),dict(score=torch.arange(512,dtype=torch.float64)*1e9,base=torch.zeros(512))]
        members,info,scan=select_increment(scores,[set(),set()],[table,table],2_000_000,.2)
        self.assertEqual(len(members[0]),len(members[1]));self.assertEqual(members[0],members[1]);self.assertGreater(info['added_count'],0)
        next_members,_,_=select_increment(scores,members,[table,table],2_000_000,.3)
        self.assertTrue(all(a.issubset(b) for a,b in zip(members,next_members)))
        self.assertEqual(len(next_members[0]),len(next_members[1]))
    def test_two_round_compression_resume_and_checkpoint(self):
        from run_stripv15_1 import save_checkpoint,cpu_state_dict
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);base=native_model();g=calibration();f=decompose(base,root/'svd',4);teacher=original_targets(base,g)
            settings=Settings(.3,rounds=2,tolerance=.05);protected={k:v.clone() for k,v in base.state_dict().items() if '.mlp.' not in k}
            full=copy.deepcopy(base);result=compress(full,g,f,teacher,settings)
            self.assertEqual(result['importance_refreshes'],2)
            self.assertNotEqual(result['rounds'][0]['gradient_sha256'],result['rounds'][1]['gradient_sha256'])
            for record in result['rounds']:self.assertEqual(len(set(record['counts'])),1)
            self.assertEqual(result['rounds'][0]['state_after'],result['rounds'][1]['state_before'])
            self.assertGreaterEqual(result['actual_savings'],.3);self.assertLessEqual(result['actual_savings'],.35)
            for name,value in protected.items():torch.testing.assert_close(value,full.state_dict()[name],rtol=0,atol=0)
            partial=copy.deepcopy(base);latest=root/'round.pt';fingerprints=dict(fixture='v155')
            def pause(round_number,student,record,state):
                save_checkpoint(latest,dict(model_config=student.config.to_dict(),bits=1,state_dict=cpu_state_dict(student),nonpersistent_buffers=nonpersistent_buffers(student),v155_state=state,source_fingerprints=fingerprints))
                raise InterruptedError('simulated pause')
            with self.assertRaises(InterruptedError):compress(partial,g,f,teacher,settings,save_round=pause)
            resumed=copy.deepcopy(base);recovered=compress(resumed,g,f,teacher,settings,resume_checkpoint=latest,expected_fingerprints=fingerprints)
            self.assertEqual(recovered['memberships'],result['memberships'])
            torch.testing.assert_close(full(g.records[0][0]).logits,resumed(g.records[0][0]).logits,rtol=0,atol=0)
            path=root/'final.pt';save_checkpoint(path,dict(model_config=full.config.to_dict(),bits=1,state_dict=cpu_state_dict(full),nonpersistent_buffers=nonpersistent_buffers(full)))
            restored=restore_checkpoint(path);torch.testing.assert_close(full(g.records[0][0]).logits,restored(g.records[0][0]).logits,rtol=0,atol=0)
            self.assertEqual(restored.model.rotary_emb.inv_freq.dtype,torch.float32)
if __name__=='__main__':unittest.main()

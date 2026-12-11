"""Read-only SD3 JointAttnProcessor2_0 wrapper. Imports torch lazily.

Diagnostic QK recomputation never substitutes the processor's inference output.
T5 token positions are supplied in actual joint text-sequence coordinates.
"""
import math


class Capture:
    def __init__(self,segment_indices,steps=(7,14,21,28),chunk_size=32):
        self.segment_indices=segment_indices;self.steps=set(steps);self.chunk_size=chunk_size
        self.step=1;self.maps={};self.count=0

    def callback(self,pipe,step,timestep,callback_kwargs):
        self.step=step+2
        return callback_kwargs

    def record(self,attn,hidden,context):
        if self.step not in self.steps or not self.segment_indices:return
        if context is None:raise ValueError('Joint text context missing')
        import torch
        with torch.no_grad():
            # One image per request: conditional item is last (CFG uncond first).
            h=hidden[-1:];c=context[-1:];batch,n,_=h.shape
            def heads(x):return x.view(batch,-1,attn.heads,x.shape[-1]//attn.heads).transpose(1,2)
            q=heads(attn.to_q(h));ki=heads(attn.to_k(h));kt=heads(attn.add_k_proj(c))
            if attn.norm_q is not None:q=attn.norm_q(q)
            if attn.norm_k is not None:ki=attn.norm_k(ki)
            if attn.norm_added_k is not None:kt=attn.norm_added_k(kt)
            keys=torch.cat([ki,kt],dim=2)
            storage={sid:[] for sid in self.segment_indices}
            for start in range(0,n,self.chunk_size):
                logits=(q[:,:,start:start+self.chunk_size].float() @ keys.float().transpose(-1,-2))/math.sqrt(q.shape[-1])
                probs=logits.softmax(dim=-1)
                for sid,indices in self.segment_indices.items():
                    if not indices or min(indices)<0 or max(indices)>=c.shape[1]:raise ValueError('Text token offset out of range')
                    block=probs[:,:,:,[n+i for i in indices]].mean(dim=-1).mean(dim=1)[0].cpu()
                    storage[sid].append(block)
            for sid,blocks in storage.items():
                values=torch.cat(blocks)
                self.maps[sid]=values if sid not in self.maps else self.maps[sid]+values
            self.count+=1

    def serializable(self,grid):
        if self.segment_indices and not self.count:raise ValueError('No attention collected at configured steps')
        maps={sid:(values/self.count).tolist() for sid,values in self.maps.items()}
        if maps and any(len(v)!=grid[0]*grid[1] for v in maps.values()):raise ValueError('Image token grid mismatch')
        return {'grid':grid,'segment_maps':maps,'samples':self.count,'steps':sorted(self.steps),
                'direction':'image_query_to_text_key','softmax_keys':'all_joint_keys','encoder':'T5'}


class RecordingProcessor:
    def __init__(self,original,capture):
        if type(original).__name__!='JointAttnProcessor2_0':raise ValueError('Unsupported SD3 processor; inspect before enabling capture')
        self.original=original;self.capture=capture

    def __call__(self,attn,hidden_states,encoder_hidden_states=None,attention_mask=None,*args,**kwargs):
        if attention_mask is not None:raise ValueError('Masked joint attention needs explicit mask-aware recording')
        self.capture.record(attn,hidden_states,encoder_hidden_states)
        return self.original(attn,hidden_states,encoder_hidden_states,attention_mask,*args,**kwargs)

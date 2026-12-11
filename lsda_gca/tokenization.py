"""Tokenizer offsets and the T5 input-length gate used by the generation backends."""

def _ids(tokenizer,text):
    result=tokenizer(text,add_special_tokens=True,truncation=False,verbose=False)
    return result['input_ids']


def length_audit(text,t5,t5_limit,clips=()):
    if not isinstance(t5_limit,int) or t5_limit<1:raise ValueError('Explicit actual T5 window required')
    n=len(_ids(t5,text))
    return {'t5_tokens':n,'t5_limit':t5_limit,'allowed':n<=t5_limit,
            'length_gate':'t5_only','clip':[{'tokens':len(_ids(t,text)),
              'limit':t.model_max_length,'truncated':len(_ids(t,text))>t.model_max_length} for t in clips]}


def token_spans(text,spans,tokenizer):
    encoded=tokenizer(text,add_special_tokens=True,truncation=False,return_offsets_mapping=True,verbose=False)
    out={}
    for seg in spans:
        indices=[i for i,(a,b) in enumerate(encoded['offset_mapping']) if b>a and a<seg['end'] and b>seg['start']]
        if not indices:raise ValueError('No actual text tokens for segment '+seg['id'])
        out[seg['id']]=indices
    return out


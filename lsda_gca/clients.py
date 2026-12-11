"""Calls happen only in explicit methods; credentials are read from environment."""
import base64
import json
import os
import urllib.request
import urllib.error
import time
import shlex
from pathlib import Path
from .io_utils import read_json, write_json


class APIUnavailable(RuntimeError):
    pass

def image_mime(data):
    if data.startswith(b'\x89PNG\r\n\x1a\n'):return 'image/png'
    if data.startswith(b'\xff\xd8\xff'):return 'image/jpeg'
    if data.startswith(b'RIFF') and data[8:12]==b'WEBP':return 'image/webp'
    if data.startswith((b'GIF87a',b'GIF89a')):return 'image/gif'
    raise ValueError('Unknown image bytes; cannot label transport MIME')


def configured_client(config, *, backoff_path=None):
    """Use the supplied resolved config, file, or config directory."""
    if isinstance(config, dict):
        cfg=config.get('evaluator',{})
    else:
        source=Path(config)
        if source.is_dir():source=source/'config.json'
        cfg=read_json(source).get('evaluator',{})
        if backoff_path is None:backoff_path=source.parent/'api-backoff.json'
    if cfg.get('proxy_env_file'):
        load_platform_proxy(cfg['proxy_env_file'])
    url=os.environ.get('GENLSDA_VLM_URL') or os.environ.get(cfg.get('url_env','GENLSDA_VLM_URL')) or cfg.get('url')
    model=os.environ.get('GENLSDA_VLM_MODEL') or os.environ.get(cfg.get('model_env','GENLSDA_VLM_MODEL')) or cfg.get('model')
    if not url or not model:raise RuntimeError('Evaluator endpoint and model must be configured')
    # Verdicts must be reproducible: the legacy config field carried 0.7, which
    # flips same-image answers by +/-1-2 questions. Reviews always run at 0;
    # the actual value is recorded in every provenance block.
    return VLMClient(url,model,cfg.get('key_env','GENLSDA_VLM_KEY'),timeout=cfg.get('timeout_seconds',600),retries=cfg.get('transport_retries',2),backoff_path=backoff_path,temperature=0)


def load_platform_proxy(path):
    """Read only proxy exports; never execute platform notes or shell commands."""
    allowed={'http_proxy','https_proxy','no_proxy','HTTP_PROXY','HTTPS_PROXY','NO_PROXY'}
    for line in Path(path).read_text().splitlines():
        if not line.strip().startswith('export '):continue
        for item in shlex.split(line,comments=True)[1:]:
            if '=' not in item:continue
            name,value=item.split('=',1)
            if name in allowed:os.environ[name]=value


def parse_json_response(raw):
    """Parse provider JSON while tolerating fenced output and literal controls in strings."""
    raw=raw.strip()
    if raw.startswith('```'):
        raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Some gateways preserve a literal newline/tab inside a JSON string.
        # strict=False accepts those controls without changing structural rules.
        return json.loads(raw, strict=False)


class VLMClient:
    def __init__(self,url,model,key_env='GENLSDA_VLM_KEY',timeout=180,retries=2,backoff_path=None,temperature=0):
        self.url=url;self.model=model;self.key_env=key_env;self.timeout=timeout;self.retries=retries
        self.backoff_path=Path(backoff_path) if backoff_path is not None else None
        self.temperature=temperature

    def request(self,text,images=()):
        if self.backoff_path is not None and self.backoff_path.exists():
            status=read_json(self.backoff_path)
            if time.time()<status.get('blocked_until',0):
                raise APIUnavailable('API temporarily unavailable; waiting for quota/authentication recovery')
        key=os.environ.get(self.key_env)
        if not key:raise RuntimeError('Missing credential environment variable '+self.key_env)
        content=[{'type':'text','text':text}]
        for image in images:
            image=Path(image)
            data=image.read_bytes();mime=image_mime(data)
            content.append({'type':'image_url','image_url':{'url':'data:'+mime+';base64,'+base64.b64encode(data).decode()}})
        body={'model':self.model,'temperature':self.temperature,'max_tokens':32000,'messages':[{'role':'user','content':content}]}
        _lvl=os.environ.get('GENLSDA_THINKING','').strip()
        if _lvl:body['thinking']={'type':_lvl}
        _effort=os.environ.get('GENLSDA_REASONING_EFFORT','').strip()
        if _effort:body['reasoning_effort']=_effort
        req=urllib.request.Request(self.url,data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','User-Agent':'Mozilla/5.0'})
        last=None
        for attempt in range(self.retries+1):
            try:
                with urllib.request.urlopen(req,timeout=self.timeout) as response:payload=json.load(response)
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (401,403,429):
                    try:delay=max(120,int(exc.headers.get('Retry-After','120')))
                    except (ValueError,TypeError):delay=120
                    if self.backoff_path is not None:
                        write_json(self.backoff_path,{'http_status':exc.code,'blocked_until':time.time()+delay,
                                    'reason':'API quota/authentication unavailable; no score produced'})
                    raise APIUnavailable('API temporarily unavailable (HTTP '+str(exc.code)+')') from exc
                if attempt>=self.retries:raise
                time.sleep(min(2**attempt,4))
            except (TimeoutError, urllib.error.URLError) as exc:
                last=exc
                if attempt>=self.retries:raise
                time.sleep(min(2**attempt,4))
        for extra in range(4):
            raw=payload['choices'][0]['message']['content'].strip()
            if raw.startswith('```'):raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
            if raw:
                try:
                    result=parse_json_response(raw)
                except (ValueError,json.JSONDecodeError):
                    result=None
                if result is not None:
                    return result,{'model':self.model,'returned_model':payload.get('model'),'endpoint':self.url,'usage':payload.get('usage',{}),'temperature':self.temperature,'finish_reason':(payload.get('choices') or [{}])[0].get('finish_reason'),'raw_content':raw}
            if extra>=3:break
            time.sleep(5*(extra+1))
            try:
                with urllib.request.urlopen(req,timeout=self.timeout) as response:payload=json.load(response)
            except Exception:
                time.sleep(5)
        raise ValueError('Empty or non-JSON response from '+self.model)


class ConfiguredPlannerClient:
    """Resolve planner credentials only if planning is actually needed."""
    def __init__(self, config, fallback=None):
        self.config = config
        self.fallback = fallback

    def request(self, prompt, images):
        import os
        cfg = self.config.get('planner', {})
        overrides = (cfg or os.environ.get('GENLSDA_PLANNER_URL')
                     or os.environ.get('GENLSDA_PLANNER_MODEL'))
        if self.fallback is not None and not overrides:
            return self.fallback.request(prompt, images)
        evaluator = self.config.get('evaluator', {})
        url = (os.environ.get('GENLSDA_PLANNER_URL') or cfg.get('url')
               or getattr(self.fallback, 'url', None)
               or os.environ.get(evaluator.get('url_env', 'GENLSDA_VLM_URL'))
               or evaluator.get('url'))
        model = (os.environ.get('GENLSDA_PLANNER_MODEL') or cfg.get('model')
                 or getattr(self.fallback, 'model', None)
                 or os.environ.get(evaluator.get('model_env', 'GENLSDA_VLM_MODEL'))
                 or evaluator.get('model'))
        if not url or not model:
            raise ValueError('LLM planner endpoint/model missing; configure planner or pass planner_client')
        client = VLMClient(url, model,
                           cfg.get('key_env', evaluator.get('key_env', 'GENLSDA_VLM_KEY')),
                           timeout=cfg.get('timeout_seconds', 180),
                           retries=cfg.get('transport_retries', 0), temperature=0)
        return client.request(prompt, images)



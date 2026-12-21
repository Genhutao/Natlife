import json
from fastapi import FastAPI
from fastapi.testclient import TestClient
from natlife.chat_review import attach

def test_review_requires_local_consent_and_has_no_read_endpoint(tmp_path):
    web=FastAPI()
    addr='127.0.0.1:18770'
    base='http://'+addr
    attach(web,addr,tmp_path,dict(version="test"))
    with TestClient(web,base_url=base) as client:
        lines=[dict(kind="user",text="午后想听小曲",turn=1),
               dict(kind="extra",text="想听什么曲子呢？",detail="主动发言 · 来源 #1",turn=1)]
        data=dict(lines=lines)
        for bad in ("", "https://external.invalid",base+"/"):
            assert client.post("/review",headers={"origin":bad},json=data).status_code==403
        origin={"origin":base}
        for invalid in (dict(lines=[]),dict(lines=lines,filename="bad"), dict(lines=lines*260),
                        dict(lines=[dict(kind="user",turn=0,text="x"*1025)])):
            assert client.post("/review", headers=origin, json=invalid).status_code==422
        assert not list(tmp_path.iterdir())
        for _ in range(2):
            res=client.post("/review",headers=origin,json=data)
            assert res.status_code==200
            body=res.json()
            f=tmp_path/body['name']
            stored=json.loads(f.read_text(encoding="utf8"))
            assert stored["components"]["version"]=="test"
            assert stored["lines"][1]["detail"]==lines[1]["detail"]
            assert client.get("/review/"+f.name).status_code==404
        assert len(list(tmp_path.iterdir()))==2
        assert client.get("/review").status_code==405

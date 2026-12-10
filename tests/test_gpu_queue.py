"""Busy jobs and earliest-start constraints must prevent GPU-stage launch."""
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_sampling_simus_batch as queue


def test_gpu_waits_for_existing_job_and_idle_period(monkeypatch):
    clock=[0.]
    monkeypatch.setattr(queue.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(queue.time,'sleep',lambda n:clock.__setitem__(0,clock[0]+n))
    def process(pid,signal):
        if clock[0]>=90:raise ProcessLookupError
    monkeypatch.setattr(queue.os,'kill',process)
    monkeypatch.setattr(queue.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0,stdout='0, 15000\n'))
    status={}
    queue.wait_for_gpu(SimpleNamespace(not_before=None,wait_pid=123,min_free_mb=12000,idle_seconds=30),status,lambda:None)
    assert clock[0]>=120
    assert status['gpu_gate']['state']=='ready'


def test_failed_gpu_query_fails_closed(monkeypatch):
    monkeypatch.setattr(queue.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stdout='',stderr='unavailable'))
    with pytest.raises(RuntimeError):queue.wait_for_gpu(SimpleNamespace(not_before=None,wait_pid=None,min_free_mb=12000,idle_seconds=0),{},lambda:None)


def test_earliest_start_prevents_even_gpu_queries(monkeypatch):
    clock=[0.];queries=[]
    monkeypatch.setattr(queue.time,'time',lambda:clock[0])
    monkeypatch.setattr(queue.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(queue.time,'sleep',lambda n:clock.__setitem__(0,clock[0]+n))
    def query(*a,**k):
        queries.append(clock[0]);return SimpleNamespace(returncode=0,stdout='0, 15000\n')
    monkeypatch.setattr(queue.subprocess,'run',query)
    queue.wait_for_gpu(SimpleNamespace(not_before='1970-01-01T00:01:00+00:00',wait_pid=None,min_free_mb=12000,idle_seconds=0),{},lambda:None)
    assert queries and min(queries)>=60

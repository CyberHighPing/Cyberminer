"""Admission of real prompt rows for a single vLLM v1 worker, including packed requests."""

from collections import Counter
from dataclasses import dataclass
from hashlib import blake2b
from operator import index
import secrets
import struct


def _int(v):
    if isinstance(v,bool):
        raise ValueError("Invalid integer metadata")
    return index(v)


def _list(x):
    if hasattr(x,"detach"):
        x=x.detach().cpu()
    if hasattr(x,"tolist"):
        x=x.tolist()
    return list(x)


@dataclass
class Layout:
    slots: list
    sizes: tuple
    reason: str
    fingerprints: tuple=()

    def tiles(self,tile_rows):
        """A complete tile can be attributed to one real, newly observed request."""
        mask=0
        for i in range(0,len(self.slots)-tile_rows+1,tile_rows):
            owner=self.slots[i]
            if owner>=0 and all(s==owner for s in self.slots[i+1:i+tile_rows]):
                mask|=1<<(i//tile_rows)
        return mask

    def counts(self,mask,h):
        result=[0]*len(self.sizes)
        for tile in range(len(self.slots)//h):
            if mask&(1<<tile):
                result[self.slots[tile*h]]+=h
        return result


class PromptRows:
    """In-memory salted token-prefix fingerprints; a repeated prompt cannot acquire fresh rows."""

    def __init__(self,base=None,*,fast_decode_reject=False):
        if type(fast_decode_reject) is not bool:
            raise TypeError("fast_decode_reject must be boolean")
        self.base=base.copy() if base is not None else blake2b(key=secrets.token_bytes(32),digest_size=16,person=b"vLLM-Pearl-rows")
        self.seen=set()
        self.state={}
        self.opaque=set()
        self.reasons=Counter()
        self.fast_decode_reject=fast_decode_reject
        self.prefill_sources={}
        self.decode_closed={}
        self.decode_stats=Counter()

    def finished(self,keys):
        for k in keys:
            self.state.pop(k,None)
            self.opaque.discard(k)
            self.prefill_sources.pop(k,None)
            self.decode_closed.pop(k,None)

    def _decline(self,why,sizes=()):
        self.reasons[why]+=1
        return Layout([],tuple(sizes),why)

    def _remember_decode_prefix(self,key,prompt,same,trusted):
        previous=self.state.get(key)
        snapshot=self.decode_closed.get(key)
        if same and previous is not None and previous[2] is prompt and previous[0]==len(prompt):
            return
        if trusted is not None:
            # The strict path built "previous" from the exact snapshotted CPU
            # IDs. On the first decode after prefill only unseen tail IDs need a hash.
            cursor,prior,_=previous
            state=prior.copy()
            for token in prompt[cursor:]:
                state.update(struct.pack("<I",token))
                self.seen.add(state.digest())
            self.decode_closed[key]=(trusted,state.copy())
            self.state[key]=(len(prompt),state,prompt)
            self.prefill_sources.pop(key,None)
            self.decode_stats["strict_prefill_states_reused"]+=1
            self.decode_stats["cpu_prefix_tokens_hashed"]+=len(prompt)-cursor
            return
        # Preserve any suffix that the original path would have recorded from an
        # earlier hash state, including a list resized/replaced by a scheduler.
        legacy=None
        if previous is not None and previous[2] is prompt and 0<previous[0]<=len(prompt):
            legacy=previous[1].copy()
            for token in prompt[previous[0]:]:
                legacy.update(struct.pack("<I",token))
                self.seen.add(legacy.digest())
            self.decode_stats["compatibility_suffix_tokens_hashed"]+=len(prompt)-previous[0]
        if same:
            state=snapshot[1].copy()
        else:
            state=self.base.copy()
            for token in prompt:
                state.update(struct.pack("<I",token))
                self.seen.add(state.digest())
            # A full contents comparison on the next decode detects even a
            # same-length, in-place edit. Retained only while this request lives.
            self.decode_closed[key]=(prompt.copy(),state.copy())
            self.decode_stats["cpu_prompts_registered"]+=1
            self.decode_stats["cpu_prefix_tokens_hashed"]+=len(prompt)
        # Keep the baseline's rolling state even if its earlier prompt object
        # was mutated in place. The closed snapshot separately holds the exact
        # current state, so both sets of prefixes remain reserved on later edits.
        self.state[key]=(len(prompt),legacy if legacy is not None else state,prompt)
        self.prefill_sources.pop(key,None)

    def _reject_decode(self,sched,counts,order,sizes,starts,requests,ids,positions):
        n=len(order)
        # Shape queries read tensor metadata without inspecting a device element.
        # Unknown shape/provider, soft input, padding and nonstandard schedules
        # all return to the existing physical tensor inspection.
        if (not n or len(set(order))!=n or set(order)!=set(counts) or len(starts)!=n
                or any(size!=1 for size in sizes) or getattr(sched,"total_num_scheduled_tokens",None)!=n
                or getattr(sched,"scheduled_spec_decode_tokens",None)!={}
                or getattr(sched,"scheduled_encoder_inputs",None)!={}
                or tuple(getattr(ids,"shape",()))!=(n,)
                or tuple(getattr(positions,"shape",())) not in ((n,),(1,n),(3,n))):
            return None
        checked=[]
        for key,start in zip(order,starts,strict=True):
            request=requests.get(key)
            features=getattr(request,"mm_features",None)
            if (request is None or getattr(request,"req_id",None)!=key or key in self.opaque
                    or type(features) not in (list,tuple) or features
                    or getattr(request,"prompt_embeds",False) is not None):
                return None
            prompt=getattr(request,"prompt_token_ids",None)
            if type(prompt) is not list or not prompt or start<len(prompt):
                return None
            snapshot=self.decode_closed.get(key)
            same=snapshot is not None and prompt==snapshot[0]
            source=self.prefill_sources.get(key)
            previous=self.state.get(key)
            trusted=(source[1] if not same and source is not None and source[0] is prompt
                     and previous is not None and 0<=previous[0]<=len(prompt)
                     and previous[2] is prompt and prompt==source[1] else None)
            unchecked=() if same else (prompt if trusted is None else prompt[previous[0]:])
            if any(type(t) is not int or not 0<=t<2**32 for t in unchecked):
                return None
            checked.append((key,prompt,same,trusted))
        for key,prompt,same,trusted in checked:
            self._remember_decode_prefix(key,prompt,same,trusted)
        self.decode_stats["cpu_rejected_steps"]+=1
        self.decode_stats["single_token_request_rows"]+=n
        return self._decline("decode_or_mixed_step",sizes)

    def observe(self,sched,batch,requests,actual_ids,actual_positions,*,has_embeds=False):
        counts=getattr(sched,"num_scheduled_tokens",None)
        if not isinstance(counts,dict) or not counts:
            return self._decline("no_scheduled_tokens")
        def unknown(reason):
            self.opaque.update(counts)
            return self._decline(reason)
        if has_embeds or actual_ids is None or actual_positions is None:
            return unknown("unverified_multimodal_or_embeddings")
        try:
            order=list(batch.req_ids[:_int(batch.num_reqs)])
            sizes=tuple(_int(counts[k]) for k in order)
            starts_cpu=batch.num_computed_tokens_cpu
            starts=[_int(v) for v in starts_cpu[:len(order)]]
            if self.fast_decode_reject and sizes and max(sizes)==1 and str(getattr(starts_cpu,"device","cpu"))=="cpu":
                try:
                    closed=self._reject_decode(sched,counts,order,sizes,starts,requests,actual_ids,actual_positions)
                except (KeyError,TypeError,ValueError,AttributeError,IndexError,OverflowError,struct.error):
                    closed=None
                if closed is not None:
                    return closed
            physical=[_int(t) for t in _list(actual_ids)]
            positions=_list(actual_positions)
            if positions and isinstance(positions[0],(list,tuple)):
                if len(positions) not in (1,3) or any(row!=positions[0] for row in positions[1:]):
                    return unknown("position_axes_differ")
                positions=positions[0]
            positions=[_int(p) for p in positions]
            if (len(set(order))!=len(order) or set(order)!=set(counts) or len(starts)!=len(order)
                    or min(sizes)<1 or min(starts)<0 or sum(sizes)!=len(physical) or len(positions)!=len(physical)
                    or any(v<0 or v>=2**32 for v in physical)
                    or getattr(sched,"total_num_scheduled_tokens",sum(sizes))!=sum(sizes)):
                return unknown("physical_rows_or_schedule_differ")
            offset=0
            checked=[]
            for k,n,start in zip(order,sizes,starts,strict=True):
                request=requests[k]
                prompt=getattr(request,"prompt_token_ids",None)
                if (prompt is None or getattr(request,"prompt_embeds",None) is not None
                        or getattr(request,"mm_features",None)):
                    return unknown("no_plain_prompt")
                end=start+n
                if positions[offset:offset+n]!=list(range(start,end)):
                    return unknown("scheduler_position_mismatch")
                prompt_end=min(end,len(prompt))
                prompt_rows=max(0,prompt_end-start)
                if physical[offset:offset+prompt_rows]!=[_int(v) for v in prompt[start:prompt_end]]:
                    return unknown("actual_ids_differ_from_prompt")
                checked.append((k,n,start,prompt_end,prompt))
                offset+=n
        except (KeyError,TypeError,ValueError,AttributeError,IndexError,OverflowError):
            return unknown("insufficient_worker_metadata")
        # Claim seen content even for native-only steps. Later preemption/replay
        # cannot turn a decoded/cached/shared prompt prefix into additional work.
        slots=[]
        fingerprints=[]
        mixed=False
        for slot,(key,n,start,prompt_end,prompt) in enumerate(checked):
            declared=min(start,len(prompt))
            previous=self.state.get(key)
            reset=previous is None or previous[0]>declared or previous[2] is not prompt
            if self.fast_decode_reject and key not in self.decode_closed and type(prompt) is list:
                source=self.prefill_sources.get(key)
                if reset:
                    self.prefill_sources[key]=(prompt,prompt.copy())
                elif source is not None and (source[0] is not prompt or prompt!=source[1]):
                    self.prefill_sources.pop(key,None)
            if reset:
                state=self.base.copy()
                cursor=0
            else:
                cursor,state,_=previous
                state=state.copy()
            for token in prompt[cursor:declared]:
                state.update(struct.pack("<I",_int(token)))
                self.seen.add(state.digest())
            can_credit=key not in self.opaque and key not in self.decode_closed
            for token in prompt[declared:prompt_end]:
                state.update(struct.pack("<I",_int(token)))
                digest=state.digest()
                # A CPU-only decode decision can only remove credit. If a closed
                # request unexpectedly returns to prefill under the same ID, the
                # slow path still validates its physical inputs and never grants
                # it fresh rows until the scheduler explicitly retires that ID.
                fresh=can_credit and digest not in self.seen
                self.seen.add(digest)
                slots.append(slot if fresh else -1)
                fingerprints.append(digest)
            self.state[key]=(prompt_end,state,prompt)
            after_prompt=n-(prompt_end-declared)
            mixed |= bool(after_prompt)
            slots.extend([-1]*after_prompt)
            fingerprints.extend([None]*after_prompt)
        if getattr(sched,"scheduled_spec_decode_tokens",None) or getattr(sched,"scheduled_encoder_inputs",None):
            return self._decline("speculative_or_encoder_step",sizes)
        if mixed:
            return self._decline("decode_or_mixed_step",sizes)
        if len(slots)!=sum(sizes):
            raise ArithmeticError("Observed prompt rows disagreed with their physical layout")
        if not any(x>=0 for x in slots):
            return self._decline("all_previously_seen",sizes)
        return Layout(slots,sizes,"pure_prefill",tuple(fingerprints))

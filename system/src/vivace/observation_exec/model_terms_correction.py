"""Opt-in exchange timing corrections over immutable physical quantities.

Object coefficients are incremental effective wall seconds: the base price
already contains transfer bytes and parallel request waves. The coefficient
artifact must describe the confounding with uninstrumented authentication and
commit work. No measured task duration is accepted as a prediction input.
"""
from dataclasses import asdict, dataclass

from .model_terms import nonnegative


@dataclass(frozen=True)
class PricingCorrection:
    exchange_put_s_per_object: float = 0.
    exchange_get_s_per_object: float = 0.
    observer_decode_s_per_row: float = 0.
    observer_empirical_decode_extra_s_per_row: float = 0.
    bounded_scan_decode_s_per_row: float = 0.
    observer_merge_s_per_row: float = 0.
    observer_empirical_merge_extra_s_per_row: float = 0.
    key_input_decode_s_per_row: float = 0.
    task_commit_s: float = 0.
    graph_certify_s_per_byte: float = 0.
    identity_certify_s_per_byte: float = 0.
    stage_tail_s_per_log2_tasks: float = 0.
    stage_tail_per_graph_certify: float = 0.
    stage_tail_key_s_per_log2_tasks: float = 0.
    dispatch_service_s: float = 0.
    graph_ref_prepare_s: float = 0.
    source_wave_cap: int = 3
    source_wave_fit_min: int = 2

    def __post_init__(self):
        for key,value in asdict(self).items():
            nonnegative(value,key)
        for key in ('source_wave_cap','source_wave_fit_min'):
            if type(getattr(self,key)) is not int or getattr(self,key)<1:
                raise ValueError('Positive integer wave domain required')
        if self.source_wave_fit_min>self.source_wave_cap:
            raise ValueError('Ordered source-wave domain required')

    def document(self):
        return asdict(self)


def features(inputs):
    """Validate only opt-in physical execution flags, never query identifiers."""
    value=dict(inputs.get('pricing_features',{}))
    allowed={'dispatch_workers','graph_validation','observer_decode','root_continuation'}
    if set(value)-allowed:
        raise ValueError('Unknown pricing feature')
    value.setdefault('dispatch_workers',16)
    value.setdefault('graph_validation','rederive')
    value.setdefault('observer_decode','legacy')
    from .dispatch_pacing import MAXIMUM_DISPATCH_WIDTH
    if (type(value['dispatch_workers']) is not int or not 1<=value['dispatch_workers']<=MAXIMUM_DISPATCH_WIDTH
            or value['graph_validation'] not in ('rederive','identity')
            or value['observer_decode'] not in ('legacy','bounded_scan')):
        raise ValueError('Invalid physical pricing features')
    return value


def quantities(node,result,inputs):
    """Object counts and planned observer-state rows from the price ledger."""
    name=node.get('node_id',node['node'])
    role=node.get('role')
    planned=inputs['node_work'].get(name,{})
    puts=node.get('s3_puts',planned.get('exchange_put_objects',2 if node.get('exchange_write_bytes',0) else 0))
    gets=max(0,node.get('io_gets',0)-node.get('source_gets',0))
    if not node.get('object_io') and not node.get('source_gets',0):
        gets*=2  # ordinary read_tables: carrier header and payload per ref
    # A producer-row-group object can need many HTTP spans. Retain those
    # spans in the base wave price; count each producer object once here.
    if role=='key' and result.get('physical_options',{}).get('storage')=='producer_row_groups':
        gets=result['input_source_tasks']
    time_layout=result.get('time_exchange_span_model')
    if time_layout and name in time_layout['consumers']:
        gets=len(time_layout['consumers'][name])
    state=0
    if not node.get('source_gets',0) and name not in inputs['groups'][0]:
        state=node.get('kernel_rows',[0,0,0])[2]
    # Leaf fold kernels and hash-join state never enter the observer decoder.
    received=sum(node.get('exchange_decoded_rows',())) if role=='key' else 0
    return dict(put_objects=nonnegative(puts,'exchange PUT objects'),
        get_objects=nonnegative(gets,'exchange GET objects'),
        observer_rows=nonnegative(state,'planned observer rows'),
        key_input_rows=nonnegative(received,'key exchange input rows'))


def correction_seconds(node,result,inputs,coefficients,*,scale,fused):
    physical=features(inputs);work=quantities(node,result,inputs)
    bounded=physical['observer_decode']=='bounded_scan'
    identity=physical['graph_validation']=='identity'
    decode=coefficients.bounded_scan_decode_s_per_row if bounded else coefficients.observer_decode_s_per_row
    empirical=inputs.get('raw_join_transfer',False)
    if not bounded and empirical:
        decode+=coefficients.observer_empirical_decode_extra_s_per_row
    merge=coefficients.observer_merge_s_per_row
    if empirical:merge+=coefficients.observer_empirical_merge_extra_s_per_row
    certify=coefficients.identity_certify_s_per_byte if identity else coefficients.graph_certify_s_per_byte
    return dict(**work,
        exchange_put_extra_seconds=work['put_objects']*coefficients.exchange_put_s_per_object,
        exchange_get_extra_seconds=work['get_objects']*coefficients.exchange_get_s_per_object,
        observer_decode_seconds=work['observer_rows']*decode*scale,
        observer_merge_extra_seconds=work['observer_rows']*merge*scale,
        key_input_decode_extra_seconds=work['key_input_rows']*coefficients.key_input_decode_s_per_row*scale,
        task_commit_seconds=coefficients.task_commit_s,
        graph_certify_seconds=0. if fused else inputs['graph_json_bytes']*certify*scale)


def stage_tail_features(group,nodes,effective):
    """Duration variation conditional on active width and graph validation work."""
    from math import log2
    count=min(len(group),sum(effective.values()))
    width=log2(max(1,count))
    certify=max(nodes[n].get('graph_certify_seconds',0.) for n in group)
    key=any(nodes[n].get('key_input_rows',0)>0 for n in group)
    return width,width*certify,width*int(key)

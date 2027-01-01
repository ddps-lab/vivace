"""Parse external failure receipts without executing their original task."""
import json
import re


def parse_failure_record(record):
    arn=record.get('eventSourceARN',record.get('eventSourceArn',''))
    if not isinstance(arn,str) or not arn.endswith('-dlq'):
        raise ValueError('A failure receipt must originate from a dead-letter queue')
    body=json.loads(record['body'])
    if not isinstance(body,dict):raise ValueError('Failure body must be an object')
    receive_count=int(record.get('attributes',{}).get('ApproximateReceiveCount','1'))
    if receive_count<1:raise ValueError('Invalid SQS receive count')
    failure=dict(destination_queue_arn=arn,receive_count=receive_count)
    if 'requestPayload' in body:
        request=body.get('requestContext') or {}
        response=body.get('responseContext') or {}
        payload=body.get('responsePayload') or {}
        if isinstance(payload,str):
            try:payload=json.loads(payload)
            except ValueError:payload={'errorMessage':payload}
        if not isinstance(payload,dict):payload={}
        invocation=body['requestPayload']
        if not isinstance(invocation,dict) or not isinstance(invocation.get('task'),dict):
            raise ValueError('Destination payload must contain the original task')
        task=invocation['task']
        attempts=request.get('approximateInvokeCount')
        attempts=None if attempts is None else int(attempts)
        if attempts is not None and attempts<0:raise ValueError('Invalid invocation count')
        failure.update(source='lambda_destination',request_id=request.get('requestId'),
            function_arn=request.get('functionArn'),condition=request.get('condition'),
            attempts=attempts,attempts_kind='lambda_approximate_invoke_count',
            approximate_invoke_count=attempts,function_error=response.get('functionError'),
            error_type=payload.get('errorType'),message=str(payload.get('errorMessage',''))[:4096],
            status_code=response.get('statusCode'),executed_version=response.get('executedVersion'),
            timestamp=body.get('timestamp'))
    else:
        task=body
        # This includes delivery to the DLQ consumer; it is not a Lambda
        # invocation count. Keep the AWS counter's scope explicit.
        failure.update(source='sqs_redrive',condition='SqsRedrive',attempts=receive_count,
            attempts_kind='sqs_receives_including_dead_letter_delivery',
            function_error=None,error_type=None,message='Task message exhausted its SQS redrive policy')
    if any(not isinstance(task.get(k),str) or not task[k] for k in ('job_id','stage_id','task_id')):
        raise ValueError('Failure receipt lacks task identity')
    if not task['job_id'].startswith('obs-'):raise ValueError('Unknown job namespace')
    tier=re.search(r'-(\d+)-dlq$',arn)
    failure['memory_mb']=int(tier.group(1)) if tier else task.get('memory_mb')
    return task,failure


def status_view(job):
    result=dict(job)
    if result.get('status')=='failed':
        result.pop('final_results',None)
        result.pop('final_results_json',None)
        error=dict(result.get('failure_error') or {})
        result['failure']={**error,'stage_id':result.get('failure_stage_id'),
            'task_id':result.get('failure_task_id')}
    return result
